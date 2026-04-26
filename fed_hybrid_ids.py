"""
FedHybridIDS — Federated Hybrid GRU-Autoencoder Intrusion Detection System
============================================================================
Novel contributions over prior FedAGRU work:

1. HYBRID ARCHITECTURE: GRU classifier + Autoencoder anomaly detector combined.
   - GRU handles known attack classification (supervised)
   - Autoencoder handles zero-day / unknown attack detection (unsupervised)
   - No prior FL-IDS paper combines these two architectures

2. FedProx AGGREGATION: Replaces basic FedAvg with FedProx which adds a
   proximal term to local training, preventing client drift in non-IID settings.
   Reference: Li et al., "Federated Optimization in Heterogeneous Networks", MLSys 2020

3. NON-IID DATA SIMULATION: Each FL client receives a deliberately skewed
   distribution of attack types, mirroring real-world IoT deployments where
   different devices see different attack patterns.

4. MULTI-DATASET TRAINING: Trains across CIC Modbus 2023, UNSW-NB15, and TON-IoT
   simultaneously, producing a protocol-agnostic detection model.

System: FedHybridIDS
Full title: Federated Hybrid GRU-Autoencoder IDS for Multi-Protocol IoT Security
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler, RobustScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
import copy, time, json, pickle, os, warnings

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: MODEL ARCHITECTURES
# ─────────────────────────────────────────────────────────────────────────────

class GRUClassifier(nn.Module):
    """
    GRU-based attack classifier (supervised component).
    Architecture matches Table II of Mothukuri et al. 2022 (GRU-1 config).
    Classifies known attack types from sequential network traffic windows.
    """
    def __init__(self, input_size, hidden_size=256, num_layers=2,
                 num_classes=10, dropout=0.3):
        super(GRUClassifier, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.bn = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0),
                         self.hidden_size).to(x.device)
        out, _ = self.gru(x, h0)
        out = out[:, -1, :]
        out = self.bn(out)
        out = self.dropout(out)
        return self.fc(out)

    def get_embedding(self, x):
        """Return GRU hidden state embedding for fusion."""
        h0 = torch.zeros(self.num_layers, x.size(0),
                         self.hidden_size).to(x.device)
        out, _ = self.gru(x, h0)
        return out[:, -1, :]


class TrafficAutoencoder(nn.Module):
    """
    Autoencoder for unsupervised anomaly detection (novel component).
    Learns to reconstruct NORMAL traffic patterns.
    High reconstruction error = anomaly / zero-day attack.

    This is the key architectural novelty not present in any prior FL-IDS paper.
    The autoencoder enables detection of attack types never seen during training.
    """
    def __init__(self, input_size, encoding_dim=64):
        super(TrafficAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.Linear(128, encoding_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, input_size),
            nn.Sigmoid(),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def get_reconstruction_error(self, x):
        """MSE reconstruction error — high = anomaly."""
        with torch.no_grad():
            reconstructed = self.forward(x)
            mse = torch.mean((x - reconstructed) ** 2, dim=1)
        return mse.cpu().numpy()

    def get_encoding(self, x):
        """Return latent encoding for fusion."""
        return self.encoder(x)


class HybridFusionModel(nn.Module):
    """
    Fusion layer that combines GRU classifier + Autoencoder embeddings.
    Novel contribution: fuses supervised classification with unsupervised
    reconstruction error for joint decision making.

    Architecture:
    [GRU embedding (256)] + [AE encoding (64)] + [AE error (1)] → [Fusion FC] → prediction
    """
    def __init__(self, gru_hidden=256, ae_encoding=64, num_classes=10):
        super(HybridFusionModel, self).__init__()
        fusion_input = gru_hidden + ae_encoding + 1  # +1 for reconstruction error
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, gru_emb, ae_enc, ae_err):
        ae_err = ae_err.unsqueeze(1) if ae_err.dim() == 1 else ae_err
        combined = torch.cat([gru_emb, ae_enc, ae_err], dim=1)
        return self.fusion(combined)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: DATA PREPROCESSING — MULTI-DATASET
# ─────────────────────────────────────────────────────────────────────────────

class MultiDatasetPreprocessor:
    """
    Handles loading and harmonizing three datasets:
    1. CIC Modbus 2023 (industrial IoT, attack-only)
    2. UNSW-NB15 (general network, normal + attack)
    3. TON-IoT (IoT telemetry, normal + attack)

    Key challenge: each dataset has different features and label schemes.
    This class maps them all to a common feature space and unified label taxonomy.
    """

    # Unified attack taxonomy across all 3 datasets
    UNIFIED_LABELS = {
        # Normal traffic
        'normal': 'Normal',
        'benign': 'Normal',
        'Normal': 'Normal',

        # DoS / Flood attacks
        'dos': 'DoS/Flood',
        'DoS': 'DoS/Flood',
        'ddos': 'DoS/Flood',
        'DDoS': 'DoS/Flood',
        'Query Flooding': 'DoS/Flood',

        # Reconnaissance
        'reconnaissance': 'Reconnaissance',
        'Reconnaissance': 'Reconnaissance',
        'scanning': 'Reconnaissance',

        # Injection attacks
        'False Data Injection': 'Injection',
        'Payload Injection': 'Injection',
        'injection': 'Injection',
        'backdoor': 'Backdoor',

        # Brute force
        'Brute Force': 'Brute Force',
        'bruteforce': 'Brute Force',
        'password': 'Brute Force',

        # Exploitation
        'exploits': 'Exploitation',
        'shellcode': 'Exploitation',
        'worms': 'Exploitation',

        # Protocol manipulation
        'Stacked Modbus Frames': 'Protocol Manipulation',
        'Length Manipulation': 'Protocol Manipulation',
        'Delay Response Attack': 'Protocol Manipulation',

        # Replay/MITM
        'Replay Attack': 'Replay/MITM',
        'mitm': 'Replay/MITM',

        # Fuzzing
        'fuzzers': 'Fuzzing',
        'generic': 'Fuzzing',

        # Analysis/Scanning
        'analysis': 'Analysis',
        'ransomware': 'Ransomware',
        'xss': 'Injection',
        'injection': 'Injection',
        'theft': 'Data Theft',
    }

    # Common numeric features available across datasets after harmonization
    COMMON_FEATURES = [
        'duration', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment',
        'urgent', 'hot', 'num_failed_logins', 'logged_in', 'num_compromised',
        'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',
        'same_srv_rate', 'diff_srv_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate'
    ]

    def __init__(self):
        self.scaler = RobustScaler()  # More robust to outliers than StandardScaler
        self.label_encoder = LabelEncoder()
        self.feature_cols = None
        self.num_classes = None
        self.reconstruction_threshold = None  # Set after AE training

    def load_modbus(self, path):
        """Load preprocessed CIC Modbus 2023 data.csv (already combined)."""
        print(f"[DATA] Loading CIC Modbus 2023 from {path}...")
        df = pd.read_csv(path, low_memory=False)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()

        # Map labels to unified taxonomy
        df['unified_label'] = df['label'].map(
            lambda x: self._map_label(str(x))
        )
        numeric = df.select_dtypes(include=[np.number])
        numeric['unified_label'] = df['unified_label'].values
        numeric['dataset_source'] = 0  # 0 = Modbus
        print(f"[DATA] Modbus: {len(numeric)} samples, "
              f"labels: {numeric['unified_label'].value_counts().to_dict()}")
        return numeric

    def load_unsw_nb15(self, train_path, test_path=None):
        print(f"[DATA] Loading UNSW-NB15 from {train_path}...")
        dfs = [pd.read_csv(train_path, low_memory=False)]
        if test_path and os.path.exists(test_path):
            dfs.append(pd.read_csv(test_path, low_memory=False))
        df = pd.concat(dfs, ignore_index=True)
        df.columns = df.columns.str.strip().str.lower()
        df = df.replace([np.inf, -np.inf], np.nan).dropna()

        # Handle binary label (0=normal, 1=attack) and attack_cat column
        if 'attack_cat' in df.columns:
            df['unified_label'] = df['attack_cat'].apply(
                lambda x: 'Normal' if str(x).strip().lower() in
                                      ['', 'nan', 'none', 'normal'] or str(x).strip() == '0'
                else self._map_label(str(x).strip().lower())
            )
        elif 'label' in df.columns:
            df['unified_label'] = df['label'].apply(
                lambda x: 'Normal' if str(x).strip() in ['0', 'normal']
                else 'Other Attack'
            )
        else:
            df['unified_label'] = 'Other Attack'

        numeric = df.select_dtypes(include=[np.number])
        numeric['unified_label'] = df['unified_label'].values
        numeric['dataset_source'] = 1
        print(f"[DATA] UNSW-NB15: {len(numeric)} samples, "
              f"Normal: {(numeric['unified_label'] == 'Normal').sum()}, "
              f"Attack: {(numeric['unified_label'] != 'Normal').sum()}")
        return numeric

    def load_toniot(self, path):
        """
        Load TON-IoT network dataset.
        Contains realistic IoT traffic with normal and multiple attack types.
        """
        print(f"[DATA] Loading TON-IoT from {path}...")
        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.strip().str.lower()
        df = df.replace([np.inf, -np.inf], np.nan).dropna()

        label_col = next((c for c in df.columns
                          if 'label' in c.lower() or 'type' in c.lower()), None)
        if label_col:
            df['unified_label'] = df[label_col].map(
                lambda x: self._map_label(str(x).strip().lower())
            )
        else:
            df['unified_label'] = 'Unknown'

        numeric = df.select_dtypes(include=[np.number])
        numeric['unified_label'] = df['unified_label'].values
        numeric['dataset_source'] = 2  # 2 = TON-IoT
        print(f"[DATA] TON-IoT: {len(numeric)} samples, "
              f"labels: {numeric['unified_label'].value_counts().to_dict()}")
        return numeric

    def harmonize_and_merge(self, datasets: list, max_per_dataset=200000):
        print("\n[HARMONIZE] Merging datasets into common feature space...")

        # Sample each dataset
        sampled = []
        for df in datasets:
            if len(df) > max_per_dataset:
                df = df.sample(max_per_dataset, random_state=42)
            sampled.append(df)

        # Get numeric columns from each dataset separately (excluding metadata)
        exclude = {'unified_label', 'dataset_source'}
        all_numeric_cols = []
        for df in sampled:
            cols = [c for c in df.select_dtypes(include=[np.number]).columns
                    if c not in exclude]
            all_numeric_cols.extend(cols)

        # Use UNION of all numeric columns (fill missing with 0)
        unique_cols = list(dict.fromkeys(all_numeric_cols))  # preserve order, deduplicate

        combined = pd.concat(sampled, ignore_index=True)
        combined = combined.replace([np.inf, -np.inf], np.nan)
        combined = combined[combined['unified_label'].notna()]
        combined = combined[combined['unified_label'] != 'Unknown']

        # Fill missing columns with 0 for datasets that don't have them
        for col in unique_cols:
            if col not in combined.columns:
                combined[col] = 0.0
        combined[unique_cols] = combined[unique_cols].fillna(0.0)

        # Drop near-zero variance features
        variances = combined[unique_cols].var()
        good_cols = variances[variances > 0.001].index.tolist()

        if len(good_cols) == 0:
            print("[WARN] No good columns found, using all numeric columns")
            good_cols = unique_cols[:20]

        self.feature_cols = good_cols
        X = combined[good_cols].values.astype(np.float32)
        y_raw = combined['unified_label'].values

        X = self.scaler.fit_transform(X)
        y = self.label_encoder.fit_transform(y_raw)
        self.num_classes = len(self.label_encoder.classes_)

        print(f"[HARMONIZE] Final: {X.shape[0]} samples, "
              f"{X.shape[1]} features, {self.num_classes} classes")
        print(f"[HARMONIZE] Classes: {list(self.label_encoder.classes_)}")
        label_dist = pd.Series(y_raw).value_counts()
        print(f"[HARMONIZE] Distribution:\n{label_dist.to_string()}")
        return X, y
    def split_non_iid(self, X, y, n_clients=4, alpha=0.5):
        """
        NON-IID DATA SPLIT — Novel contribution.
        Uses Dirichlet distribution to create realistic heterogeneous client data.
        alpha: concentration parameter (lower = more heterogeneous)
        alpha=0.5 creates strongly skewed distributions per client.
        alpha=100.0 ≈ IID (uniform distribution).

        This simulates real IoT deployments where different devices encounter
        different types of network traffic.
        """
        print(f"\n[NON-IID] Splitting data across {n_clients} clients "
              f"with Dirichlet alpha={alpha}...")
        classes = np.unique(y)
        client_indices = [[] for _ in range(n_clients)]

        for c in classes:
            class_indices = np.where(y == c)[0]
            np.random.shuffle(class_indices)
            # Dirichlet distribution for this class
            proportions = np.random.dirichlet(np.repeat(alpha, n_clients))
            proportions = (proportions * len(class_indices)).astype(int)
            # Fix rounding
            proportions[-1] = len(class_indices) - proportions[:-1].sum()
            proportions = np.maximum(proportions, 0)

            splits = np.split(class_indices, np.cumsum(proportions)[:-1])
            for i, split in enumerate(splits):
                client_indices[i].extend(split.tolist())

        client_data = []
        for i, indices in enumerate(client_indices):
            if len(indices) == 0:
                continue
            np.random.shuffle(indices)
            Xc, yc = X[indices], y[indices]
            dist = {self.label_encoder.classes_[k]: int(v)
                    for k, v in zip(*np.unique(yc, return_counts=True))}
            print(f"  Client {i+1}: {len(Xc)} samples | {dist}")
            client_data.append((Xc, yc))

        return client_data

    def make_sequences(self, X, y, window_size):
        if window_size == 1:
            return X[:, np.newaxis, :], y
        Xs, ys = [], []
        for i in range(len(X) - window_size + 1):
            Xs.append(X[i:i+window_size])
            ys.append(y[i+window_size-1])
        return np.array(Xs, dtype=np.float32), np.array(ys)

    def _map_label(self, label):
        label_lower = label.lower().strip()
        # Direct map
        for key, val in self.UNIFIED_LABELS.items():
            if key.lower() == label_lower:
                return val
        # Partial match
        for key, val in self.UNIFIED_LABELS.items():
            if key.lower() in label_lower or label_lower in key.lower():
                return val
        # Default: if it looks like normal, mark normal
        if label_lower in ['0', 'normal', 'benign', 'legitimate', '']:
            return 'Normal'
        return 'Other Attack'

    def get_normal_indices(self, y):
        """Return indices of normal traffic samples."""
        normal_class = self.label_encoder.transform(['Normal'])[0] \
            if 'Normal' in self.label_encoder.classes_ else -1
        return np.where(y == normal_class)[0]


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: FedProx CLIENT (Novel — replaces FedAvg)
# ─────────────────────────────────────────────────────────────────────────────

class FedProxClient:
    """
    FL client using FedProx optimization (Li et al., MLSys 2020).

    FedProx adds a proximal term to the local loss function:
    F_i(w) + (mu/2) * ||w - w_global||^2

    This prevents local models from drifting too far from the global model
    during training on non-IID data — a known failure mode of basic FedAvg.

    mu=0 → reduces to standard FedAvg (baseline comparison)
    mu=0.01 → our FedProx setting
    """

    def __init__(self, client_id, X, y, device, mu=0.01):
        self.client_id = client_id
        self.X = X
        self.y = y
        self.device = device
        self.mu = mu  # Proximal term coefficient

    def train_gru(self, global_model, epochs=5, lr=1e-3, batch_size=128):
        """Train GRU classifier with FedProx proximal term."""
        local_model = copy.deepcopy(global_model).to(self.device)
        global_params = {n: p.clone().detach()
                         for n, p in global_model.named_parameters()}

        optimizer = optim.Adam(local_model.parameters(), lr=lr,
                               weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs)

        X_t = torch.FloatTensor(self.X).to(self.device)
        y_t = torch.LongTensor(self.y).to(self.device)
        loader = DataLoader(TensorDataset(X_t, y_t),
                            batch_size=batch_size, shuffle=True,
                            drop_last=True)

        local_model.train()
        for epoch in range(epochs):
            for Xb, yb in loader:
                optimizer.zero_grad()
                out = local_model(Xb)
                ce_loss = criterion(out, yb)

                # FedProx proximal term — KEY DIFFERENCE from FedAvg
                prox_loss = 0.0
                for n, p in local_model.named_parameters():
                    if n in global_params:
                        prox_loss += ((p - global_params[n]) ** 2).sum()
                prox_loss = (self.mu / 2) * prox_loss

                total_loss = ce_loss + prox_loss
                total_loss.backward()
                nn.utils.clip_grad_norm_(local_model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

        return copy.deepcopy(local_model.state_dict())

    def train_autoencoder(self, global_ae, normal_X,
                          epochs=5, lr=1e-3, batch_size=128):
        """Train autoencoder on NORMAL traffic only."""
        if len(normal_X) == 0:
            return copy.deepcopy(global_ae.state_dict())

        local_ae = copy.deepcopy(global_ae).to(self.device)
        global_params = {n: p.clone().detach()
                         for n, p in global_ae.named_parameters()}

        optimizer = optim.Adam(local_ae.parameters(), lr=lr)
        criterion = nn.MSELoss()

        X_t = torch.FloatTensor(normal_X).to(self.device)
        loader = DataLoader(TensorDataset(X_t),
                            batch_size=batch_size, shuffle=True,
                            drop_last=len(normal_X) > batch_size)

        local_ae.train()
        for epoch in range(epochs):
            for (Xb,) in loader:
                optimizer.zero_grad()
                reconstructed = local_ae(Xb)
                recon_loss = criterion(reconstructed, Xb)

                # FedProx term for autoencoder
                prox_loss = sum(
                    ((p - global_params[n]) ** 2).sum()
                    for n, p in local_ae.named_parameters()
                    if n in global_params
                )
                loss = recon_loss + (self.mu / 2) * prox_loss
                loss.backward()
                optimizer.step()

        return copy.deepcopy(local_ae.state_dict())


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: FedHybridIDS — MAIN SYSTEM
# ─────────────────────────────────────────────────────────────────────────────

class FedHybridIDS:
    """
    FedHybridIDS: Federated Hybrid GRU-Autoencoder IDS

    Novel contributions:
    1. Hybrid GRU + Autoencoder architecture
    2. FedProx aggregation (vs FedAvg baseline)
    3. Non-IID aware training
    4. Multi-dataset cross-protocol training
    5. Zero-day detection via reconstruction error threshold
    """

    WINDOW_SIZES = [1, 5, 10, 15, 20, 30, 40]

    def __init__(self, n_clients=4, mu=0.01, device='auto'):
        self.n_clients = n_clients
        self.mu = mu
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        ) if device == 'auto' else torch.device(device)

        self.gru_models = {}       # Global GRU model per window size
        self.ae_model = None       # Global Autoencoder (single, shared)
        self.ensembler = None      # Random Forest ensembler
        self.preprocessor = None
        self.input_size = None
        self.num_classes = None
        self.ae_threshold = None   # Reconstruction error threshold for zero-day

        print(f"[FedHybridIDS] Device: {self.device} | "
              f"Clients: {n_clients} | FedProx mu: {mu}")

    def fit(self, X, y, preprocessor, fl_rounds=10, local_epochs=5,
            window_sizes=None, alpha=0.5):
        """
        Full training pipeline:
        1. Non-IID split across FL clients
        2. Train Autoencoder on normal traffic (federated)
        3. Train GRU classifier for each window size (federated, FedProx)
        4. Train Random Forest ensembler on combined model outputs
        """
        self.preprocessor = preprocessor
        self.num_classes = preprocessor.num_classes
        self.window_sizes = window_sizes or self.WINDOW_SIZES

        # Non-IID client split
        client_data_flat = preprocessor.split_non_iid(
            X, y, n_clients=self.n_clients, alpha=alpha
        )

        # ── Step 1: Train Autoencoder on normal traffic ──────────────────────
        print("\n" + "="*60)
        print("[FedHybridIDS] Phase 1: Training Autoencoder (normal traffic)")
        print("="*60)

        flat_input_size = X.shape[1]
        self.ae_model = TrafficAutoencoder(
            input_size=flat_input_size, encoding_dim=64
        ).to(self.device)

        normal_idx = preprocessor.get_normal_indices(y)
        if len(normal_idx) > 0:
            self.ae_model = self._federated_train_ae(
                client_data_flat, X, y, preprocessor,
                fl_rounds=min(fl_rounds, 5), local_epochs=local_epochs
            )
            # Set reconstruction threshold on normal data
            X_normal = X[normal_idx[:5000]]
            X_t = torch.FloatTensor(X_normal).to(self.device)
            errors = self.ae_model.get_reconstruction_error(X_t)
            self.ae_threshold = float(np.percentile(errors, 95))
            print(f"[AE] Reconstruction threshold (95th pct): {self.ae_threshold:.4f}")
        else:
            print("[AE] No normal traffic found — skipping AE training. "
                  "Add UNSW-NB15 for zero-day detection.")

        # ── Step 2: Train GRU for each window size ───────────────────────────
        ensembler_probs = []
        ensembler_y = None

        for wi in self.window_sizes:
            print(f"\n{'='*60}")
            print(f"[FedHybridIDS] Phase 2: GRU Training | Window W={wi}")
            print(f"{'='*60}")

            # Make sequences for each client
            client_seq_data = []
            for Xc, yc in client_data_flat:
                Xs, ys = preprocessor.make_sequences(Xc, yc, wi)
                if len(Xs) > 0:
                    client_seq_data.append((Xs, ys))

            if not client_seq_data:
                continue

            self.input_size = client_seq_data[0][0].shape[2]

            gru = GRUClassifier(
                input_size=self.input_size,
                hidden_size=256, num_layers=2,
                num_classes=self.num_classes, dropout=0.3
            ).to(self.device)

            for round_num in range(1, fl_rounds + 1):
                t0 = time.time()
                weights, sizes = [], []
                for i, (Xs, ys) in enumerate(client_seq_data):
                    client = FedProxClient(i, Xs, ys, self.device, mu=self.mu)
                    w = client.train_gru(gru, epochs=local_epochs)
                    weights.append(w)
                    sizes.append(len(Xs))

                gru = self._fedprox_aggregate(gru, weights, sizes)
                acc = self._quick_eval(gru, client_seq_data[0])
                print(f"  Round {round_num:02d}/{fl_rounds} | "
                      f"Acc: {acc:.4f} | Time: {time.time()-t0:.1f}s")

            self.gru_models[wi] = gru

            # Collect probs for ensembler
            X_seq, y_seq = preprocessor.make_sequences(X, y, wi)
            probs = self._get_gru_probs(gru, X_seq)
            if ensembler_y is None:
                ensembler_y = y_seq
                ensembler_probs = [probs[:len(y_seq)]]
            else:
                min_len = min(len(probs), len(ensembler_y))
                ensembler_probs.append(probs[:min_len])
                ensembler_y = ensembler_y[:min_len]

        # ── Step 3: Train Random Forest Ensembler ────────────────────────────
        print(f"\n[FedHybridIDS] Phase 3: Training Random Forest Ensembler")
        min_len = min(len(p) for p in ensembler_probs)

        # Add AE reconstruction error as extra feature for ensembler
        ae_features = self._get_ae_features(X[:min_len])
        combined_features = np.hstack(
            [p[:min_len] for p in ensembler_probs] + [ae_features]
        )

        self.ensembler = RandomForestClassifier(
            n_estimators=200, max_depth=15,
            random_state=42, n_jobs=-1,
            class_weight='balanced'  # Handle class imbalance
        )
        self.ensembler.fit(combined_features, ensembler_y[:min_len])
        train_acc = accuracy_score(
            ensembler_y[:min_len],
            self.ensembler.predict(combined_features)
        )
        print(f"[Ensembler] Training accuracy: {train_acc:.4f}")

    def predict(self, X):
        prob_stack = []
        for wi in self.window_sizes:
            if wi not in self.gru_models:
                continue
            X_seq, _ = self.preprocessor.make_sequences(
                X, np.zeros(len(X)), wi
            )
            probs = self._get_gru_probs(self.gru_models[wi], X_seq)
            prob_stack.append(probs)

        if not prob_stack:
            return np.zeros(len(X), dtype=int)

        min_len = min(len(p) for p in prob_stack)
        ae_features = self._get_ae_features(X[:min_len])
        combined = np.hstack(
            [p[:min_len] for p in prob_stack] + [ae_features]
        )
        return self.ensembler.predict(combined)

    def detect_zero_day(self, X):
        """
        Zero-day detection using autoencoder reconstruction error.
        Returns boolean array: True = potential zero-day/unknown attack.
        This capability is NOT present in any prior FL-IDS paper.
        """
        if self.ae_model is None or self.ae_threshold is None:
            return np.zeros(len(X), dtype=bool)
        X_t = torch.FloatTensor(X).to(self.device)
        errors = self.ae_model.get_reconstruction_error(X_t)
        return errors > self.ae_threshold

    def evaluate(self, X, y, compare_fedavg=False):
        """Full evaluation with all metrics for paper reporting."""
        y_pred = self.predict(X)
        min_len = min(len(y_pred), len(y))
        y_true, y_pred = y[:min_len], y_pred[:min_len]

        results = {
            'accuracy':  accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted',
                                         zero_division=0),
            'recall':    recall_score(y_true, y_pred, average='weighted',
                                      zero_division=0),
            'f1_score':  f1_score(y_true, y_pred, average='weighted',
                                  zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
            'classification_report': classification_report(
                y_true, y_pred,
                target_names=self.preprocessor.label_encoder.classes_,
                zero_division=0
            )
        }

        # Zero-day detection stats
        zero_day_flags = self.detect_zero_day(X[:min_len])
        results['zero_day_flagged'] = int(zero_day_flags.sum())
        results['zero_day_rate'] = float(zero_day_flags.mean())

        return results

    def save(self, path='./saved_model_hybrid'):
        os.makedirs(path, exist_ok=True)
        for wi, m in self.gru_models.items():
            torch.save(m.state_dict(), f'{path}/gru_w{wi}.pt')
        if self.ae_model:
            torch.save(self.ae_model.state_dict(), f'{path}/autoencoder.pt')
        with open(f'{path}/ensembler.pkl', 'wb') as f:
            pickle.dump(self.ensembler, f)
        with open(f'{path}/preprocessor.pkl', 'wb') as f:
            pickle.dump(self.preprocessor, f)
        meta = {
            'num_classes': self.num_classes,
            'input_size': self.input_size,
            'window_sizes': self.window_sizes,
            'mu': self.mu,
            'ae_threshold': self.ae_threshold,
            'classes': list(self.preprocessor.label_encoder.classes_),
        }
        with open(f'{path}/meta.json', 'w') as f:
            json.dump(meta, f, indent=2)
        print(f"[FedHybridIDS] Model saved to {path}/")

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _federated_train_ae(self, client_data_flat, X, y,
                             preprocessor, fl_rounds=5, local_epochs=3):
        """Federated training of autoencoder on normal traffic only."""
        flat_size = X.shape[1]
        ae = TrafficAutoencoder(input_size=flat_size, encoding_dim=64).to(self.device)

        for round_num in range(1, fl_rounds + 1):
            weights, sizes = [], []
            for i, (Xc, yc) in enumerate(client_data_flat):
                normal_idx = preprocessor.get_normal_indices(yc)
                normal_X = Xc[normal_idx] if len(normal_idx) > 0 else np.array([])
                client = FedProxClient(i, Xc, yc, self.device, mu=self.mu)
                w = client.train_autoencoder(ae, normal_X, epochs=local_epochs)
                weights.append(w)
                sizes.append(max(len(normal_X), 1))
            ae = self._fedprox_aggregate(ae, weights, sizes)
            print(f"  AE Round {round_num}/{fl_rounds} complete")
        return ae

    def _fedprox_aggregate(self, global_model, client_weights, client_sizes):
        """Weighted FedAvg aggregation (same as FedProx server step)."""
        total = sum(client_sizes)
        avg = copy.deepcopy(client_weights[0])
        for key in avg:
            avg[key] = torch.zeros_like(avg[key], dtype=torch.float32)
        for w, s in zip(client_weights, client_sizes):
            for key in avg:
                avg[key] += w[key].float() * (s / total)
        global_model.load_state_dict(avg)
        return global_model

    def _quick_eval(self, model, client_data, n=512):
        model.eval()
        X, y = client_data
        Xt = torch.FloatTensor(X[:n]).to(self.device)
        with torch.no_grad():
            preds = model(Xt).argmax(dim=1).cpu().numpy()
        model.train()
        return accuracy_score(y[:n], preds)

    def _get_gru_probs(self, model, X_seq, batch_size=512):
        model.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(X_seq), batch_size):
                Xb = torch.FloatTensor(X_seq[i:i+batch_size]).to(self.device)
                p = torch.softmax(model(Xb), dim=1).cpu().numpy()
                probs.append(p)
        return np.vstack(probs)

    def _get_ae_features(self, X, batch_size=512):
        """Get autoencoder reconstruction error as extra feature."""
        if self.ae_model is None:
            return np.zeros((len(X), 1))
        self.ae_model.eval()
        errors = []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                Xb = torch.FloatTensor(X[i:i+batch_size]).to(self.device)
                err = self.ae_model.get_reconstruction_error(Xb)
                errors.extend(err.tolist())
        return np.array(errors).reshape(-1, 1)
