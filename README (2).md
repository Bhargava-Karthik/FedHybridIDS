# FedHybridIDS

**Federated Hybrid GRU-Autoencoder Intrusion Detection System for Multi-Protocol IoT Security**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0](https://img.shields.io/badge/pytorch-2.0+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Overview

FedHybridIDS is a novel federated learning framework for IoT intrusion detection that addresses three critical gaps in existing FL-IDS systems:

1. **Zero-Day Blindness** — All prior FL-IDS systems use supervised classifiers that cannot detect unknown attacks. FedHybridIDS adds an Autoencoder that flags anomalous traffic it has never seen before.

2. **IID Assumption** — All prior papers assume each IoT device sees the same data. FedHybridIDS explicitly simulates realistic non-IID distributions using Dirichlet distribution.

3. **Single Protocol** — All prior papers train on one protocol. FedHybridIDS trains simultaneously across industrial Modbus TCP/IP and general TCP/IP networks.

### Key Results
- **82.72% accuracy** across 11 attack classes and 2 network protocols
- **100% precision and recall** on Brute Force attacks
- **84% F1-score** on Fuzzing attacks
- **Zero-day detection** — 263 anomalous samples flagged (1.32%)
- Trained on **1.28M Modbus** + **257K UNSW-NB15** samples

---

## Novel Contributions

| Contribution | Description |
|---|---|
| Hybrid GRU-Autoencoder | First FL-IDS combining supervised GRU classifier with unsupervised autoencoder |
| FedProx in FL-IDS | First comparison of FedProx vs FedAvg in intrusion detection context |
| Non-IID Simulation | Dirichlet(α=0.5) client splits modeling real IoT deployment heterogeneity |
| Cross-Protocol Training | First FL-IDS trained across Modbus TCP/IP + general TCP/IP simultaneously |

---

## Architecture

```
IoT Devices (fln)           Central Server
─────────────────           ──────────────
[Local Data]                [Global Model]
     │                            │
     ▼                            │
[GRU Local Train]  ──weights──►  [FedProx Aggregation]
[AE Local Train]                  │
     │                            │
     └──────────◄── updated ──────┘

After FL rounds for W = {1, 5, 10, 15, 20, 30, 40}:
                    ▼
     [GRU probs × 7] + [AE reconstruction error]
                    ▼
         [Random Forest Ensembler]
                    ▼
    11-class attack classification + zero-day flag
```

---

## Project Structure

```
FedHybridIDS/
├── fed_hybrid_ids.py        # Core model: GRU, Autoencoder, FedProx, Ensembler
├── train_hybrid.py          # Training script with 3 modes
├── combine_toniot.py        # TON-IoT dataset combiner
├── convert_unsw.py          # UNSW-NB15 parquet to CSV converter
├── requirements.txt         # Python dependencies
├── saved_model_hybrid/      # Trained model files (auto-created)
│   ├── gru_w1.pt
│   ├── gru_w5.pt
│   ├── gru_w10.pt
│   ├── autoencoder.pt
│   ├── ensembler.pkl
│   ├── preprocessor.pkl
│   └── meta.json
└── README.md
```

---

## Installation

### Step 1 — Clone the repository
```bash
git clone https://github.com/[your-username]/FedHybridIDS.git
cd FedHybridIDS
```

### Step 2 — Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

---

## Datasets

### Dataset 1 — CIC Modbus 2023 (Required)
- **Source:** [UNB CIC Datasets](https://www.unb.ca/cic/datasets/modbus-2023.html)
- **Download:** Free, no account required
- **After download:** Run the combine script (see below)
- **Contains:** 1.28M industrial Modbus TCP/IP network samples, 9 attack types

### Dataset 2 — UNSW-NB15 (Required)
- **Source:** [Kaggle UNSW-NB15](https://www.kaggle.com/datasets/dhoogla/unswnb15)
- **Download:** Free Kaggle account required
- **Files needed:** `UNSW_NB15_training-set.parquet` and `UNSW_NB15_testing-set.parquet`
- **Contains:** 257K general TCP/IP samples including 93K normal traffic

---

## Data Preparation

### Step 1 — Combine Modbus dataset
After downloading and extracting CIC Modbus 2023 into a folder called `Modbus Dataset`:
```bash
python combine_modbus.py
# Creates: data.csv
```

### Step 2 — Convert UNSW-NB15
```bash
pip install pyarrow
python convert_unsw.py
# Creates: unsw_nb15.csv
```

---

## Training

### Quick test (no dataset needed — runs in ~5 minutes)
```bash
python train_hybrid.py --mode synthetic
```

### Full training on real datasets
```bash
python train_hybrid.py \
  --mode full \
  --modbus_path data.csv \
  --unsw_train unsw_nb15.csv \
  --save
```

### Compare FedProx vs FedAvg (for paper results table)
```bash
python train_hybrid.py \
  --mode compare \
  --modbus_path data.csv \
  --unsw_train unsw_nb15.csv
```

### All training options
```
--mode          synthetic | full | compare
--modbus_path   Path to combined Modbus CSV
--unsw_train    Path to UNSW-NB15 CSV
--n_clients     Number of FL clients (default: 4)
--fl_rounds     FL training rounds (default: 5)
--local_epochs  Local epochs per round (default: 3)
--mu            FedProx proximal term (default: 0.01, 0=FedAvg)
--alpha         Dirichlet heterogeneity (default: 0.5)
--window_sizes  Window sizes (default: 1 5 10)
--save          Save trained model to ./saved_model_hybrid/
```

---

## Results

After training completes, results are saved to:
- `hybrid_eval_results.json` — accuracy, precision, recall, F1, confusion matrix
- `comparison_results.json` — FedProx vs FedAvg comparison table
- `saved_model_hybrid/` — all trained model files

View results:
```bash
# Windows
type hybrid_eval_results.json

# Mac/Linux
cat hybrid_eval_results.json
```

### Reproduced Results

| Metric | Value |
|---|---|
| Accuracy | 82.72% |
| Precision | 86.26% |
| Recall | 82.72% |
| F1-Score | 83.65% |
| Brute Force F1 | 100% |
| Fuzzing F1 | 84% |
| Zero-day flagged | 1.32% |

---

## Key Implementation Details

### FedProx Local Training
```python
# Standard cross-entropy loss
ce_loss = criterion(output, y_batch)

# FedProx proximal term — prevents client drift
prox_loss = sum(
    ((p - global_params[n]) ** 2).sum()
    for n, p in local_model.named_parameters()
)
total_loss = ce_loss + (mu / 2) * prox_loss
```

### Non-IID Data Split
```python
# Dirichlet distribution for heterogeneous client splits
proportions = np.random.dirichlet(np.repeat(alpha, n_clients))
# alpha=0.5 creates strongly skewed per-client distributions
```

### Zero-Day Detection
```python
# Autoencoder reconstruction error
errors = autoencoder.get_reconstruction_error(X)
zero_day_flags = errors > tau  # tau = 95th percentile of normal errors
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{fedhybridids2026,
  title={FedHybridIDS: A Privacy-Preserving Federated Learning Framework
         for Multi-Protocol IoT Intrusion Detection Using a Hybrid
         GRU-Autoencoder Architecture},
  author={[Author Name]},
  journal={Graduate Research Report, Auburn University at Montgomery},
  year={2026}
}
```

---

## References

1. McMahan et al., "Communication-efficient learning of deep networks from decentralized data," AISTATS 2017
2. Li et al., "Federated optimization in heterogeneous networks," MLSys 2020
3. Mothukuri et al., "Federated-learning-based anomaly detection for IoT security attacks," IEEE IoT Journal 2022
4. Chen et al., "Intrusion detection for wireless edge networks based on federated learning," IEEE Access 2020
5. Moustafa & Slay, "UNSW-NB15: A comprehensive data set for network intrusion detection," IEEE MilCIS 2015
6. Sasi et al., "CIC Modbus 2023 Dataset," Journal of Information and Intelligence 2024

---

## License

MIT License — see [LICENSE](LICENSE) for details.
