"""
train_hybrid.py — FedHybridIDS Training & Evaluation
=====================================================
Trains the hybrid GRU-Autoencoder federated IDS on multiple datasets.

Usage (copy-paste into PyCharm terminal):

  # Quick test (synthetic only):
  python train_hybrid.py --mode synthetic

  # Full training with all 3 datasets:
  python train_hybrid.py --mode full \
    --modbus_path data.csv \
    --unsw_train UNSW_NB15_training-set.csv \
    --unsw_test UNSW_NB15_testing-set.csv \
    --toniot_path TON_IoT_Network_dataset_train.csv

  # Compare FedProx vs FedAvg (for paper results table):
  python train_hybrid.py --mode compare \
    --modbus_path data.csv \
    --unsw_train UNSW_NB15_training-set.csv
"""

import argparse, json, time, os
import numpy as np
from sklearn.model_selection import train_test_split
from fed_hybrid_ids import (
    FedHybridIDS, MultiDatasetPreprocessor, FedProxClient
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['synthetic', 'full', 'compare'],
                   default='synthetic')
    p.add_argument('--modbus_path', default='data.csv')
    p.add_argument('--unsw_train', default='UNSW_NB15_training-set.csv')
    p.add_argument('--unsw_test',  default='UNSW_NB15_testing-set.csv')
    p.add_argument('--toniot_path', default='TON_IoT_Network_dataset_train.csv')
    p.add_argument('--n_clients', type=int, default=4)
    p.add_argument('--fl_rounds', type=int, default=5)
    p.add_argument('--local_epochs', type=int, default=3)
    p.add_argument('--mu', type=float, default=0.01)
    p.add_argument('--alpha', type=float, default=0.5,
                   help='Dirichlet alpha for non-IID (lower=more heterogeneous)')
    p.add_argument('--window_sizes', type=int, nargs='+', default=[1, 5, 10])
    p.add_argument('--save', action='store_true')
    return p.parse_args()


def print_results(results, label='RESULTS'):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Accuracy : {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall   : {results['recall']:.4f}")
    print(f"  F1-Score : {results['f1_score']:.4f}")
    if 'zero_day_flagged' in results:
        print(f"  Zero-day flagged: {results['zero_day_flagged']} "
              f"({results['zero_day_rate']*100:.2f}%)")
    print()
    print(results.get('classification_report', ''))


def run_synthetic():
    """Quick test run on synthetic data."""
    print("\n[MODE] Synthetic data test run")
    from sklearn.preprocessing import LabelEncoder, RobustScaler
    import pandas as pd

    prep = MultiDatasetPreprocessor()

    # Generate synthetic multi-class data
    np.random.seed(42)
    n, f = 20000, 20
    classes = ['Normal', 'DoS/Flood', 'Reconnaissance', 'Brute Force',
               'Injection', 'Protocol Manipulation', 'Replay/MITM',
               'Exploitation', 'Fuzzing', 'Other Attack']
    X_list, y_list = [], []
    for i, cls in enumerate(classes):
        mean = i * 0.3
        Xc = np.random.normal(mean, 0.5, (n // len(classes), f))
        X_list.append(Xc)
        y_list.extend([cls] * (n // len(classes)))

    X = np.vstack(X_list).astype(np.float32)
    y_raw = np.array(y_list)

    prep.scaler = RobustScaler()
    X = prep.scaler.fit_transform(X)
    prep.label_encoder = LabelEncoder()
    y = prep.label_encoder.fit_transform(y_raw)
    prep.num_classes = len(prep.label_encoder.classes_)
    prep.feature_cols = [f'f{i}' for i in range(f)]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = FedHybridIDS(n_clients=4, mu=0.01)
    model.fit(X_train, y_train, prep,
              fl_rounds=3, local_epochs=2, window_sizes=[1, 5])

    results = model.evaluate(X_test, y_test)
    print_results(results, 'SYNTHETIC TEST RESULTS')

    save_results(results, 'synthetic_results.json')
    return model, prep


def run_full(args):
    """Full training on all available real datasets."""
    print("\n[MODE] Full multi-dataset training")

    prep = MultiDatasetPreprocessor()
    datasets = []

    # Load each available dataset
    if os.path.exists(args.modbus_path):
        datasets.append(prep.load_modbus(args.modbus_path))
    else:
        print(f"[WARN] Modbus not found at {args.modbus_path}")

    if os.path.exists(args.unsw_train):
        test_path = args.unsw_test if os.path.exists(args.unsw_test) else None
        datasets.append(prep.load_unsw_nb15(args.unsw_train, test_path))
    else:
        print(f"[WARN] UNSW-NB15 not found at {args.unsw_train}")

    if os.path.exists(args.toniot_path):
        datasets.append(prep.load_toniot(args.toniot_path))
    else:
        print(f"[WARN] TON-IoT not found at {args.toniot_path}")

    if not datasets:
        print("[ERROR] No datasets found. Running synthetic mode instead.")
        return run_synthetic()

    X, y = prep.harmonize_and_merge(datasets, max_per_dataset=150000)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[SPLIT] Train: {len(X_train)} | Test: {len(X_test)}")

    model = FedHybridIDS(n_clients=args.n_clients, mu=args.mu)
    t0 = time.time()
    model.fit(X_train, y_train, prep,
              fl_rounds=args.fl_rounds,
              local_epochs=args.local_epochs,
              window_sizes=args.window_sizes,
              alpha=args.alpha)
    print(f"\n[TIME] Total training: {(time.time()-t0)/60:.1f} minutes")

    results = model.evaluate(X_test, y_test)
    print_results(results, 'FULL TRAINING RESULTS')
    save_results(results, 'hybrid_eval_results.json')

    if args.save:
        model.save('./saved_model_hybrid')

    return model, prep


def run_compare(args):
    """
    Compare FedProx (mu=0.01) vs FedAvg (mu=0) for paper results table.
    This is a KEY contribution — showing FedProx outperforms FedAvg in non-IID setting.
    """
    print("\n[MODE] FedProx vs FedAvg comparison (for paper Table)")

    prep = MultiDatasetPreprocessor()
    datasets = []

    if os.path.exists(args.modbus_path):
        datasets.append(prep.load_modbus(args.modbus_path))
    if os.path.exists(args.unsw_train):
        datasets.append(prep.load_unsw_nb15(args.unsw_train))

    if not datasets:
        print("[ERROR] No datasets found.")
        return

    X, y = prep.harmonize_and_merge(datasets, max_per_dataset=50000)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    comparison = {}

    for name, mu in [('FedAvg (mu=0)', 0.0), ('FedProx (mu=0.01)', 0.01)]:
        print(f"\n{'='*60}")
        print(f"  Training: {name}")
        print(f"{'='*60}")
        import copy as cp
        prep_copy = cp.deepcopy(prep)

        model = FedHybridIDS(n_clients=args.n_clients, mu=mu)
        model.fit(X_train, y_train, prep_copy,
                  fl_rounds=args.fl_rounds,
                  local_epochs=args.local_epochs,
                  window_sizes=[1, 5],
                  alpha=args.alpha)
        results = model.evaluate(X_test, y_test)
        comparison[name] = {
            'accuracy': results['accuracy'],
            'precision': results['precision'],
            'recall': results['recall'],
            'f1_score': results['f1_score'],
        }
        print_results(results, name)

    print("\n" + "="*60)
    print("  COMPARISON TABLE")
    print("="*60)
    print(f"  {'Method':<25} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8}")
    print("  " + "-"*55)
    for name, r in comparison.items():
        print(f"  {name:<25} {r['accuracy']:>8.4f} {r['precision']:>8.4f} "
              f"{r['recall']:>8.4f} {r['f1_score']:>8.4f}")

    with open('comparison_results.json', 'w') as f:
        json.dump(comparison, f, indent=2)
    print("\n[SAVED] comparison_results.json")


def save_results(results, filename):
    save = {k: v for k, v in results.items()
            if k != 'classification_report'}
    with open(filename, 'w') as f:
        json.dump(save, f, indent=2)
    print(f"[SAVED] {filename}")


if __name__ == '__main__':
    args = parse_args()
    if args.mode == 'synthetic':
        run_synthetic()
    elif args.mode == 'full':
        run_full(args)
    elif args.mode == 'compare':
        run_compare(args)
