from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch

from . import config


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[c for c in config.IDENTIFIER_COLS if c in df.columns]).dropna()

    target_cols = [c for c in (config.LABEL_COL, config.ATTACK_COL) if c in df.columns]
    time_cols = [c for c in config.TIMESTAMP_COLS if c in df.columns]
    feature_cols = [c for c in df.columns if c not in target_cols + time_cols]

    for col in time_cols + feature_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df[feature_cols] = df[feature_cols].mask(df[feature_cols].abs() > 1e14)
    return df.replace([np.inf, -np.inf], np.nan).dropna()


def load_chronological_subset(dataset_name: str, subset_size: int = config.SUBSET_SIZE) -> pd.DataFrame:
    csv_file = config.DATASET_FILES.get(dataset_name)
    if csv_file is None or not csv_file.exists():
        raise FileNotFoundError(f"Dataset file for {dataset_name} not found at {csv_file}")

    print(f"Reading contiguous chronological flows from {csv_file.name}...", flush=True)
    df = pd.read_csv(csv_file, nrows=int(subset_size * 1.05))
    print(f"  Read {len(df):,} raw flows. Cleaning...", flush=True)

    df = clean_dataframe(df)

    if 'FLOW_START_MILLISECONDS' in df.columns and not df['FLOW_START_MILLISECONDS'].is_monotonic_increasing:
        print("  Sorting flows strictly by FLOW_START_MILLISECONDS...", flush=True)
        df = df.sort_values(by='FLOW_START_MILLISECONDS')

    df = df.iloc[:subset_size].reset_index(drop=True)
    print(f"  Final contiguous chronological slice: {len(df):,} flows.", flush=True)
    return df


def generate_sliding_windows(X: np.ndarray, y: np.ndarray, window_size: int = 10, stride: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    if len(X) < window_size:
        raise ValueError(f"Array length {len(X)} is less than window size {window_size}")

    windows = sliding_window_view(X, window_shape=window_size, axis=0).swapaxes(1, 2)[::stride]
    labels = y[window_size - 1 :: stride][:len(windows)]
    return np.ascontiguousarray(windows), np.ascontiguousarray(labels)


def compute_class_weights(y_train: np.ndarray, num_classes: int) -> torch.Tensor:
    classes, counts = np.unique(y_train, return_counts=True)
    weight_dict = dict(zip(classes, counts))
    weights = np.ones(num_classes, dtype=np.float32)
    total_samples = len(y_train)

    for cls in range(num_classes):
        if cls in weight_dict and weight_dict[cls] > 0:
            weights[cls] = total_samples / (len(classes) * weight_dict[cls])

    weights /= np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def prepare_temporal_benchmark_data(df: pd.DataFrame, mode: str = 'binary') -> Dict[str, Any]:
    print(f"\n--- Preparing Temporal Data ({mode.upper()}) ---", flush=True)

    if mode == 'binary':
        if config.LABEL_COL not in df.columns:
            raise ValueError(f"Missing {config.LABEL_COL} in dataset.")
        y_all = df[config.LABEL_COL].astype(int).values
        class_names = ['Benign', 'Attack']
    elif mode == 'multiclass':
        if config.ATTACK_COL not in df.columns:
            raise ValueError(f"Missing {config.ATTACK_COL} in dataset.")
        le = LabelEncoder()
        y_all = le.fit_transform(df[config.ATTACK_COL].astype(str))
        class_names = list(le.classes_)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    num_classes = len(class_names)
    exclude_cols = set(config.IDENTIFIER_COLS + config.TIMESTAMP_COLS + [config.LABEL_COL, config.ATTACK_COL])
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    num_features = len(feature_cols)

    print(f"  Input Features ({num_features}): {feature_cols[:5]} ... {feature_cols[-3:]}")
    print(f"  Classes ({num_classes}): {class_names}")

    n = len(df)
    n_train = int(config.TRAIN_RATIO * n)
    n_val = int(config.VAL_RATIO * n)
    gap = config.SPLIT_BOUNDARY_GAP

    val_start = n_train + gap
    val_end = val_start + n_val
    test_start = val_end + gap

    X_raw = df[feature_cols].to_numpy(dtype=np.float32)
    X_train_raw, y_train_raw = X_raw[:n_train], y_all[:n_train]
    X_val_raw, y_val_raw = X_raw[val_start:val_end], y_all[val_start:val_end]
    X_test_raw, y_test_raw = X_raw[test_start:], y_all[test_start:]

    print("  Raw Chronological Splits:")
    print(f"    Train: {len(X_train_raw):,} flows [0 : {n_train}]")
    print(f"    Gap 1: {gap} flows dropped [{n_train} : {val_start}]")
    print(f"    Val:   {len(X_val_raw):,} flows [{val_start} : {val_end}]")
    print(f"    Gap 2: {gap} flows dropped [{val_end} : {test_start}]")
    print(f"    Test:  {len(X_test_raw):,} flows [{test_start} : {n}]")

    scaler = StandardScaler()
    X_train_scaled = np.nan_to_num(scaler.fit_transform(X_train_raw), nan=0.0, posinf=1.0, neginf=-1.0)
    X_val_scaled = np.nan_to_num(scaler.transform(X_val_raw), nan=0.0, posinf=1.0, neginf=-1.0)
    X_test_scaled = np.nan_to_num(scaler.transform(X_test_raw), nan=0.0, posinf=1.0, neginf=-1.0)

    print(f"  Generating sliding windows (W={config.WINDOW_SIZE})...", flush=True)
    X_train_w, y_train_w = generate_sliding_windows(X_train_scaled, y_train_raw, config.WINDOW_SIZE, config.TRAIN_STRIDE)
    X_val_w, y_val_w = generate_sliding_windows(X_val_scaled, y_val_raw, config.WINDOW_SIZE, config.VAL_STRIDE)
    X_test_w, y_test_w = generate_sliding_windows(X_test_scaled, y_test_raw, config.WINDOW_SIZE, config.TEST_STRIDE)

    print(f"    Train Windows: {X_train_w.shape} (stride {config.TRAIN_STRIDE})")
    print(f"    Val Windows:   {X_val_w.shape} (stride {config.VAL_STRIDE})")
    print(f"    Test Windows:  {X_test_w.shape} (stride {config.TEST_STRIDE})")

    return {
        'X_train': X_train_w,
        'y_train': y_train_w,
        'X_val': X_val_w,
        'y_val': y_val_w,
        'X_test': X_test_w,
        'y_test': y_test_w,
        'class_weights': compute_class_weights(y_train_w, num_classes),
        'class_names': class_names,
        'feature_names': feature_cols,
        'num_features': num_features,
        'num_classes': num_classes,
        'scaler': scaler,
        'mode': mode,
    }
