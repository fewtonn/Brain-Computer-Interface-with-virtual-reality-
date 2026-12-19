"""Offline hold-out and cross-subject evaluation script for the Motor Imagery EEG classifier.

Supports:
  - 20% stratified hold-out evaluation across all `.mat` sessions in a directory
  - Single-subject evaluation (zero-shot with Euclidean Alignment or 20%/80% fine-tuning calibration)
  - Optional Test-Time Augmentation (TTA across ±50 ms shifts)
  - Optional confusion matrix figure export

Example:
    python scripts/evaluate_model.py --data-dir data/raw --model models/Modelo_BCI_2Classes_Acc_90.38.h5
    python scripts/evaluate_model.py --subject-file data/raw/CLA-SubjectF-150917-3St-LRHand.mat --calibrate
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import load_model

from config import (
    BANDPASS_HIGHCUT_HZ,
    BANDPASS_LOWCUT_HZ,
    CLASS_NAMES_BINARY,
    DEFAULT_MODEL_PATH,
    RAW_DATA_DIR,
)
from src.preprocessing import extract_mat_epochs, zscore_normalize


def prepare_model_input(epochs_ch_first: np.ndarray, base_duration: int, margin: int = 0) -> np.ndarray:
    """Slice base epoch window, Z-score normalize per channel, and transpose to (N, T, C)."""
    seg = epochs_ch_first[:, :, margin : margin + base_duration]
    norm = zscore_normalize(seg, axis=2)
    return np.transpose(norm, (0, 2, 1)).astype(np.float32)


def predict_with_tta(
    model,
    epochs_ext: np.ndarray,
    base_duration: int,
    margin: int,
    shifts: tuple[int, ...] = (-10, -5, 0, 5, 10),
) -> np.ndarray:
    """Average predicted probabilities across small temporal shifts (±50 ms at 200 Hz)."""
    probs = []
    for d in shifts:
        start = margin + d
        if start < 0 or start + base_duration > epochs_ext.shape[2]:
            continue
        seg = epochs_ext[:, :, start : start + base_duration]
        x_in = np.transpose(zscore_normalize(seg, axis=2), (0, 2, 1)).astype(np.float32)
        probs.append(model.predict(x_in, verbose=0))
    return np.mean(probs, axis=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained EEG Motor Imagery CNN model.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to Keras .h5 model.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR, help="Directory with Kaya .mat files.")
    parser.add_argument("--subject-file", type=Path, default=None, help="Single .mat file for cross-subject test.")
    parser.add_argument("--referencing", choices=["a1_a2", "car"], default="a1_a2", help="Spatial referencing method.")
    parser.add_argument("--lowcut", type=float, default=BANDPASS_LOWCUT_HZ, help="Bandpass low cutoff (Hz).")
    parser.add_argument("--highcut", type=float, default=BANDPASS_HIGHCUT_HZ, help="Bandpass high cutoff (Hz).")
    parser.add_argument("--no-ea", action="store_true", help="Disable session-wise Euclidean Alignment.")
    parser.add_argument("--calibrate", action="store_true", help="Fine-tune on 20%% of target subject trials.")
    parser.add_argument("--tta", action="store_true", help="Enable ±50 ms Test-Time Augmentation.")
    parser.add_argument("--save-cm", type=Path, default=None, help="Optional output PNG path for confusion matrix.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model file not found: {args.model}")

    model = load_model(args.model)
    is_binary = model.output_shape[-1] == 1
    use_ea = not args.no_ea
    margin = 20 if args.tta else 0

    if args.subject_file is not None:
        if not args.subject_file.exists():
            raise FileNotFoundError(f"Subject .mat file not found: {args.subject_file}")
        x_ext, y_all, dur_base, _ = extract_mat_epochs(
            str(args.subject_file),
            lowcut=args.lowcut,
            highcut=args.highcut,
            referencing=args.referencing,
            use_euclidean_alignment=use_ea,
            margin_samples=margin,
        )
        if args.calibrate:
            idx = np.arange(len(y_all))
            idx_cal, idx_test = train_test_split(idx, test_size=0.80, random_state=42, stratify=y_all)
            x_cal = prepare_model_input(x_ext[idx_cal], dur_base, margin)
            y_cal = y_all[idx_cal]
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=2e-4),
                loss="binary_crossentropy" if is_binary else "sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            model.fit(x_cal, y_cal, epochs=15, batch_size=16, verbose=0)
            x_test_ext, y_test = x_ext[idx_test], y_all[idx_test]
            title = "Cross-Subject Calibrated (20% Fine-Tune / 80% Test)"
        else:
            x_test_ext, y_test = x_ext, y_all
            title = f"Cross-Subject Zero-Shot ({'EA' if use_ea else 'No EA'})"
    else:
        if not args.data_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {args.data_dir}\n"
                "Download the Kaya et al. (2018) .mat files (see data/README.md) or pass --data-dir."
            )
        mat_files = sorted(args.data_dir.glob("*.mat"))
        if not mat_files:
            raise FileNotFoundError(f"No .mat files found in {args.data_dir}")

        list_x, list_y = [], []
        dur_base = 200
        for mat_file in mat_files:
            ep, lb, dur_base, _ = extract_mat_epochs(
                str(mat_file),
                lowcut=args.lowcut,
                highcut=args.highcut,
                referencing=args.referencing,
                use_euclidean_alignment=use_ea,
                margin_samples=margin,
            )
            if len(ep) > 0:
                list_x.append(ep)
                list_y.append(lb)

        x_ext_all = np.concatenate(list_x, axis=0)
        y_all = np.concatenate(list_y, axis=0)
        _, x_test_ext, _, y_test = train_test_split(
            x_ext_all, y_all, test_size=0.20, random_state=1, stratify=y_all
        )
        title = "20% Stratified Hold-Out Test Set"

    if args.tta:
        probs = predict_with_tta(model, x_test_ext, dur_base, margin)
    else:
        x_test = prepare_model_input(x_test_ext, dur_base, margin)
        probs = model.predict(x_test, verbose=0)

    y_pred = (probs[:, 0] >= 0.5).astype(int) if is_binary else np.argmax(probs, axis=1)

    acc = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("=" * 60)
    print(f"Evaluation: {title}")
    print(f"Samples: {len(y_test)} | Referencing: {args.referencing} | Bandpass: {args.lowcut}-{args.highcut} Hz | EA: {use_ea}")
    print(f"Accuracy: {acc * 100:.2f}% | Cohen's Kappa: {kappa:.4f}")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES_BINARY, digits=4))

    if args.save_cm is not None:
        args.save_cm.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_NAMES_BINARY,
            yticklabels=CLASS_NAMES_BINARY,
        )
        plt.title(f"{title}\nAccuracy: {acc * 100:.2f}% | Kappa: {kappa:.3f}")
        plt.xlabel("Predicted Class")
        plt.ylabel("True Class")
        plt.tight_layout()
        plt.savefig(args.save_cm, dpi=150)
        plt.close()
        print(f"Saved confusion matrix to: {args.save_cm}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
