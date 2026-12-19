"""Zero-dataset end-to-end smoke test for the EEG Motor Imagery BCI pipeline.

Generates synthetic 16-channel EEG @ 200 Hz with simulated Mu (10 Hz) and Beta (20 Hz)
sensorimotor rhythms + broadband noise, then runs:
  1. Spatial re-referencing (CAR)
  2. Zero-phase Butterworth bandpass filtering (0.5–35.0 Hz)
  3. Session-wise Euclidean Alignment
  4. Per-channel Z-score normalization
  5. Real-time inference with the pretrained Keras `.h5` model
  6. Pure-NumPy EDF+ export with synchronized event annotations

Run:
    python scripts/demo_synthetic.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from tensorflow.keras.models import load_model

from config import CHANNELS_16, DEFAULT_MODEL_PATH, DEFAULT_SFREQ
from src.edf_export import salvar_edf_mais, sanitizar_marcacoes
from src.preprocessing import apply_bandpass, apply_car, euclidean_alignment, zscore_normalize


def generate_synthetic_eeg(
    n_epochs: int = 8,
    n_channels: int = 16,
    n_samples: int = 200,
    sfreq: float = DEFAULT_SFREQ,
    seed: int = 42,
) -> np.ndarray:
    """Create synthetic 16-ch EEG epochs with Mu/Beta oscillations + 60 Hz & DC drift."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / sfreq
    epochs = np.zeros((n_epochs, n_channels, n_samples), dtype=np.float64)

    for i in range(n_epochs):
        noise = rng.normal(0.0, 5.0, size=(n_channels, n_samples))
        dc_drift = rng.uniform(-20.0, 20.0, size=(n_channels, 1))
        line_noise = 8.0 * np.sin(2 * np.pi * 60.0 * t)[None, :]
        mu_rhythm = 10.0 * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi))[None, :]
        beta_rhythm = 5.0 * np.sin(2 * np.pi * 20.0 * t + rng.uniform(0, 2 * np.pi))[None, :]
        epochs[i] = noise + dc_drift + line_noise + mu_rhythm + beta_rhythm

    return epochs


def main() -> int:
    print("=== Real-Time EEG Motor Imagery BCI — Synthetic End-to-End Demo ===")
    raw_epochs = generate_synthetic_eeg(n_epochs=8, n_channels=len(CHANNELS_16), n_samples=200)
    print(f"[1/5] Generated synthetic EEG epochs: shape={raw_epochs.shape} (epochs, channels, samples)")

    # 1. CAR + Bandpass per epoch
    processed = np.empty_like(raw_epochs)
    for i in range(len(raw_epochs)):
        ep = apply_car(raw_epochs[i], channel_axis=0)
        ep = apply_bandpass(ep, sfreq=DEFAULT_SFREQ, lowcut=0.5, highcut=35.0, axis=1)
        processed[i] = ep
    print("[2/5] Applied 16-channel CAR + 0.5-35.0 Hz zero-phase Butterworth bandpass.")

    # 2. Session-wise Euclidean Alignment + Z-score
    aligned = euclidean_alignment(processed)
    normed = zscore_normalize(aligned, axis=2)
    x_model = np.transpose(normed, (0, 2, 1)).astype(np.float32)  # (N, 200, 16)
    print(f"[3/5] Applied Euclidean Alignment & Z-score normalization -> model input shape={x_model.shape}")

    # 3. Inference with pretrained model
    if not DEFAULT_MODEL_PATH.exists():
        raise FileNotFoundError(f"Pretrained model not found at {DEFAULT_MODEL_PATH}")
    model = load_model(DEFAULT_MODEL_PATH)
    t0 = time.perf_counter()
    probs = model.predict(x_model, verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_epoch_ms = elapsed_ms / len(x_model)
    print(
        f"[4/5] Loaded {DEFAULT_MODEL_PATH.name} | "
        f"Batch inference: {elapsed_ms:.1f} ms ({per_epoch_ms:.2f} ms/epoch)"
    )
    for idx, p in enumerate(probs[:, 0]):
        pred_label = "Right Hand (1)" if p >= 0.5 else "Left Hand (0)"
        print(f"      Epoch {idx + 1}: P(Right)={p:.4f} -> {pred_label}")

    # 4. Pure-NumPy EDF+ export check
    continuous = np.transpose(processed, (0, 2, 1)).reshape(-1, len(CHANNELS_16))
    markers = sanitizar_marcacoes([[0, 200, 0, 0], [400, 600, 1, 1]], n_amostras=continuous.shape[0])
    with tempfile.TemporaryDirectory() as tmpdir:
        edf_path = Path(tmpdir) / "synthetic_session.edf"
        out_path = salvar_edf_mais(
            str(edf_path),
            continuous,
            canais=CHANNELS_16,
            fs=DEFAULT_SFREQ,
            marcacoes=markers,
            nomes_classes=["Left", "Right"],
            paciente_id="SYNTH_DEMO",
        )
        size_kb = Path(out_path).stat().st_size / 1024.0
        print(f"[5/5] Pure-NumPy EDF+ export succeeded -> {Path(out_path).name} ({size_kb:.1f} KB, {len(markers)} trials)")

    print("\nAll pipeline stages completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
