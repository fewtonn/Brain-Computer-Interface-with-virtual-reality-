"""Unit tests for biomedical signal processing, EDF+ export, acquisition, and model inference."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from config import CHANNELS_16, DEFAULT_MODEL_PATH, DEFAULT_SFREQ
from src.acquisition import Aquisicao
from src.edf_export import salvar_edf_mais, sanitizar_marcacoes
from src.preprocessing import (
    apply_bandpass,
    apply_car,
    euclidean_alignment,
    rereference_a1_a2,
    zscore_normalize,
)


class TestSignalProcessingPipeline(unittest.TestCase):
    def test_car_zero_mean_across_channels(self):
        rng = np.random.default_rng(0)
        x = rng.normal(5.0, 2.0, size=(16, 200))
        car = apply_car(x, channel_axis=0)
        np.testing.assert_allclose(np.mean(car, axis=0), np.zeros(200), atol=1e-10)

    def test_rereference_a1_a2(self):
        x = np.ones((21, 100), dtype=np.float64) * 10.0
        x[10, :] = 4.0  # A1
        x[11, :] = 6.0  # A2 -> avg = 5.0
        out = rereference_a1_a2(x)
        np.testing.assert_allclose(out[0, :], np.full(100, 5.0), atol=1e-10)

    def test_bandpass_preserves_mu_and_attenuates_dc_and_60hz(self):
        fs = 200.0
        t = np.arange(1000) / fs
        mu = np.sin(2 * np.pi * 10.0 * t)
        hf_noise = np.sin(2 * np.pi * 65.0 * t)
        dc = 15.0
        sig = (dc + mu + hf_noise)[None, :]

        filt = apply_bandpass(sig, sfreq=fs, lowcut=0.5, highcut=35.0, axis=1)
        # Inspect steady-state middle segment
        mid = filt[0, 200:800]
        # DC should be removed
        self.assertLess(abs(np.mean(mid)), 0.05)
        # Filtered signal should correlate strongly with pure 10 Hz Mu wave
        corr = np.corrcoef(mid, mu[200:800])[0, 1]
        self.assertGreater(corr, 0.99)

    def test_euclidean_alignment_whitens_mean_covariance(self):
        rng = np.random.default_rng(7)
        # Well-conditioned correlated multi-channel mixing matrix
        mixing = np.eye(16) + 0.25 * rng.normal(0.0, 1.0, size=(16, 16))
        raw = rng.normal(0.0, 1.0, size=(20, 16, 200))
        correlated = np.einsum("ij,njt->nit", mixing, raw)

        aligned = euclidean_alignment(correlated)
        covs = []
        for ep in aligned:
            ep_c = ep - ep.mean(axis=1, keepdims=True)
            covs.append((ep_c @ ep_c.T) / ep.shape[1])
        mean_cov = np.mean(covs, axis=0)
        np.testing.assert_allclose(mean_cov, np.eye(16), atol=1e-2)

    def test_zscore_normalize(self):
        rng = np.random.default_rng(1)
        x = rng.normal(3.0, 4.0, size=(4, 16, 200))
        z = zscore_normalize(x, axis=2)
        np.testing.assert_allclose(z.mean(axis=2), np.zeros((4, 16)), atol=1e-6)
        np.testing.assert_allclose(z.std(axis=2), np.ones((4, 16)), atol=1e-4)


class TestAcquisitionAndEDF(unittest.TestCase):
    def test_acquisition_fifo_and_electrode_synonyms(self):
        acq = Aquisicao(len_data=50, num_canais=16, fs=200.0)
        acq.channels = {"Fp1": 0, "T7": 3, "P7": 5}
        block = np.arange(10 * 16, dtype=float).reshape(10, 16)
        acq.alimentar_bloco_externo(block)

        self.assertEqual(acq.valid_samples, 10)
        self.assertEqual(acq.amostras_totais, 10)
        # T3 should resolve to T7 (index 3); T5 should resolve to P7 (index 5)
        self.assertEqual(acq.resolver_indice_canal("T3"), 3)
        self.assertEqual(acq.resolver_indice_canal("T5"), 5)
        extracted = acq.pegar_canais_especificos(["Fp1", "T3", "T5"])
        self.assertEqual(extracted.shape, (50, 3))
        np.testing.assert_allclose(extracted[-10:, 1], block[:, 3])

    def test_edf_export_and_marker_sanitization(self):
        dirty = [
            [100, 300, 0, 0],
            [100, 300, 0, 0],  # duplicate
            [250, 450, 1, 1],  # overlaps previous
            [500, 400, 1, 1],  # invalid end <= start
            [600, 800, 1, 1],  # valid
        ]
        clean = sanitizar_marcacoes(dirty, n_amostras=1000)
        self.assertEqual(len(clean), 2)

        data = np.random.default_rng(2).normal(0.0, 10.0, size=(1000, 16))
        with tempfile.TemporaryDirectory() as tmpdir:
            edf_path = Path(tmpdir) / "test.edf"
            out_path = salvar_edf_mais(
                str(edf_path),
                data,
                canais=CHANNELS_16,
                fs=DEFAULT_SFREQ,
                marcacoes=clean,
                nomes_classes=["Left", "Right"],
            )
            self.assertTrue(Path(out_path).exists())
            raw_bytes = edf_path.read_bytes()
            # Standard EDF+ version header starts with '0       ' and contains 'EDF+C'
            self.assertTrue(raw_bytes.startswith(b"0       "))
            self.assertIn(b"EDF+C", raw_bytes[:256])


class TestPretrainedModel(unittest.TestCase):
    def test_model_loads_and_predicts_valid_probabilities(self):
        if not DEFAULT_MODEL_PATH.exists():
            self.skipTest("Pretrained model file missing")
        from tensorflow.keras.models import load_model

        model = load_model(DEFAULT_MODEL_PATH)
        dummy = np.random.default_rng(3).normal(0.0, 1.0, size=(4, 200, 16)).astype(np.float32)
        probs = model.predict(dummy, verbose=0)
        self.assertEqual(probs.shape, (4, 1))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))


if __name__ == "__main__":
    unittest.main()
