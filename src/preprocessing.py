"""Biomedical EEG signal preprocessing, alignment, and epoch extraction utilities.

Single source of truth shared by offline training, hold-out/cross-subject evaluation,
and real-time LSL/OpenBCI inference.
"""

from __future__ import annotations

import numpy as np
import scipy.io
from scipy.signal import butter, filtfilt, sosfiltfilt

from config import (
    BANDPASS_HIGHCUT_HZ,
    BANDPASS_LOWCUT_HZ,
    BANDPASS_ORDER,
    CLASS_MAP_BINARY,
    EPOCH_TMAX,
    EPOCH_TMIN,
    INDICES_16,
    INDICES_A1_A2,
)


def apply_car(eeg_data: np.ndarray, channel_axis: int = 0) -> np.ndarray:
    """Apply Common Average Reference (CAR) across channels."""
    return eeg_data - np.mean(eeg_data, axis=channel_axis, keepdims=True)


def rereference_a1_a2(
    eeg_full: np.ndarray,
    indices_a1_a2: list[int] | None = None,
) -> np.ndarray:
    """Re-reference EEG channels to linked earlobes (A1/A2 average).

    Removes hardware reference distortion reported in Kaya et al. (2018),
    where raw recordings use a weighted central reference.
    Expects shape ``(n_channels, n_samples)``.
    """
    idx = INDICES_A1_A2 if indices_a1_a2 is None else indices_a1_a2
    ref = 0.5 * (eeg_full[idx[0], :] + eeg_full[idx[1], :])
    return eeg_full - ref[np.newaxis, :]


def apply_bandpass(
    eeg_data: np.ndarray,
    sfreq: float,
    lowcut: float = BANDPASS_LOWCUT_HZ,
    highcut: float = BANDPASS_HIGHCUT_HZ,
    order: int = BANDPASS_ORDER,
    axis: int = 1,
    use_sos: bool = True,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter safely along the time axis."""
    nyquist = 0.5 * float(sfreq)
    n_samples = eeg_data.shape[axis]
    if lowcut <= 0 or highcut >= nyquist or lowcut >= highcut or n_samples < 15:
        return eeg_data

    low = lowcut / nyquist
    high = highcut / nyquist
    if use_sos:
        sos = butter(order, [low, high], btype="band", output="sos")
        padlen = min(3 * (2 * len(sos) + 1), n_samples - 1)
        if padlen < 1:
            return eeg_data
        return sosfiltfilt(sos, eeg_data, axis=axis, padlen=padlen)

    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, eeg_data, axis=axis)


def euclidean_alignment(epochs: np.ndarray, reg_eps: float = 1e-4) -> np.ndarray:
    """Apply session-wise Euclidean Alignment (He & Wu, 2019) to EEG epochs.

    Computes the arithmetic mean covariance matrix ``R_mean`` across trials in a
    session and whitens each epoch by ``R_mean^{-1/2}`` to reduce inter-subject
    and inter-session covariate shift.

    Args:
        epochs: Array of shape ``(n_epochs, n_channels, n_samples)``.
        reg_eps: Relative eigenvalue floor for numerical stability.

    Returns:
        Aligned float32 array of shape ``(n_epochs, n_channels, n_samples)``.
    """
    n_ep, n_ch, n_pts = epochs.shape
    if n_ep == 0:
        return epochs.astype(np.float32)

    covs = np.zeros((n_ep, n_ch, n_ch), dtype=np.float64)
    for i in range(n_ep):
        ep = epochs[i] - np.mean(epochs[i], axis=1, keepdims=True)
        covs[i] = (ep @ ep.T) / float(n_pts)

    r_mean = np.mean(covs, axis=0)
    eigvals, eigvecs = np.linalg.eigh(r_mean)
    eigvals_reg = np.maximum(eigvals, reg_eps * np.max(eigvals))
    r_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals_reg)) @ eigvecs.T

    aligned = np.empty_like(epochs, dtype=np.float32)
    for i in range(n_ep):
        aligned[i] = (r_inv_sqrt @ epochs[i]).astype(np.float32)
    return aligned


def zscore_normalize(data: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    """Standardize array along ``axis`` to zero mean and unit variance."""
    mean = np.mean(data, axis=axis, keepdims=True)
    std = np.std(data, axis=axis, keepdims=True)
    return (data - mean) / (std + eps)


def detect_mat_fields(struct) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    """Automatically locate EEG matrix, marker vector, and sampling rate in a Kaya .mat struct."""
    eeg_data, marker_channel, sfreq = None, None, 200
    for item in struct:
        if isinstance(item, (int, float, np.integer, np.floating)) and (100 <= item <= 2000):
            sfreq = int(item)
        elif isinstance(item, np.ndarray) and item.size > 0:
            shape = item.shape
            if len(shape) == 2:
                if shape[0] in (21, 22, 64, 65) and shape[1] > 1000:
                    eeg_data = item
                elif shape[1] in (21, 22, 64, 65) and shape[0] > 1000:
                    eeg_data = item.T
            if (len(shape) == 1 and shape[0] > 1000) or (
                len(shape) == 2 and (1 in shape) and item.size > 1000
            ):
                flat = item.flatten()
                if np.max(flat) <= 100:
                    marker_channel = flat
    return eeg_data, marker_channel, sfreq


def extract_mat_epochs(
    mat_path: str,
    class_map: dict[int, int] | None = None,
    t_before: float = EPOCH_TMIN,
    t_after: float = EPOCH_TMAX,
    lowcut: float = BANDPASS_LOWCUT_HZ,
    highcut: float = BANDPASS_HIGHCUT_HZ,
    referencing: str = "a1_a2",
    use_euclidean_alignment: bool = False,
    margin_samples: int = 0,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Load a Kaya et al. (2018) `.mat` session and extract preprocessed EEG epochs.

    Args:
        mat_path: Path to `.mat` file containing struct ``o``.
        class_map: Mapping from raw marker codes to class indices.
        t_before: Pre-cue window duration in seconds.
        t_after: Post-cue window duration in seconds.
        lowcut: Bandpass low cutoff (Hz).
        highcut: Bandpass high cutoff (Hz).
        referencing: ``'a1_a2'`` (linked earlobes, matching training notebook) or ``'car'``.
        use_euclidean_alignment: Whether to apply session-wise Euclidean Alignment.
        margin_samples: Optional symmetric extra margin on each side for time-shift augmentation.

    Returns:
        Tuple ``(epochs, labels, base_duration_samples, sfreq)`` where ``epochs`` has
        shape ``(n_epochs, 16, base_duration_samples + 2 * margin_samples)``.
    """
    cmap = CLASS_MAP_BINARY if class_map is None else class_map
    mat = scipy.io.loadmat(mat_path, squeeze_me=True)
    struct = mat["o"].item()
    eeg_full, marker_channel, sfreq = detect_mat_fields(struct)
    if eeg_full is None or marker_channel is None:
        raise ValueError(f"Could not detect EEG data and markers in {mat_path}")

    min_len = min(eeg_full.shape[1], len(marker_channel))
    eeg_full = eeg_full[:, :min_len].astype(np.float64)
    marker_channel = marker_channel[:min_len]

    if referencing == "a1_a2":
        eeg_full = rereference_a1_a2(eeg_full)
        eeg_16 = eeg_full[INDICES_16, :]
    elif referencing == "car":
        eeg_16 = apply_car(eeg_full[INDICES_16, :], channel_axis=0)
    else:
        eeg_16 = eeg_full[INDICES_16, :]

    eeg_16 = apply_bandpass(eeg_16, sfreq=sfreq, lowcut=lowcut, highcut=highcut, axis=1)

    n_before = int(t_before * sfreq)
    n_after = int(t_after * sfreq)
    base_duration = n_before + n_after
    total_duration = base_duration + 2 * margin_samples

    prev_marker = np.roll(marker_channel, 1)
    prev_marker[0] = 0
    event_indices = np.where((prev_marker == 0) & (marker_channel > 0))[0]

    epochs_list, labels_list = [], []
    for idx in event_indices:
        code = int(marker_channel[idx])
        if code in cmap:
            start = idx - n_before - margin_samples
            end = start + total_duration
            if start >= 0 and end <= eeg_16.shape[1]:
                ep = eeg_16[:, start:end]
                if ep.shape[1] == total_duration:
                    epochs_list.append(ep)
                    labels_list.append(cmap[code])

    epochs = np.asarray(epochs_list, dtype=np.float32)
    labels = np.asarray(labels_list, dtype=np.int32)
    if use_euclidean_alignment and len(epochs) > 0:
        epochs = euclidean_alignment(epochs)

    return epochs, labels, base_duration, sfreq


# =============================================================================
# Real-Time GUI Helper Wrappers (time-first 2D shape: (n_samples, n_channels))
# =============================================================================
def normalizar_zscore_2d(dados_2d: np.ndarray) -> np.ndarray:
    """Z-score normalize a 2D (n_samples, n_channels) EEG window per channel."""
    return zscore_normalize(dados_2d, axis=0)


def aplicar_filtro_bandpass_seguro(
    dados_2d: np.ndarray,
    sfreq: float,
    lowcut: float = BANDPASS_LOWCUT_HZ,
    highcut: float = BANDPASS_HIGHCUT_HZ,
    order: int = BANDPASS_ORDER,
) -> np.ndarray:
    """Safe zero-phase Butterworth SOS bandpass for real-time 2D (n_samples, n_channels) data."""
    try:
        return apply_bandpass(
            dados_2d, sfreq=sfreq, lowcut=lowcut, highcut=highcut, order=order, axis=0, use_sos=True
        )
    except Exception:
        return dados_2d


def extrair_janelas_cue_locked(buf, offs, pts_reais, pts_saida, margem_max, n_validos, preprocessar):
    """Extract cue-locked windows from the circular FIFO buffer for inference or TTA."""
    offs = [int(o) for o in offs]
    if not offs or min(offs) < 0:
        return None
    minimo = pts_reais + max(offs)
    n_validos = min(int(n_validos), buf.shape[0])
    if n_validos < minimo:
        return None
    margem = max(0, min(int(margem_max), n_validos - minimo))
    seg = buf[-(minimo + margem):, :]
    filt = preprocessar(seg) if preprocessar is not None else seg
    L = filt.shape[0]
    janelas = []
    for off in offs:
        w = filt[L - off - pts_reais: L - off, :]
        if w.shape[0] != pts_saida:
            from scipy.signal import resample
            w = resample(w, pts_saida, axis=0)
        janelas.append(normalizar_zscore_2d(w))
    return np.array(janelas, dtype=np.float32)
