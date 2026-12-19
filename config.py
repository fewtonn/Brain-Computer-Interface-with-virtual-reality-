"""Centralized configuration for the Real-Time EEG Motor Imagery BCI-VR system."""

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CHANNEL_MAPS_DIR = DATA_DIR / "channel_maps"
MODELS_DIR = ROOT_DIR / "models"

DEFAULT_MODEL_PATH = MODELS_DIR / "Modelo_BCI_2Classes_Acc_90.38.h5"

# Signal & dataset constants (Kaya et al., 2018 — Nature Scientific Data)
DEFAULT_SFREQ = 200.0
EPOCH_TMIN = 0.0
EPOCH_TMAX = 1.0
TIME_SHIFT_MARGIN_SAMPLES = 20  # ±100 ms at 200 Hz

# Filtering parameters (Butterworth zero-phase bandpass)
# 0.5–35.0 Hz preserves Slow Cortical Potentials (<5 Hz) + Mu (8–12 Hz) & Beta (13–30 Hz)
BANDPASS_LOWCUT_HZ = 0.5
BANDPASS_HIGHCUT_HZ = 35.0
BANDPASS_ORDER = 4

# Original 21 EEG channel order in Kaya et al. (2018) CLA .mat files
CHANNELS_21_ORIGINAL = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "A1", "A2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]

# 16-channel subset used across training, offline evaluation, and real-time OpenBCI/LSL inference
CHANNELS_16 = [
    "Fp1", "F7", "F3", "T3", "C3", "T5", "P3", "O1",
    "Fp2", "F4", "F8", "C4", "T4", "P4", "T6", "O2",
]

INDICES_16 = [CHANNELS_21_ORIGINAL.index(ch) for ch in CHANNELS_16]
INDICES_A1_A2 = [CHANNELS_21_ORIGINAL.index("A1"), CHANNELS_21_ORIGINAL.index("A2")]

# International 10-20 <-> 10-10 electrode nomenclature synonyms
ELECTRODE_SYNONYMS = {
    "T3": "T7", "T7": "T3",
    "T4": "T8", "T8": "T4",
    "T5": "P7", "P7": "T5",
    "T6": "P8", "P8": "T6",
    "M1": "A1", "A1": "M1", "TP9": "M1",
    "M2": "A2", "A2": "M2", "TP10": "M2",
}

# Binary Left vs. Right Hand Motor Imagery class mapping
CLASS_MAP_BINARY = {
    1: 0,  # Left Hand Motor Imagery
    2: 1,  # Right Hand Motor Imagery
}
CLASS_NAMES_BINARY = ["Left Hand (0)", "Right Hand (1)"]

# Unity VR ZeroMQ / UDP communication defaults
UNITY_ZMQ_PORT = 5555
UNITY_UDP_PORT = 12346
