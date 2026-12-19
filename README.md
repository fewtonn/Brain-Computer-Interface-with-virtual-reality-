# Real-Time EEG Motor Imagery Brain-Computer Interface (BCI) & Virtual Reality Integration

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow / Keras](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **biomedical signal processing, deep learning, and real-time neurofeedback system** for **16-channel EEG Motor Imagery (Left vs. Right Hand)** decoding, integrated with **Unity Virtual Reality (VR)** over ZeroMQ and equipped with a standalone **pure-NumPy EDF+ exporter** compatible with EEGLAB/BIOSIG.

Developed as part of undergraduate computational neuroscience and neuroengineering research at **LABIOS — Federal University of Bahia (UFBA)**.

---

## System Architecture

```mermaid
flowchart LR
    A["EEG Acquisition<br/>(LSL / OpenBCI UDP / Curry TCP)"] --> B["FIFO Ring Buffer<br/>(16–64+ ch, 200 Hz)"]
    B --> C["DSP Pipeline<br/>(A1/A2 or CAR • 0.5–35 Hz SOS<br/>Euclidean Alignment • Z-Score)"]
    C --> D["1D-CNN + SeparableConv1D<br/>(Real-Time Inference +<br/>Online Transfer Learning)"]
    D --> E["ZeroMQ PUB (TCP:5555)<br/>Unity VR Controller"]
    D --> F["PyQt5 BCI Control Center<br/>(Neurofeedback & Telemetry)"]
    B --> G["Pure-NumPy EDF+ Exporter<br/>(Continuous EEG + Annotations)"]
```

---

## Key Technical Highlights

- **Biomedical Signal Processing (`src/preprocessing.py`)**
  - **Spatial Re-referencing:** Supports linked-earlobe re-referencing (`A1/A2` average, correcting the hardware reference distortion in Kaya et al., 2018) and 16-channel **Common Average Reference (CAR)** for live OpenBCI/LSL acquisition.
  - **Zero-Phase Bandpass Filtering:** 4th-order Butterworth SOS filter (`0.5–35.0 Hz`), preserving **Slow Cortical Potentials (SCP/ERP < 5 Hz)** alongside sensorimotor **Mu (8–12 Hz)** and **Beta (13–30 Hz)** rhythms.
  - **Cross-Subject Domain Adaptation:** Session-wise **Euclidean Alignment (EA)** ($\mathbf{R}^{-1/2} \mathbf{X}_i$ with regularized eigendecomposition) to reduce inter-subject and inter-session covariance shift.
  - **Leakage-Free Augmentation & TTA:** Symmetric `±100 ms` cue-locked time-shift augmentation during training and `±50 ms` Test-Time Augmentation (TTA) at evaluation.
- **Deep Learning Architecture (`notebooks/train_motor_imagery_cnn.ipynb`)**
  - Compact temporal/separable convolutional architecture (`Conv1D` + `SeparableConv1D` + `BatchNormalization` + `ELU` + `SpatialDropout1D` + `max_norm` constraints) tuned via **KerasTuner**.
  - Supports **online multi-epoch transfer learning / subject calibration** in a thread-safe `QThread` worker (`src/inference_worker.py`).
- **Real-Time Acquisition & VR Bridge (`src/acquisition.py`, `src/unity_sender.py`)**
  - Multi-protocol ingestion (**Lab Streaming Layer**, **UDP JSON**, **TCP binary float32**) with automatic LSL XML electrode discovery, 10-20/10-10 electrode synonym resolution (`T3↔T7`, `T4↔T8`, `T5↔P7`, `T6↔P8`), and OpenBCI 8+8 Daisy packet stitching.
  - Non-blocking **ZeroMQ PUB** bridge (`tcp://*:5555`) with heartbeat support for Unity VR synchronization.
- **Pure-NumPy EDF+ Export (`src/edf_export.py`)**
  - Exports continuous multi-channel EEG and synchronized cue/prediction annotations directly to standard **EDF+C** without requiring `mne` or `pyedflib`, plus marker sanitization (deduplication and overlap removal).

---

## Dataset Reference & Setup

This project is trained and evaluated on the **Left vs. Right Hand Motor Imagery** subset of the public EEG Motor Imagery dataset by **Kaya et al. (2018)**:

- **Dataset Download (Figshare):** [A large electroencephalographic motor imagery dataset for electroencephalographic brain computer interfaces](https://figshare.com/collections/A_large_electroencephalographic_motor_imagery_dataset_for_electroencephalographic_brain_computer_interfaces/3917698)
- **Citation:** Kaya, M., Binli, M. K., Ozbay, E., Yanar, H., & Mishchenko, Y. (2018). *A large electroencephalographic motor imagery dataset for electroencephalographic brain computer interfaces.* Scientific Data, 5, 180211. https://doi.org/10.1038/sdata.2018.211

**Subset Used:**
- Binary **Left Hand (class 0)** vs. **Right Hand (class 1)** motor imagery trials (`CLA-*-3St-LRHand.mat` sessions, `200 Hz` sampling rate, 1-second cue-locked epochs).
- 16 standard 10-20 channels selected for compatibility with 16-channel OpenBCI/LSL setups:
  `Fp1, F7, F3, T3, C3, T5, P3, O1, Fp2, F4, F8, C4, T4, P4, T6, O2`.

> **Why are raw `.mat` files not committed to this repository?**  
> Raw EEG recordings exceed 300 MB and belong to an external public repository. Following ML engineering best practices, raw datasets are excluded via `.gitignore`. Place downloaded `.mat` files in `data/raw/` (see [`data/README.md`](data/README.md)), or run the **zero-dataset synthetic demo** below to test the full pipeline immediately.

---

## Validation Results

Evaluated on the binary Left vs. Right Hand Motor Imagery sessions (4,414 extracted epochs across 7 sessions; 80/20 stratified train/hold-out split + 5-Fold Stratified Cross-Validation on the training split):

### 5-Fold Stratified Cross-Validation

| Fold | Best Validation Accuracy |
| :--- | :---: |
| Fold 1 | **90.38%** *(saved checkpoint)* |
| Fold 2 | 88.39% |
| Fold 3 | 87.82% |
| Fold 4 | 89.24% |
| Fold 5 | 89.80% |
| **Mean ± SD** | **89.13% ± 0.92%** |

### Stratified Hold-Out Test Set (`n = 883` epochs)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Left Hand (0) | 0.9327 | 0.8539 | 0.8915 | 438 |
| Right Hand (1) | 0.8672 | 0.9393 | 0.9018 | 445 |
| **Overall / Macro Avg** | **0.8999** | **0.8966** | **0.8967** | **883** |

- **Hold-Out Test Accuracy:** **89.69%**
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[374, 64], [27, 418]]`
- **Pretrained Checkpoint:** [`models/Modelo_BCI_2Classes_Acc_90.38.h5`](models/Modelo_BCI_2Classes_Acc_90.38.h5) (2.6 MB)

---

## Quickstart

### 1. Install Dependencies

```bash
git clone https://github.com/fewtonn/Brain-Computer-Interface-with-virtual-reality-.git
cd Brain-Computer-Interface-with-virtual-reality-
pip install -r requirements.txt
```

### 2. Run the Zero-Dataset End-to-End Demo (No Download Required)

Generates synthetic 16-channel EEG (`200 Hz`), runs CAR + bandpass filtering + Euclidean Alignment + Z-score normalization, runs inference with the pretrained `.h5` model, and exports a verified EDF+ file:

```bash
python scripts/demo_synthetic.py
```

### 3. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

### 4. Evaluate on Kaya et al. (2018) `.mat` Data

After downloading the `.mat` files into `data/raw/`:

```bash
# 20% stratified hold-out evaluation
python scripts/evaluate_model.py --data-dir data/raw --save-cm docs/confusion_matrix.png

# Cross-subject evaluation with 20% fine-tuning calibration + Euclidean Alignment
python scripts/evaluate_model.py --subject-file data/raw/CLA-SubjectF-150917-3St-LRHand.mat --calibrate
```

### 5. Launch the Real-Time BCI-VR Control Center (PyQt5 GUI)

```bash
python main.py
```

---

## Repository Structure

```text
.
├── config.py                            # Centralized DSP, channel layout, ZMQ, and path config
├── main.py                              # Entry point for the real-time PyQt5 BCI-VR GUI
├── requirements.txt                     # Python dependencies
├── LICENSE                              # MIT License
├── src/
│   ├── preprocessing.py                 # A1/A2 re-ref, CAR, Butterworth SOS bandpass, Euclidean Alignment, epoching
│   ├── acquisition.py                   # Real-time LSL / UDP / TCP EEG acquisition & FIFO ring buffers
│   ├── inference_worker.py              # Thread-safe QThread real-time inference & online transfer learning
│   ├── unity_sender.py                  # ZeroMQ PUB bridge for Unity VR communication
│   ├── edf_export.py                    # Pure-NumPy EDF+C writer and marker sanitizer
│   └── gui/
│       ├── theme.py                     # Unified dark palette and Qt stylesheets
│       ├── widgets.py                   # Gauge, 1D cube neurofeedback, telemetry, and stimulus widgets
│       ├── paradigm.py                  # Motor imagery paradigm configuration & cue execution dialogs
│       ├── dialogs.py                   # Channel selection & scientific session export dialogs
│       └── main_window.py               # Main BCI Control Center window
├── scripts/
│   ├── demo_synthetic.py                # Zero-dataset end-to-end DSP + model + EDF+ smoke test
│   └── evaluate_model.py                # CLI evaluation (hold-out, zero-shot, 20% subject calibration, TTA)
├── notebooks/
│   └── train_motor_imagery_cnn.ipynb    # Reproducible KerasTuner + 5-Fold CV training notebook
├── models/
│   └── Modelo_BCI_2Classes_Acc_90.38.h5 # Pretrained binary Motor Imagery model
├── data/
│   ├── README.md                        # Dataset download & folder structure instructions
│   └── channel_maps/
│       └── channel_labels_64.txt        # 64-channel electrode montage reference
└── tests/
    └── test_pipeline.py                 # Automated tests for DSP, acquisition, EDF+ export, and model
```

---

## Author

**Fernando Batista Júnior**  
Physics Undergraduate & Computational Neuroscience Researcher — LABIOS (UFBA)  
GitHub: [@fewtonn](https://github.com/fewtonn)
