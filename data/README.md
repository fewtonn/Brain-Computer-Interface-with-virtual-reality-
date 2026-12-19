# Dataset Instructions

Raw EEG recordings are intentionally excluded from Git (`.gitignore`) due to their large file size (~300+ MB).

## Official Dataset Source

- **Dataset:** Kaya et al. (2018) — *A large electroencephalographic motor imagery dataset for electroencephalographic brain computer interfaces* (*Nature Scientific Data*, 5:180211)
- **Download Link (Figshare):** https://figshare.com/collections/A_large_electroencephalographic_motor_imagery_dataset_for_electroencephalographic_brain_computer_interfaces/3917698

## Expected Folder Layout

Download the **Left/Right Hand Motor Imagery** `.mat` sessions (e.g. `CLA-Subject*-3St-LRHand.mat`) and place them in:

```text
data/
└── raw/
    ├── CLA-SubjectA-160108-3St-LRHand.mat
    ├── CLA-SubjectB-151019-3St-LRHand.mat
    └── ...
```

Then run evaluation or training:

```bash
python scripts/evaluate_model.py --data-dir data/raw
```

Or point the training notebook (`notebooks/train_motor_imagery_cnn.ipynb`) to a custom location using the `BCI_DATASET_DIR` environment variable.
