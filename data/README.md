# Data Directory

Local Kaggle competition data lives under `data/raw/`.

Expected local layout:

```text
data/raw/
├─ train.csv
├─ train_labels.csv
├─ test.csv
├─ sample_submission.csv
├─ train_images/
└─ test_images/
```

These files are intentionally ignored by git because they are downloaded competition data. Keep only this README and `data/raw/.gitkeep` tracked.

Kaggle notebooks may still read data from Kaggle input paths directly. Local scripts and notebooks should prefer `data/raw/` first, then fall back to Kaggle paths.
