# Data Directory

This directory contains dataset metadata and local dataset backups for training and testing the RCRI hold-detection model.

## Files And Folders

| Path | Purpose |
| --- | --- |
| `data.yaml` | Roboflow-style dataset config with 5 hold classes |
| `README.dataset.txt` | Dataset notes |
| `README.roboflow.txt` | Roboflow export notes |
| `images_mixed_backup/` | Backup image split for mixed/unknown-class experiments |
| `labels_mixed_backup/` | Backup YOLO label split for mixed/unknown-class experiments |

## Expected Dataset Shape

The main YOLO dataset is expected to follow this structure:

```text
data/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

The current repository contains backup folders for mixed data, but the standard `images/` and `labels/` folders may be omitted, ignored, or stored externally depending on submission size.

## Recommended Cleanup

- Keep large raw datasets out of source control if the course submission allows external storage.
- If the dataset is external, document the download location in the root `README.md`.
- Keep only small sample images in the repository for quick demos.
- Avoid storing generated outputs inside `data/`; generated files belong in `outputs/`.
