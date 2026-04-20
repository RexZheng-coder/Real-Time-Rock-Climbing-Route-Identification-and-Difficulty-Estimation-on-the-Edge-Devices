# Utils Directory

This directory stores shared helper functions that are not tied to a single model or demo entry point.

## Files

| File | Purpose |
| --- | --- |
| `data_utils.py` | Dataset preparation, splitting, and validation helper functions |

## Recommended Use

- Put reusable helpers here only when they are used by multiple scripts.
- Keep model-specific inference logic in `scripts/`.
- Keep configuration in `config/`, not inside utility code.

## Recommended Cleanup

If the project grows, this directory can be expanded into:

```text
utils/
├── data_utils.py
├── path_utils.py
├── visualization_utils.py
└── metrics_utils.py
```
