# Outputs Directory

This directory stores generated artifacts from demos, inference runs, and experiments.

## Current Files

| File | Purpose |
| --- | --- |
| `demo_output.mp4` | Generated demo video output |
| `demo_output.mp4_results.json` | JSON results associated with the demo video |

## Recommended Output Layout

For repeatable experiments, prefer a timestamped structure:

```text
outputs/
├── 2026-04-20_1530_color_route_demo/
│   ├── input.jpg
│   ├── annotated.jpg
│   ├── routes.json
│   └── metrics.json
└── 2026-04-20_1605_video_demo/
    ├── annotated.mp4
    └── results.json
```

## Recommended Cleanup

- Do not store source images here; source/sample media should go under `assets/` or `myowntest/`.
- Generated files can be safely regenerated, so avoid committing large outputs unless they are needed for the final report.
- Use this directory for route visualizations from color recognition and path generation experiments.
