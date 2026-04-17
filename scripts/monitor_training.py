#!/usr/bin/env python3
"""
Monitor YOLOv8n training progress on GCP VM
Tracks epoch progress, mAP improvements, and training metrics
"""

import os
import json
import time
from pathlib import Path
import argparse


def monitor_training(runs_dir="~/runs/detect", check_interval=300):
    """
    Monitor training progress by watching results.csv

    Args:
        runs_dir: Path to training runs directory
        check_interval: Seconds between checks (default: 5 min)
    """

    runs_path = Path(runs_dir).expanduser()
    if not runs_path.exists():
        print(f"⏳ Waiting for training directory: {runs_path}")
        return

    # Find the latest training directory (usually 'train' or 'train1', 'train2', etc.)
    train_dirs = sorted([d for d in runs_path.iterdir() if d.is_dir() and d.name.startswith('train')])
    if not train_dirs:
        print(f"⏳ Waiting for training to start in: {runs_path}")
        return

    latest_train = train_dirs[-1]
    results_csv = latest_train / 'results.csv'

    if not results_csv.exists():
        print(f"⏳ Waiting for results.csv in: {latest_train}")
        return

    # Read and display results
    with open(results_csv, 'r') as f:
        lines = f.readlines()

    if len(lines) <= 1:
        print(f"⏳ Training in progress, {len(lines)-1} epochs completed")
        return

    # Parse header
    header = [col.strip() for col in lines[0].split(',')]

    # Get last epoch
    last_epoch = lines[-1].split(',')

    # Print progress
    print("=" * 60)
    print("📊 Training Progress")
    print("=" * 60)
    print(f"Epochs completed: {len(lines) - 1}")

    # Try to find and display key metrics
    if 'metrics/mAP50(B)' in header:
        map_idx = header.index('metrics/mAP50(B)')
        print(f"Latest mAP50: {float(last_epoch[map_idx]):.4f}")

    if 'train/loss' in header:
        loss_idx = header.index('train/loss')
        print(f"Latest train/loss: {float(last_epoch[loss_idx]):.4f}")

    # Check if training has finished
    weights_dir = latest_train / 'weights'
    if (weights_dir / 'best.pt').exists():
        print("\n✅ Training COMPLETED!")
        print(f"Best weights: {weights_dir / 'best.pt'}")
    else:
        print(f"\n⏳ Training still in progress...")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Monitor YOLOv8n training')
    parser.add_argument(
        '--runs-dir',
        type=str,
        default='~/runs/detect',
        help='Training runs directory (default: ~/runs/detect)'
    )
    parser.add_argument(
        '--interval',
        type=int,
        default=300,
        help='Check interval in seconds (default: 300)'
    )

    args = parser.parse_args()

    try:
        while True:
            monitor_training(args.runs_dir, args.interval)
            print(f"\n⏳ Next check in {args.interval}s... (Ctrl+C to exit)")
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n\n🛑 Monitoring stopped")


if __name__ == '__main__':
    main()
