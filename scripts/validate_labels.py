#!/usr/bin/env python3
"""
验证和清理标注文件
"""

from pathlib import Path
import sys

def validate_dataset():
    """验证数据集的所有标注文件"""

    data_dir = Path("/Users/jyj/Desktop/RCRI_PROJECT/data")

    print("="*70)
    print("验证数据集标注文件")
    print("="*70)

    bad_files = []
    bad_labels = []
    total_files = 0
    total_boxes = 0

    for split in ['train', 'val', 'test']:
        split_dir = data_dir / 'labels' / split
        if not split_dir.exists():
            continue

        print(f"\n检查 {split} 集...")

        for label_file in sorted(split_dir.glob("*.txt")):
            total_files += 1

            try:
                with open(label_file, 'r') as f:
                    lines = f.readlines()

                # 验证每一行
                for line_idx, line in enumerate(lines):
                    line = line.strip()
                    if not line:
                        continue

                    parts = line.split()
                    if len(parts) < 5:
                        bad_labels.append(f"{label_file.name} line {line_idx+1}: {len(parts)} 个值（需要5个）")
                        continue

                    try:
                        class_id = int(parts[0])
                        x, y, w, h = map(float, parts[1:5])

                        # 检查范围
                        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                            bad_labels.append(f"{label_file.name} line {line_idx+1}: 坐标超出[0,1]范围 ({x}, {y}, {w}, {h})")

                        if not (0 <= class_id <= 5):
                            bad_labels.append(f"{label_file.name} line {line_idx+1}: 无效类别ID {class_id}")

                        total_boxes += 1
                    except ValueError as e:
                        bad_labels.append(f"{label_file.name} line {line_idx+1}: 数值解析失败 - {e}")

            except Exception as e:
                bad_files.append(f"{label_file.name}: {e}")

    # 报告结果
    print(f"\n{'='*70}")
    print("验证结果")
    print(f"{'='*70}")
    print(f"✅ 总文件数: {total_files}")
    print(f"✅ 总box数: {total_boxes}")

    if bad_files:
        print(f"\n❌ 损坏的文件 ({len(bad_files)}):")
        for f in bad_files[:10]:
            print(f"  - {f}")
        if len(bad_files) > 10:
            print(f"  ... 以及 {len(bad_files)-10} 个其他文件")

    if bad_labels:
        print(f"\n⚠️  异常标注 ({len(bad_labels)}):")
        for l in bad_labels[:10]:
            print(f"  - {l}")
        if len(bad_labels) > 10:
            print(f"  ... 以及 {len(bad_labels)-10} 个其他异常")

    if not bad_files and not bad_labels:
        print("\n✅ 所有标注文件有效！")

    return len(bad_files) == 0 and len(bad_labels) == 0

if __name__ == "__main__":
    validate_dataset()
