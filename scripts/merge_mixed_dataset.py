#!/usr/bin/env python3
"""
合并mixed数据集到主数据集，并将mixed中的所有holds标注为"Unknown"类别
"""

import os
import shutil
from pathlib import Path

def merge_datasets():
    """合并mixed数据集到主数据集"""

    # 路径定义
    main_img = Path("/Users/jyj/Desktop/RCRI_PROJECT/data/images")
    main_lbl = Path("/Users/jyj/Desktop/RCRI_PROJECT/data/labels")

    mixed_img = Path("/Users/jyj/Desktop/RCRI_PROJECT/data/images_mixed_backup")
    mixed_lbl = Path("/Users/jyj/Desktop/RCRI_PROJECT/data/labels_mixed_backup")

    # 确保目录存在
    main_img.mkdir(parents=True, exist_ok=True)
    main_lbl.mkdir(parents=True, exist_ok=True)

    # 用于追踪文件
    splits = ['train', 'val', 'test']

    print("="*70)
    print("合并 Mixed 数据集到主数据集")
    print("="*70)

    for split in splits:
        print(f"\n处理 {split} 集...")

        main_img_split = main_img / split
        main_lbl_split = main_lbl / split
        mixed_img_split = mixed_img / split
        mixed_lbl_split = mixed_lbl / split

        # 创建目录
        main_img_split.mkdir(parents=True, exist_ok=True)
        main_lbl_split.mkdir(parents=True, exist_ok=True)

        if not mixed_img_split.exists():
            print(f"  ⚠️  Mixed数据集中没有 {split} 目录，跳过")
            continue

        # 获取现有文件
        main_count = len(list(main_img_split.glob("*.jpg"))) + len(list(main_img_split.glob("*.png")))

        # 复制mixed数据中的图像和标注
        copy_count = 0
        for img_file in mixed_img_split.glob("*"):
            if img_file.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                continue

            # 检查对应的标注文件
            lbl_file = mixed_lbl_split / f"{img_file.stem}.txt"
            if not lbl_file.exists():
                print(f"  ⚠️  找不到标注: {lbl_file.name}")
                continue

            # 目标路径
            target_img = main_img_split / img_file.name
            target_lbl = main_lbl_split / lbl_file.name

            # 如果文件已存在则跳过（避免覆盖）
            if target_img.exists():
                print(f"  ℹ️  文件已存在，跳过: {img_file.name}")
                continue

            # 复制文件
            shutil.copy2(img_file, target_img)

            # 读取标注并重新标注为class 5 (Unknown)
            with open(lbl_file, 'r') as f:
                lines = f.readlines()

            # 重标注：改变类别为5（Unknown）
            new_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    # 保留bbox坐标，改变class_id为5
                    new_line = '5 ' + ' '.join(parts[1:]) + '\n'
                    new_lines.append(new_line)

            # 保存重标注后的标注
            with open(target_lbl, 'w') as f:
                f.writelines(new_lines)

            copy_count += 1

        new_count = len(list(main_img_split.glob("*.jpg"))) + len(list(main_img_split.glob("*.png")))
        print(f"  ✅ {split}: 原有{main_count}张 + 新增{copy_count}张 = 现有{new_count}张")

    print("\n" + "="*70)
    print("合并完成！")
    print("="*70)

    # 统计最终数据集
    print("\n最终数据集统计:")
    for split in splits:
        split_path = main_img / split
        if split_path.exists():
            img_count = len(list(split_path.glob("*.jpg"))) + len(list(split_path.glob("*.png")))
            lbl_count = len(list((main_lbl / split).glob("*.txt")))
            print(f"  {split}: {img_count} 张图像, {lbl_count} 个标注")

    print("\n💡 类别定义（YOLO class_id）:")
    print("  0: Crimp")
    print("  1: Jug")
    print("  2: Pinch")
    print("  3: Pocket")
    print("  4: Sloper")
    print("  5: Unknown (来自mixed数据集)")

if __name__ == "__main__":
    merge_datasets()
