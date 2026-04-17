"""
RCRI 项目 - 数据处理工具
================================================
功能: 数据集准备、分割、验证等工具函数
"""

from pathlib import Path
import random
import shutil
from typing import Tuple, List
import logging

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def split_dataset(
    images_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42
) -> Tuple[int, int, int]:
    """
    将数据集分割为 train/val/test 三个子集

    参数:
    - images_dir: 原始图片目录
    - output_dir: 输出目录（会创建 images/train, images/val, images/test）
    - train_ratio: 训练集比例 (默认 80%)
    - val_ratio: 验证集比例 (默认 10%)
    - test_ratio: 测试集比例 (默认 10%)
    - random_seed: 随机种子（保证可重复）

    返回:
    - (train_count, val_count, test_count): 各集合的图片数量

    验证:
    - train_ratio + val_ratio + test_ratio 必须等于 1.0
    """

    # 参数验证
    if not (abs((train_ratio + val_ratio + test_ratio) - 1.0) < 0.001):
        raise ValueError(
            f"比例和必须为 1.0，当前: {train_ratio + val_ratio + test_ratio}"
        )

    images_dir = Path(images_dir)
    output_dir = Path(output_dir)

    if not images_dir.exists():
        raise FileNotFoundError(f" 图片目录不存在: {images_dir}")

    # 创建输出目录
    train_dir = output_dir / 'images' / 'train'
    val_dir = output_dir / 'images' / 'val'
    test_dir = output_dir / 'images' / 'test'

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # 获取所有图片
    image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
    if not image_files:
        raise FileNotFoundError(f" 未找到任何图片: {images_dir}")

    # 随机分割
    random.seed(random_seed)
    random.shuffle(image_files)

    total = len(image_files)
    train_count = int(total * train_ratio)
    val_count = int(total * val_ratio)

    train_files = image_files[:train_count]
    val_files = image_files[train_count:train_count + val_count]
    test_files = image_files[train_count + val_count:]

    # 复制文件
    logger.info(f" 数据集分割:")
    logger.info(f"   - 训练集: {len(train_files)} 张 ({train_ratio*100:.0f}%)")
    logger.info(f"   - 验证集: {len(val_files)} 张 ({val_ratio*100:.0f}%)")
    logger.info(f"   - 测试集: {len(test_files)} 张 ({test_ratio*100:.0f}%)")

    logger.info(" 复制文件中...")

    for f in train_files:
        shutil.copy2(f, train_dir / f.name)

    for f in val_files:
        shutil.copy2(f, val_dir / f.name)

    for f in test_files:
        shutil.copy2(f, test_dir / f.name)

    logger.info(" 数据集分割完成！")

    return len(train_files), len(val_files), len(test_files)


def validate_dataset(root_dir: str, expected_classes: int = 1) -> bool:
    """
    验证数据集的完整性

    检查:
    - train/val/test 目录都存在
    - 每个目录都有图片
    - 有相应的标签文件（可选）

    Args:
        root_dir: 数据集根目录
        expected_classes: 期望的类别数

    Returns:
        bool: 数据集是否有效
    """

    root = Path(root_dir)
    if not root.exists():
        logger.error(f" 目录不存在: {root_dir}")
        return False

    # 检查必要的子目录
    required_dirs = [
        'images/train',
        'images/val',
        'images/test',
    ]

    for dir_path in required_dirs:
        full_path = root / dir_path
        if not full_path.exists():
            logger.error(f" 缺少目录: {dir_path}")
            return False

        # 检查是否有图片
        images = list(full_path.glob('*.jpg')) + list(full_path.glob('*.png'))
        if not images:
            logger.error(f" 目录 {dir_path} 中没有图片")
            return False

        logger.info(f" {dir_path}: {len(images)} 张图片")

    logger.info(" 数据集验证通过！")
    return True


def get_dataset_stats(root_dir: str) -> dict:
    """
    获取数据集统计信息

    返回:
    - dict: 包含 train/val/test 数量的字典
    """

    root = Path(root_dir)
    stats = {
        'train': len(list((root / 'images' / 'train').glob('*.jpg'))) +
                 len(list((root / 'images' / 'train').glob('*.png'))),
        'val': len(list((root / 'images' / 'val').glob('*.jpg'))) +
               len(list((root / 'images' / 'val').glob('*.png'))),
        'test': len(list((root / 'images' / 'test').glob('*.jpg'))) +
                len(list((root / 'images' / 'test').glob('*.png'))),
    }

    stats['total'] = stats['train'] + stats['val'] + stats['test']

    return stats
