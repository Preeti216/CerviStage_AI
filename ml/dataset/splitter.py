"""
CerviStage AI - Dataset Splitter
Split dataset by image ID to prevent data leakage
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
from sklearn.model_selection import train_test_split
from ml.config import TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED


def split_by_image(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset by image ID to prevent data leakage.

    All cells from the same image will stay in the same split.
    This prevents information leakage between train/val/test sets.

    Args:
        df: DataFrame from load_apc_dataset()

    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    # Get unique image IDs (csv_file column identifies images)
    unique_images = df['csv_file'].unique()

    print(f"Splitting {len(unique_images)} images...")

    # First split: train vs (val + test)
    train_images, val_test_images = train_test_split(
        unique_images,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_SEED,
        stratify=_get_image_stratification(df, unique_images)
    )

    # Second split: val vs test
    val_images, test_images = train_test_split(
        val_test_images,
        test_size=(TEST_RATIO / (VAL_RATIO + TEST_RATIO)),
        random_state=RANDOM_SEED,
        stratify=_get_image_stratification(df, val_test_images)
    )

    # Create DataFrames
    train_df = df[df['csv_file'].isin(train_images)].copy()
    val_df = df[df['csv_file'].isin(val_images)].copy()
    test_df = df[df['csv_file'].isin(test_images)].copy()

    # Print split statistics
    print(f"\nDataset Split Statistics:")
    print(f"  Train: {len(train_images)} images, {len(train_df)} cells")
    print(f"  Val:   {len(val_images)} images, {len(val_df)} cells")
    print(f"  Test:  {len(test_images)} images, {len(test_df)} cells")

    # Print class distribution
    print(f"\nClass Distribution by Split:")
    for split_name, split_df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
        class_dist = split_df['bethesda_system'].value_counts()
        class_str = ', '.join([f"{cls}: {count}" for cls, count in class_dist.items()])
        print(f"  {split_name}: {class_str}")

    # Verify no leakage
    train_images_set = set(train_images)
    val_images_set = set(val_images)
    test_images_set = set(test_images)

    assert len(train_images_set & val_images_set) == 0, "Train/Val leakage detected!"
    assert len(train_images_set & test_images_set) == 0, "Train/Test leakage detected!"
    assert len(val_images_set & test_images_set) == 0, "Val/Test leakage detected!"

    print("\n✓ No data leakage detected between splits")

    return train_df, val_df, test_df


def _get_image_stratification(df: pd.DataFrame, image_list: np.ndarray) -> list:
    """
    Get dominant class for each image for stratified splitting.

    Args:
        df: Full DataFrame
        image_list: List of image IDs to stratify

    Returns:
        List of dominant class for each image
    """
    dominant_classes = []

    for image_id in image_list:
        # Get all cells for this image
        image_df = df[df['csv_file'] == image_id]

        # Get the most common class
        class_counts = image_df['bethesda_system'].value_counts()
        dominant_class = class_counts.idxmax()
        dominant_classes.append(dominant_class)

    return dominant_classes


def create_splits_with_validation(df: pd.DataFrame) -> dict:
    """
    Create and return split information for validation.

    Args:
        df: DataFrame from load_apc_dataset()

    Returns:
        Dictionary with split statistics
    """
    train_df, val_df, test_df = split_by_image(df)

    total_cells = len(df)

    split_info = {
        'train': {
            'images': len(train_df['csv_file'].unique()),
            'cells': len(train_df),
            'percentage': len(train_df) / total_cells * 100
        },
        'val': {
            'images': len(val_df['csv_file'].unique()),
            'cells': len(val_df),
            'percentage': len(val_df) / total_cells * 100
        },
        'test': {
            'images': len(test_df['csv_file'].unique()),
            'cells': len(test_df),
            'percentage': len(test_df) / total_cells * 100
        },
        'dataframes': {
            'train': train_df,
            'val': val_df,
            'test': test_df
        }
    }

    return split_info


if __name__ == '__main__':
    # Test the splitter
    from ml.dataset.loader import load_apc_dataset

    print("Testing dataset splitter...")
    try:
        df = load_apc_dataset()
        print(f"Loaded {len(df)} cells from {df['csv_file'].nunique()} images\n")

        train_df, val_df, test_df = split_by_image(df)

        print("\n✓ Split completed successfully")

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
