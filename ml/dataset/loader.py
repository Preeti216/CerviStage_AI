"""
CerviStage AI - Dataset Loader
Loads and validates the APC cervical cytology dataset
"""

import os
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from ml.config import (
    POINTS_IMAGES_DIR, POINTS_CSV_DIR,
    YOLO_IMAGES_DIR, YOLO_LABELS_DIR,
    BETHESDA_CLASSES, NUM_CLASSES,
    CLASS_DISPLAY_NAMES,
    normalize_class_name
)


def load_apc_dataset(dataset_path: str = None) -> pd.DataFrame:
    """
    Load all CSV annotations and create a unified DataFrame with cell-level annotations.

    This function:
    1. Loads all CSV annotation files
    2. Matches each image with its YOLO label file
    3. Normalizes class names (Negative → NILM)
    4. Returns a unified DataFrame for training

    Args:
        dataset_path: Override path to dataset (uses config default if None)

    Returns:
        pd.DataFrame with columns:
        - image_id: int (original image ID)
        - image_filename: str (original filename from CSV)
        - cell_id: int (unique cell identifier)
        - bethesda_system: str (Bethesda classification, normalized)
        - nucleus_x: int (nucleus x coordinate)
        - nucleus_y: int (nucleus y coordinate)
        - points_image_path: str (path to microscopy image)
        - yolo_image_path: str (path to YOLO-processed image)
        - yolo_label_path: str (path to YOLO label file)
        - csv_file: str (source CSV filename)
    """
    csv_dir = POINTS_CSV_DIR
    points_images_dir = POINTS_IMAGES_DIR
    yolo_images_dir = YOLO_IMAGES_DIR
    yolo_labels_dir = YOLO_LABELS_DIR

    # Check if directories exist
    if not os.path.exists(csv_dir):
        raise FileNotFoundError(f"CSV directory not found: {csv_dir}")
    if not os.path.exists(points_images_dir):
        raise FileNotFoundError(f"Points images directory not found: {points_images_dir}")
    if not os.path.exists(yolo_images_dir):
        raise FileNotFoundError(f"YOLO images directory not found: {yolo_images_dir}")
    if not os.path.exists(yolo_labels_dir):
        raise FileNotFoundError(f"YOLO labels directory not found: {yolo_labels_dir}")

    # Get all CSV files
    csv_files = sorted([f for f in os.listdir(csv_dir) if f.endswith('.csv')])

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {csv_dir}")

    # Load all annotations
    all_annotations = []
    matched_count = 0
    unmatched_count = 0

    for csv_file in csv_files:
        csv_path = os.path.join(csv_dir, csv_file)

        try:
            # Read CSV
            df = pd.read_csv(csv_path)

            # Skip empty files
            if df.empty:
                continue

            # Get the base ID (e.g., "0001" from "0001.csv")
            base_id = csv_file.replace('.csv', '')

            # Find corresponding image files
            # Points format image (look for files starting with base_id)
            points_images = [f for f in os.listdir(points_images_dir)
                            if f.startswith(base_id) and f.lower().endswith(('.jpg', '.jpeg', '.png'))]

            # YOLO format image and label
            yolo_images = [f for f in os.listdir(yolo_images_dir)
                          if f.startswith(base_id) and f.lower().endswith(('.jpg', '.jpeg', '.png'))]

            yolo_labels = [f for f in os.listdir(yolo_labels_dir)
                          if f.startswith(base_id) and f.lower().endswith('.txt')]

            if not points_images:
                print(f"Warning: No points image found for {base_id}")
                unmatched_count += 1
                continue

            if not yolo_images:
                print(f"Warning: No YOLO image found for {base_id}")
                unmatched_count += 1
                continue

            if not yolo_labels:
                print(f"Warning: No YOLO label found for {base_id}")
                unmatched_count += 1
                continue

            # Use the first match (there should typically be one)
            points_image = points_images[0]
            yolo_image = yolo_images[0]
            yolo_label = yolo_labels[0]

            # Build full paths
            points_image_path = os.path.join(points_images_dir, points_image)
            yolo_image_path = os.path.join(yolo_images_dir, yolo_image)
            yolo_label_path = os.path.join(yolo_labels_dir, yolo_label)

            # Add file paths to each annotation
            df['points_image_path'] = points_image_path
            df['yolo_image_path'] = yolo_image_path
            df['yolo_label_path'] = yolo_label_path
            df['csv_file'] = csv_file

            all_annotations.append(df)
            matched_count += 1

        except Exception as e:
            print(f"Error loading {csv_file}: {e}")
            continue

    if not all_annotations:
        raise ValueError("No valid annotations found in dataset")

    # Combine all annotations
    combined_df = pd.concat(all_annotations, ignore_index=True)

    # Normalize Bethesda system names (e.g., Negative → NILM)
    combined_df['bethesda_system'] = combined_df['bethesda_system'].apply(normalize_class_name)

    # Validate Bethesda classes
    unknown_classes = set(combined_df['bethesda_system'].unique()) - set(BETHESDA_CLASSES)
    if unknown_classes:
        print(f"Warning: Found unknown Bethesda classes: {unknown_classes}")

    # Convert coordinates to numeric
    combined_df['nucleus_x'] = pd.to_numeric(combined_df['nucleus_x'], errors='coerce')
    combined_df['nucleus_y'] = pd.to_numeric(combined_df['nucleus_y'], errors='coerce')

    # Drop rows with missing coordinates
    combined_df = combined_df.dropna(subset=['nucleus_x', 'nucleus_y'])

    print(f"Loaded {matched_count} images successfully ({unmatched_count} unmatched)")

    return combined_df


def validate_dataset(df: pd.DataFrame) -> Dict[str, any]:
    """
    Validate the loaded dataset and return statistics.

    Args:
        df: DataFrame from load_apc_dataset()

    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'statistics': {}
    }

    # Check required columns
    required_columns = ['image_id', 'cell_id', 'bethesda_system', 'nucleus_x',
                       'nucleus_y', 'points_image_path', 'yolo_label_path']
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        validation_results['valid'] = False
        validation_results['errors'].append(f"Missing columns: {missing_columns}")

    # Check for missing values
    missing_values = df[required_columns].isnull().sum()
    if missing_values.any():
        for col, count in missing_values[missing_values > 0].items():
            validation_results['warnings'].append(f"Column {col} has {count} missing values")

    # Check if files exist
    non_existent_images = df[~df['points_image_path'].apply(os.path.exists)]
    if len(non_existent_images) > 0:
        validation_results['warnings'].append(
            f"{len(non_existent_images)} image files do not exist"
        )

    non_existent_labels = df[~df['yolo_label_path'].apply(os.path.exists)]
    if len(non_existent_labels) > 0:
        validation_results['warnings'].append(
            f"{len(non_existent_labels)} YOLO label files do not exist"
        )

    # Statistics
    validation_results['statistics'] = {
        'total_images': df['csv_file'].nunique(),
        'total_cells': len(df),
        'unique_cells': df['cell_id'].nunique(),
        'bethesda_distribution': df['bethesda_system'].value_counts().to_dict(),
        'images_with_multiple_classes': _count_mixed_class_images(df)
    }

    return validation_results


def _count_mixed_class_images(df: pd.DataFrame) -> int:
    """Count images that contain cells with different Bethesda classifications."""
    class_counts_per_image = df.groupby('csv_file')['bethesda_system'].nunique()
    return (class_counts_per_image > 1).sum()


def print_dataset_summary(df: pd.DataFrame):
    """
    Print a comprehensive summary of the dataset.

    Args:
        df: DataFrame from load_apc_dataset()
    """
    print("=" * 60)
    print("CERVISTAGE AI - DATASET SUMMARY")
    print("=" * 60)

    # Basic statistics
    print(f"\nTotal images: {df['csv_file'].nunique()}")
    print(f"Total cells: {len(df)}")
    print(f"Unique cells: {df['cell_id'].nunique()}")
    print(f"Average cells per image: {len(df) / df['csv_file'].nunique():.1f}")

    # Bethesda class distribution
    print("\n" + "-" * 60)
    print("BETHESDA CLASS DISTRIBUTION (Cell-Level)")
    print("-" * 60)

    class_distribution = df['bethesda_system'].value_counts()
    total_cells = len(df)

    for class_name in BETHESDA_CLASSES:
        if class_name in class_distribution.index:
            count = class_distribution[class_name]
            percentage = (count / total_cells) * 100
            display_name = CLASS_DISPLAY_NAMES.get(class_name, class_name)
            print(f"{display_name:<25} {count:>6} cells ({percentage:>5.1f}%)")

    # Mixed class images
    mixed_count = _count_mixed_class_images(df)
    print(f"\nImages with multiple cell types: {mixed_count}")

    # Sample of mixed images
    if mixed_count > 0:
        print("\nSample images with multiple Bethesda classes:")
        class_counts_per_image = df.groupby('csv_file')['bethesda_system'].apply(list)
        mixed_images = class_counts_per_image[class_counts_per_image.apply(
            lambda x: len(set(x)) > 1
        )].head(5)

        for csv_file, classes in mixed_images.items():
            unique_classes = list(set(classes))
            print(f"  {csv_file}: {', '.join(unique_classes)}")

    print("\n" + "=" * 60)


def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """
    Get image dimensions without loading the full image.

    Args:
        image_path: Path to image file

    Returns:
        Tuple of (width, height)
    """
    try:
        from PIL import Image
        with Image.open(image_path) as img:
            return img.size
    except Exception as e:
        print(f"Error reading {image_path}: {e}")
        return (0, 0)


def sample_dataset(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """
    Return a sample of n unique images from the dataset.

    Args:
        df: Full dataset DataFrame
        n: Number of unique images to sample

    Returns:
        Sampled DataFrame
    """
    unique_images = df['csv_file'].unique()
    sampled_images = pd.Series(unique_images).sample(n=min(n, len(unique_images)), random_state=42)
    return df[df['csv_file'].isin(sampled_images)]


if __name__ == '__main__':
    # Test the loader
    print("Loading APC Dataset...")
    try:
        df = load_apc_dataset()
        print(f"✓ Dataset loaded successfully")
        print(f"  Total cells: {len(df)}")
        print(f"  Total images: {df['csv_file'].nunique()}")

        # Validate
        validation = validate_dataset(df)
        if validation['valid']:
            print("✓ Dataset validation passed")
        else:
            print("✗ Dataset validation failed:")
            for error in validation['errors']:
                print(f"  - {error}")

        # Print summary
        print_dataset_summary(df)

    except Exception as e:
        print(f"✗ Error: {e}")
