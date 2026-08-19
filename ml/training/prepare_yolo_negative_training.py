"""
YOLO Dataset Preparation with Negative Samples (Fixed Paths)

This script prepares the YOLO training dataset with:
- Positive examples: Cervical/Pap-smear cells (with annotations)
- Negative examples: Blood cells, other microscopy (no annotations)

Fixed to use correct paths:
- Positive: ml/data/cell_detection_yolo (existing YOLO dataset)
- Negative: Datasets/invalid (already split into train/val/test)
"""

import os
import shutil
import random
from pathlib import Path
from typing import Dict, List, Tuple
import hashlib
from collections import defaultdict

# Configuration - FIXED PATHS
BASE_DIR = Path("c:/Users/Preeti/CerviStage_AI")
DATA_DIR = BASE_DIR / "ml" / "data"
DATASETS_DIR = BASE_DIR / "Datasets"

# Dataset paths - FIXED
# POSITIVE: Existing YOLO dataset (cervical/Pap-smear cells)
POSITIVE_SOURCE = DATA_DIR / "cell_detection_yolo"

# NEGATIVE: Pre-split invalid/non-cervical dataset (BCCD-derived)
NEGATIVE_SOURCE = DATASETS_DIR / "invalid"

# Output structure
OUTPUT_DIR = DATA_DIR / "cell_detection_yolo_negative"

# Seed for reproducibility
RANDOM_SEED = 42


def calculate_file_hash(filepath: Path) -> str:
    """Calculate MD5 hash of a file for duplicate detection."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def check_image_valid(filepath: Path) -> bool:
    """Check if image file is valid and not corrupted."""
    try:
        with open(filepath, "rb") as f:
            header = f.read(8)
            if header.startswith(b'\x89PNG\r\n\x1a\n'):  # PNG
                return True
            elif header.startswith(b'\xff\xd8\xff'):  # JPEG
                return True
            elif header.startswith(b'GIF87a') or header.startswith(b'GIF89a'):  # GIF
                return True
            elif header.startswith(b'BM'):  # BMP
                return True
            return False
    except:
        return False


def scan_positive_dataset(source_dir: Path) -> Tuple[Dict[str, List[Path]], Dict[Path, Path]]:
    """
    Scan positive dataset (cervical cells) that is already split into train/val.

    Returns:
        (Dict with 'train' and 'val' keys, label_mapping)
    """
    print(f"\n{'='*60}")
    print("Scanning POSITIVE dataset (Cervical/Pap-smear cells)")
    print(f"Source: {source_dir}")
    print(f"{'='*60}")

    positive_splits = {'train': [], 'val': []}
    label_mapping = {}

    for split_name in ['train', 'val']:
        images_dir = source_dir / "images" / split_name
        labels_dir = source_dir / "labels" / split_name

        if not images_dir.exists():
            print(f"✗ Images directory not found: {images_dir}")
            continue

        split_images = []

        # Scan all image files in this split
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            for img_path in images_dir.glob(ext):
                if check_image_valid(img_path):
                    split_images.append(img_path)

                    # Find corresponding label
                    label_name = img_path.stem + '.txt'
                    label_path = labels_dir / label_name

                    if label_path.exists():
                        label_mapping[img_path] = label_path

        positive_splits[split_name] = split_images
        print(f"  ✓ Found {len(split_images)} images in {split_name}/")

    total_positives = sum(len(imgs) for imgs in positive_splits.values())
    print(f"\n{'='*60}")
    print(f"✓ Total positive images: {total_positives}")
    print(f"  - train: {len(positive_splits['train'])}")
    print(f"  - val: {len(positive_splits['val'])}")
    print(f"✓ Labels found: {len(label_mapping)}")
    print(f"{'='*60}")

    return positive_splits, label_mapping


def scan_negative_datasets(negative_source: Path) -> Dict[str, List[Path]]:
    """
    Scan negative datasets that are already split into train/val/test.

    Returns:
        Dict with 'train', 'val', 'test' keys containing lists of image paths
    """
    print(f"\n{'='*60}")
    print("Scanning NEGATIVE datasets (already split)")
    print(f"Source: {negative_source}")
    print(f"{'='*60}")

    if not negative_source.exists():
        print(f"✗ Negative dataset directory not found: {negative_source}")
        return {'train': [], 'val': [], 'test': []}

    negative_splits = {'train': [], 'val': [], 'test': []}

    # Scan each split directory
    for split_name in ['train', 'val', 'test']:
        split_dir = negative_source / split_name

        if not split_dir.exists():
            print(f"  ✗ {split_name}/ directory not found: {split_dir}")
            continue

        # Scan for image files
        split_images = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            for img_path in split_dir.glob(ext):
                if check_image_valid(img_path):
                    split_images.append(img_path)

        negative_splits[split_name] = split_images
        print(f"  ✓ Found {len(split_images)} images in {split_name}/")

    total_negatives = sum(len(imgs) for imgs in negative_splits.values())
    print(f"\n{'='*60}")
    print(f"✓ Total negative images: {total_negatives}")
    print(f"  - train: {len(negative_splits['train'])}")
    print(f"  - val: {len(negative_splits['val'])}")
    print(f"  - test: {len(negative_splits['test'])}")
    print(f"{'='*60}")

    # Verify expected counts
    expected = {'train': 143, 'val': 31, 'test': 31}
    all_match = True
    for split, expected_count in expected.items():
        actual = len(negative_splits[split])
        if actual == expected_count:
            print(f"  ✓ {split}: {actual} images (expected: {expected_count})")
        else:
            print(f"  ⚠ {split}: {actual} images (expected: {expected_count})")
            all_match = False

    if all_match:
        print(f"\n✓ All negative split counts match expected values!")

    return negative_splits


def detect_duplicates(positive_splits: Dict, negative_splits: Dict) -> Dict[str, List[Path]]:
    """Detect duplicate images by hash across all datasets."""
    print(f"\n{'='*60}")
    print("Detecting duplicate images...")
    print(f"{'='*60}")

    all_images = []
    for split_imgs in positive_splits.values():
        all_images.extend(split_imgs)
    for split_imgs in negative_splits.values():
        all_images.extend(split_imgs)

    hash_map = defaultdict(list)

    for img_path in all_images:
        try:
            file_hash = calculate_file_hash(img_path)
            hash_map[file_hash].append(img_path)
        except Exception as e:
            print(f"  Warning: Could not hash {img_path.name}: {e}")

    # Find duplicates
    duplicates = {h: paths for h, paths in hash_map.items() if len(paths) > 1}

    if duplicates:
        print(f"✗ Found {len(duplicates)} sets of duplicates:")
        for h, paths in list(duplicates.items())[:5]:
            print(f"  Hash {h[:8]}...: {len(paths)} copies")
        if len(duplicates) > 5:
            print(f"  ... and {len(duplicates) - 5} more")
    else:
        print(f"✓ No duplicates found")

    return duplicates


def create_splits(positive_train_images: List[Path],
                  positive_val_images: List[Path],
                  positive_labels: Dict[Path, Path],
                  negative_splits: Dict[str, List[Path]]) -> Tuple[Dict, Dict]:
    """
    Create combined train/val/test splits from already-split datasets.

    Args:
        positive_train_images: List of positive training images
        positive_val_images: List of positive validation images
        positive_labels: Mapping from positive images to their labels
        negative_splits: Dict with 'train', 'val', 'test' keys for negative images

    Returns:
        (splits_dict, label_mapping)
    """

    print(f"\n{'='*60}")
    print("Creating combined train/val/test splits")
    print(f"{'='*60}")

    # For positive test set, use a portion of val since we don't have a separate test set
    # Use 50% of val for test, 50% stays in val
    random.seed(RANDOM_SEED)
    random.shuffle(positive_val_images)

    split_idx = len(positive_val_images) // 2
    pos_val_final = positive_val_images[:split_idx]
    pos_test = positive_val_images[split_idx:]

    print(f"\nPositive dataset:")
    print(f"  Train: {len(positive_train_images)} images")
    print(f"  Val: {len(pos_val_final)} images")
    print(f"  Test: {len(pos_test)} images")

    print(f"\nNegative dataset:")
    print(f"  Train: {len(negative_splits['train'])} images")
    print(f"  Val: {len(negative_splits['val'])} images")
    print(f"  Test: {len(negative_splits['test'])} images")

    # Combine positive and negative for each split
    splits = {
        'train': {
            'positive_images': positive_train_images,
            'negative_images': negative_splits['train'],
        },
        'val': {
            'positive_images': pos_val_final,
            'negative_images': negative_splits['val'],
        },
        'test': {
            'positive_images': pos_test,
            'negative_images': negative_splits['test'],
        }
    }

    print(f"\n{'='*60}")
    print("Final Split Summary:")
    print(f"{'='*60}")
    print(f"{'Split':<10} {'Total':<10} {'Positive':<12} {'Negative':<12}")
    print(f"{'-'*50}")

    for split_name, split_data in splits.items():
        total = len(split_data['positive_images']) + len(split_data['negative_images'])
        pos = len(split_data['positive_images'])
        neg = len(split_data['negative_images'])
        print(f"{split_name:<10} {total:<10} {pos:<12} {neg:<12}")

    return splits, positive_labels


def copy_images_and_labels(splits: Dict, label_mapping: Dict[Path, Path],
                           output_dir: Path) -> None:
    """Copy images and labels to output directory with proper structure."""

    print(f"\n{'='*60}")
    print("Copying images and labels to output directory")
    print(f"Output: {output_dir}")
    print(f"{'='*60}")

    # Create directories
    for split in ['train', 'val', 'test']:
        (output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

    # Process each split
    for split_name, split_data in splits.items():
        print(f"\nProcessing {split_name}...")

        pos_count = 0
        neg_count = 0

        # Process positive images (with labels)
        for img_path in split_data['positive_images']:
            prefix = "pos"
            new_name = f"{prefix}_{pos_count:05d}_{img_path.stem}{img_path.suffix}"
            dest_img = output_dir / 'images' / split_name / new_name

            # Copy image
            shutil.copy2(img_path, dest_img)

            # Copy label
            if img_path in label_mapping:
                label_path = label_mapping[img_path]
                label_name = new_name.replace(img_path.suffix, '.txt')
                dest_label = output_dir / 'labels' / split_name / label_name
                shutil.copy2(label_path, dest_label)

            pos_count += 1

        # Process negative images (NO labels)
        for img_path in split_data['negative_images']:
            prefix = "neg"
            new_name = f"{prefix}_{neg_count:05d}_{img_path.stem}{img_path.suffix}"
            dest_img = output_dir / 'images' / split_name / new_name

            # Copy image only - NO LABEL FILE
            shutil.copy2(img_path, dest_img)

            neg_count += 1

        total = pos_count + neg_count
        print(f"  ✓ Copied {total} images ({pos_count} positive, {neg_count} negative) to {split_name}/")

    print(f"\n✓ Dataset preparation complete!")


def create_data_yaml(output_dir: Path, splits: Dict) -> Path:
    """Create YOLO data.yaml configuration file."""

    print(f"\n{'='*60}")
    print("Creating data.yaml configuration")
    print(f"{'='*60}")

    # Calculate statistics
    total_pos = sum(len(s['positive_images']) for s in splits.values())
    total_neg = sum(len(s['negative_images']) for s in splits.values())
    total = total_pos + total_neg

    yaml_content = f"""# YOLO Dataset Configuration with Negative Samples
# Cervical Cell Detection - Extended with blood cell/microscopy negatives

path: {output_dir.as_posix()}
train: images/train
val: images/val
test: images/test

# Number of classes
nc: 1

# Class names (cervical cells only - negatives have no labels)
names: ['cervical_cell']

# Dataset Statistics
# Total images: {total}
# Positive (cervical): {total_pos}
# Negative (blood/other): {total_neg}

# Important: Negative images have NO label files
# This teaches YOLO to NOT detect objects in those images
"""

    yaml_path = output_dir / 'data.yaml'
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"✓ Created: {yaml_path}")
    print(f"\nDataset statistics:")
    print(f"  Total images: {total}")
    print(f"  Positive (cervical): {total_pos}")
    print(f"  Negative (blood/other): {total_neg}")
    print(f"  Pos/Neg ratio: {total_pos/total_neg:.2f}")

    return yaml_path


def main():
    """Main execution."""
    print("="*60)
    print("YOLO Dataset Preparation with Negative Samples")
    print("="*60)
    print()
    print("This script will:")
    print("1. Scan existing cervical cell dataset (positive examples)")
    print("2. Scan blood cell/microscopy datasets (negative examples)")
    print("3. Detect and remove duplicates")
    print("4. Create train/val/test splits")
    print("5. Copy to output directory with proper structure")
    print("6. Generate data.yaml for YOLO training")
    print()

    print(f"Using paths:")
    print(f"  Positive source: {POSITIVE_SOURCE}")
    print(f"  Negative source: {NEGATIVE_SOURCE}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print()

    # Check if output exists
    if OUTPUT_DIR.exists():
        print(f"⚠ Output directory already exists: {OUTPUT_DIR}")
        response = input("Delete and recreate? (y/N): ")
        if response.lower() == 'y':
            shutil.rmtree(OUTPUT_DIR)
            print("✓ Deleted existing output directory")
        else:
            print("Exiting to preserve existing data")
            return None

    # Step 1: Scan positive dataset
    print("\n" + "="*60)
    print("STEP 1: Scanning POSITIVE dataset")
    print("="*60)

    positive_splits, positive_labels = scan_positive_dataset(POSITIVE_SOURCE)

    total_positive = sum(len(imgs) for imgs in positive_splits.values())
    if total_positive == 0:
        print("✗ No positive images found! Cannot proceed.")
        return None

    # Step 2: Scan negative datasets
    print("\n" + "="*60)
    print("STEP 2: Scanning NEGATIVE dataset")
    print("="*60)

    negative_splits = scan_negative_datasets(NEGATIVE_SOURCE)

    total_negative = sum(len(imgs) for imgs in negative_splits.values())
    if total_negative == 0:
        print("\n⚠ WARNING: No negative images found!")
        print("The model will only train on cervical cell images.")
        response = input("Continue anyway? (y/N): ")
        if response.lower() != 'y':
            return None

    # Step 3: Detect duplicates
    print("\n" + "="*60)
    print("STEP 3: Detecting duplicates")
    print("="*60)

    duplicates = detect_duplicates(positive_splits, negative_splits)

    if duplicates:
        print(f"\n⚠ Found {len(duplicates)} duplicate sets")
        response = input("Continue with duplicates? (y/N): ")
        if response.lower() != 'y':
            print("Exiting to clean duplicates first")
            return None

    # Step 4: Create splits
    print("\n" + "="*60)
    print("STEP 4: Creating combined splits")
    print("="*60)

    splits, label_mapping = create_splits(
        positive_splits['train'],
        positive_splits['val'],
        positive_labels,
        negative_splits
    )

    # Step 5: Copy files
    print("\n" + "="*60)
    print("STEP 5: Copying files to output directory")
    print("="*60)

    copy_images_and_labels(splits, label_mapping, OUTPUT_DIR)

    # Step 6: Create data.yaml
    print("\n" + "="*60)
    print("STEP 6: Creating data.yaml")
    print("="*60)

    yaml_path = create_data_yaml(OUTPUT_DIR, splits)

    # Summary
    print(f"\n{'='*60}")
    print("DATASET PREPARATION COMPLETE")
    print(f"{'='*60}")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Configuration file: {yaml_path}")
    print(f"\nNext steps:")
    print(f"1. Review the dataset structure")
    print(f"2. Check {yaml_path}")
    print(f"3. Run training with:")
    print(f"   python ml/training/train_yolo_with_negatives.py --quick_test")
    print()

    return OUTPUT_DIR, yaml_path, splits


if __name__ == "__main__":
    main()
