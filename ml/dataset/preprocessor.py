"""
CerviStage AI - Dataset Preprocessor
Extract cell crops from images using YOLO annotations
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image
import torch
from torchvision import transforms
from ml.config import (
    YOLO_LABELS_DIR, BETHESDA_CLASSES, CLASS_TO_ID,
    IMAGE_SIZE, MEAN, STD,
    CROP_SIZE, CELL_PADDING,
    TRAIN_ROTATION, TRAIN_HORIZONTAL_FLIP, TRAIN_VERTICAL_FLIP,
    TRAIN_BRIGHTNESS, TRAIN_CONTRAST, TRAIN_SATURATION
)


def load_yolo_bboxes(label_path: str) -> List[Tuple[float, float, float, float, int]]:
    """
    Load YOLO format bounding boxes from label file.

    YOLO format: class_id center_x center_y width height (all normalized 0-1)

    Args:
        label_path: Path to YOLO label file

    Returns:
        List of tuples (center_x, center_y, width, height, class_id)
    """
    bboxes = []

    if not os.path.exists(label_path):
        return bboxes

    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                center_x = float(parts[1])
                center_y = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                bboxes.append((center_x, center_y, width, height, class_id))

    return bboxes


def yolo_to_pixel_bbox(
    center_x: float, center_y: float,
    width: float, height: float,
    img_width: int, img_height: int
) -> Tuple[int, int, int, int]:
    """
    Convert YOLO normalized coordinates to pixel coordinates.

    Args:
        center_x, center_y: Normalized center coordinates (0-1)
        width, height: Normalized dimensions (0-1)
        img_width, img_height: Image dimensions in pixels

    Returns:
        Tuple of (x_min, y_min, x_max, y_max) in pixels
    """
    # Convert to absolute coordinates
    abs_center_x = center_x * img_width
    abs_center_y = center_y * img_height
    abs_width = width * img_width
    abs_height = height * img_height

    # Calculate bounding box corners
    x_min = int(abs_center_x - abs_width / 2)
    y_min = int(abs_center_y - abs_height / 2)
    x_max = int(abs_center_x + abs_width / 2)
    y_max = int(abs_center_y + abs_height / 2)

    return x_min, y_min, x_max, y_max


def extract_cell_crop(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    padding: int = CELL_PADDING,
    crop_size: int = CROP_SIZE
) -> Optional[Image.Image]:
    """
    Extract a cell crop from an image with padding.

    Args:
        image: OpenCV image array (BGR format)
        bbox: Bounding box (x_min, y_min, x_max, y_max)
        padding: Padding to add around the crop
        crop_size: Target size for resizing

    Returns:
        PIL Image of the cell crop, or None if extraction fails
    """
    x_min, y_min, x_max, y_max = bbox
    img_height, img_width = image.shape[:2]

    # Add padding
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(img_width, x_max + padding)
    y_max = min(img_height, y_max + padding)

    # Validate bbox
    if x_max <= x_min or y_max <= y_min:
        return None

    # Extract crop
    crop = image[y_min:y_max, x_min:x_max]

    if crop.size == 0:
        return None

    # Convert BGR to RGB
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    # Convert to PIL Image
    pil_image = Image.fromarray(crop_rgb)

    return pil_image


def get_training_augmentation():
    """
    Get training augmentation pipeline.

    Returns:
        torchvision.transforms.Compose
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(TRAIN_ROTATION),
        transforms.RandomHorizontalFlip(p=0.5 if TRAIN_HORIZONTAL_FLIP else 0.0),
        transforms.RandomVerticalFlip(p=0.5 if TRAIN_VERTICAL_FLIP else 0.0),
        transforms.ColorJitter(
            brightness=TRAIN_BRIGHTNESS,
            contrast=TRAIN_CONTRAST,
            saturation=TRAIN_SATURATION
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])


def get_validation_augmentation():
    """
    Get validation/test augmentation pipeline (no augmentation, just resize and normalize).

    Returns:
        torchvision.transforms.Compose
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])


def get_inference_transform():
    """
    Get inference transform (same as validation).

    Returns:
        torchvision.transforms.Compose
    """
    return get_validation_augmentation()


class CellCropsDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for cell crops extracted on-the-fly from whole images.

    This dataset extracts cell crops during training using YOLO annotations,
    which is more memory-efficient than pre-cropping all cells.
    """

    def __init__(
        self,
        df,
        transform=None,
        use_yolo_bboxes: bool = True
    ):
        """
        Initialize the dataset.

        Args:
            df: DataFrame from load_apc_dataset() with columns for image paths
            transform: torchvision transforms to apply
            use_yolo_bboxes: Whether to use YOLO bboxes or nucleus points
        """
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.use_yolo_bboxes = use_yolo_bboxes

        # Group cells by image for efficient loading
        self.image_groups = df.groupby('csv_file')

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        Get a single cell sample.

        Args:
            idx: Index in the dataset

        Returns:
            Tuple of (image_tensor, label)
        """
        row = self.df.iloc[idx]

        # Load the whole image
        image_path = row['points_image_path']
        image = cv2.imread(image_path)

        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        img_height, img_width = image.shape[:2]

        # Get bounding box
        if self.use_yolo_bboxes:
            # Use YOLO bounding boxes
            yolo_label_path = row['yolo_label_path']
            bboxes = load_yolo_bboxes(yolo_label_path)

            if not bboxes:
                # Fallback to nucleus-based crop
                x = int(row['nucleus_x'])
                y = int(row['nucleus_y'])
                # Create a small crop around nucleus
                crop_size = 100
                bbox = (x - crop_size, y - crop_size, x + crop_size, y + crop_size)
            else:
                # Match cell to its corresponding YOLO bbox by index within the image
                # Get all cells from the same image
                csv_file = row['csv_file']
                image_cells = self.image_groups.get_group(csv_file)
                # Find the position of this cell within the image (using position, not index)
                # Get the original dataframe index of this cell
                cell_original_idx = idx
                # Find its position within the image group
                cell_idx = None
                for pos, img_idx in enumerate(image_cells.index):
                    if img_idx == cell_original_idx:
                        cell_idx = pos
                        break

                if cell_idx is None:
                    # Should not happen, but fallback to nucleus
                    x = int(row['nucleus_x'])
                    y = int(row['nucleus_y'])
                    crop_size = 100
                    bbox = (x - crop_size, y - crop_size, x + crop_size, y + crop_size)
                elif cell_idx < len(bboxes):
                    # Use the corresponding bbox
                    center_x, center_y, width, height, _ = bboxes[cell_idx]
                    bbox = yolo_to_pixel_bbox(center_x, center_y, width, height, img_width, img_height)
                else:
                    # Fallback: use nucleus coordinates
                    x = int(row['nucleus_x'])
                    y = int(row['nucleus_y'])
                    crop_size = 100
                    bbox = (x - crop_size, y - crop_size, x + crop_size, y + crop_size)
        else:
            # Use nucleus coordinates
            x = int(row['nucleus_x'])
            y = int(row['nucleus_y'])
            crop_size = 100
            bbox = (x - crop_size, y - crop_size, x + crop_size, y + crop_size)

        # Extract cell crop
        cell_image = extract_cell_crop(image, bbox)

        if cell_image is None:
            # Create a blank image if extraction failed
            cell_image = Image.new('RGB', (CROP_SIZE, CROP_SIZE), color=(128, 128, 128))

        # Apply transforms
        if self.transform:
            cell_image = self.transform(cell_image)

        # Get label
        class_name = row['bethesda_system']
        label = CLASS_TO_ID.get(class_name, 0)

        return cell_image, label


def create_cell_dataset(
    df,
    output_dir: Path,
    augment: bool = False,
    save_crops: bool = False
) -> pd.DataFrame:
    """
    Create cell crops dataset from annotations.

    Args:
        df: DataFrame with annotations
        output_dir: Directory to save crops
        augment: Whether to apply augmentation
        save_crops: Whether to save crops to disk (for debugging)

    Returns:
        DataFrame with crop_path column added
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    crop_records = []

    # Group by image for efficiency
    grouped = df.groupby('csv_file')

    for image_id, image_df in grouped:
        print(f"Processing {image_id}...")

        # Load image once
        first_row = image_df.iloc[0]
        image_path = first_row['points_image_path']
        yolo_label_path = first_row['yolo_label_path']

        image = cv2.imread(image_path)
        if image is None:
            print(f"  Warning: Failed to load {image_path}")
            continue

        img_height, img_width = image.shape[:2]

        # Load YOLO bboxes
        bboxes = load_yolo_bboxes(yolo_label_path)

        # Process each cell
        for idx, row in image_df.iterrows():
            # Get bbox
            if bboxes:
                # Match YOLO bbox by index within the image
                bbox_idx = list(image_df.index).index(idx)
                if bbox_idx < len(bboxes):
                    center_x, center_y, width, height, _ = bboxes[bbox_idx]
                    bbox = yolo_to_pixel_bbox(center_x, center_y, width, height, img_width, img_height)
                else:
                    # Fallback to nucleus if index out of bounds
                    x = int(row['nucleus_x'])
                    y = int(row['nucleus_y'])
                    crop_size = 100
                    bbox = (x - crop_size, y - crop_size, x + crop_size, y + crop_size)
            else:
                # Fallback to nucleus
                x = int(row['nucleus_x'])
                y = int(row['nucleus_y'])
                crop_size = 100
                bbox = (x - crop_size, y - crop_size, x + crop_size, y + crop_size)

            # Extract crop
            cell_image = extract_cell_crop(image, bbox)

            if cell_image is None:
                continue

            # Save crop if requested
            if save_crops:
                class_dir = output_dir / row['bethesda_system']
                class_dir.mkdir(exist_ok=True)

                crop_filename = f"{image_id}_{idx}.png"
                crop_path = class_dir / crop_filename
                cell_image.save(crop_path)

                crop_records.append({
                    **row.to_dict(),
                    'crop_path': str(crop_path)
                })

    if save_crops:
        return pd.DataFrame(crop_records)
    else:
        return df


if __name__ == '__main__':
    # Test the preprocessor
    from ml.dataset.loader import load_apc_dataset

    print("Testing dataset preprocessor...")

    try:
        df = load_apc_dataset()
        print(f"Loaded dataset with {len(df)} cells")

        # Test YOLO bbox loading
        first_row = df.iloc[0]
        yolo_path = first_row['yolo_label_path']
        print(f"\nTesting YOLO label file: {yolo_path}")

        bboxes = load_yolo_bboxes(yolo_path)
        print(f"Loaded {len(bboxes)} bounding boxes")

        # Test transforms
        train_transform = get_training_augmentation()
        val_transform = get_validation_augmentation()
        print(f"\n✓ Transforms created successfully")

        # Test dataset
        dataset = CellCropsDataset(df.head(10), transform=val_transform)
        print(f"✓ Created dataset with {len(dataset)} samples")

        # Test loading a sample
        image, label = dataset[0]
        print(f"✓ Loaded sample: image shape={image.shape}, label={label}")

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
