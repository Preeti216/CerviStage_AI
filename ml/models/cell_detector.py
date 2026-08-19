"""
CerviStage AI - Cell Detection Model
YOLO-based cell detector for cervical cytology images
"""

import os
import shutil
from pathlib import Path
from typing import List, Dict, Tuple
import cv2
import numpy as np
import torch

# Try to import ultralytics YOLO
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("Warning: ultralytics not installed. Install with: pip install ultralytics")

from ml.config import (
    YOLO_IMAGES_DIR, YOLO_LABELS_DIR,
    CHECKPOINTS_DIR, ML_ROOT
)


class CellDetector:
    """
    YOLO-based cell detector for cervical cytology images.

    Detects individual cells in microscopy images for downstream classification.

    Args:
        model_path: Path to trained YOLO model weights
        device: Device to run inference on ('cuda', 'cpu', or 'auto')
        confidence_threshold: Minimum confidence for detections
    """

    def __init__(
        self,
        model_path: str = None,
        device: str = 'auto',
        confidence_threshold: float = 0.25
    ):
        if not YOLO_AVAILABLE:
            raise ImportError("ultralytics YOLO is not installed. Run: pip install ultralytics")

        self.device = device
        self.confidence_threshold = confidence_threshold

        # Default model path
        if model_path is None:
            model_path = CHECKPOINTS_DIR / 'cell_detector.pt'

        # Load model
        if os.path.exists(model_path):
            self.model = YOLO(str(model_path))
            print(f"✓ Cell detector loaded from {model_path}")
        else:
            print(f"Warning: Cell detector not found at {model_path}")
            print("Training a new model...")
            self.model = YOLO('yolov8n.pt')  # Load pretrained YOLOv8 nano
            print("✓ Loaded pretrained YOLOv8n (will need fine-tuning)")

    def detect(self, image_path: str) -> List[Dict]:
        """
        Detect cells in an image.

        Args:
            image_path: Path to input image

        Returns:
            List of detected cells with bounding boxes and confidence
        """
        # Run inference
        results = self.model(image_path, verbose=False, conf=self.confidence_threshold)

        cells = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get bounding box coordinates (xyxy format)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())

                    cells.append({
                        'bbox': (int(x1), int(y1), int(x2), int(y2)),
                        'center': (int((x1 + x2) / 2), int((y1 + y2) / 2)),
                        'confidence': confidence
                    })

        return cells

    def detect_with_overlay(self, image_path: str, output_path: str = None) -> np.ndarray:
        """
        Detect cells and return image with bounding boxes drawn.

        Args:
            image_path: Path to input image
            output_path: Optional path to save overlay image

        Returns:
            Image array with bounding boxes drawn
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        # Detect cells
        cells = self.detect(image_path)

        # Draw bounding boxes
        for i, cell in enumerate(cells):
            x1, y1, x2, y2 = cell['bbox']
            confidence = cell['confidence']

            # Draw box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label
            label = f"Cell {i+1}: {confidence:.2f}"
            cv2.putText(image, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Save if path provided
        if output_path:
            cv2.imwrite(output_path, image)

        return image


def prepare_yolo_dataset_single_class(
    output_dir: Path = None
) -> Path:
    """
    Prepare YOLO dataset with single class for cell detection.

    Converts the multi-class APC YOLO annotations to single-class
    (all cells become "cell" class regardless of Bethesda type).

    Args:
        output_dir: Directory to save prepared dataset

    Returns:
        Path to prepared dataset directory
    """
    if output_dir is None:
        output_dir = ML_ROOT / 'data' / 'cell_detection_yolo'

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create YOLO directory structure
    images_train = output_dir / 'images' / 'train'
    images_val = output_dir / 'images' / 'val'
    labels_train = output_dir / 'labels' / 'train'
    labels_val = output_dir / 'labels' / 'val'

    for dir_path in [images_train, images_val, labels_train, labels_val]:
        dir_path.mkdir(parents=True, exist_ok=True)

    # Create data.yaml
    data_yaml = f"""
path: {output_dir.absolute()}
train: images/train
val: images/val

nc: 1  # number of classes
names: ['cell']  # class names
"""

    (output_dir / 'data.yaml').write_text(data_yaml.strip())

    print(f"✓ Created YOLO dataset structure at {output_dir}")
    print(f"  Images train: {images_train}")
    print(f"  Images val: {images_val}")
    print(f"  Labels train: {labels_train}")
    print(f"  Labels val: {labels_val}")

    return output_dir


def convert_apc_to_single_class(
    output_dir: Path = None,
    train_ratio: float = 0.8
) -> Dict[str, int]:
    """
    Convert APC YOLO annotations to single-class format.

    Args:
        output_dir: Output directory from prepare_yolo_dataset_single_class()
        train_ratio: Ratio of training data

    Returns:
        Statistics about conversion
    """
    from ml.config import YOLO_IMAGES_DIR, YOLO_LABELS_DIR, POINTS_CSV_DIR
    import random

    if output_dir is None:
        output_dir = ML_ROOT / 'data' / 'cell_detection_yolo'

    output_dir = Path(output_dir)
    images_train = output_dir / 'images' / 'train'
    images_val = output_dir / 'images' / 'val'
    labels_train = output_dir / 'labels' / 'train'
    labels_val = output_dir / 'labels' / 'val'

    # Get all image files
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(list(Path(YOLO_IMAGES_DIR).glob(ext)))

    print(f"Found {len(image_files)} images in APC YOLO dataset")

    # Shuffle and split
    random.seed(42)
    random.shuffle(image_files)
    split_idx = int(len(image_files) * train_ratio)

    train_images = image_files[:split_idx]
    val_images = image_files[split_idx:]

    stats = {
        'train_images': len(train_images),
        'val_images': len(val_images),
        'train_labels': 0,
        'val_labels': 0
    }

    # Process training images
    print(f"Processing {len(train_images)} training images...")
    for image_path in train_images:
        # Copy image
        dest_image = images_train / image_path.name
        shutil.copy(image_path, dest_image)

        # Find and convert label
        base_name = image_path.stem
        label_files = list(Path(YOLO_LABELS_DIR).glob(f"{base_name}*.txt"))

        if label_files:
            label_file = label_files[0]
            dest_label = labels_train / (image_path.stem + '.txt')

            # Convert to single class
            with open(label_file, 'r') as f_in:
                lines = f_in.readlines()

            converted_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    # Change class_id to 0 (single class)
                    converted_lines.append(f"0 {' '.join(parts[1:])}\n")

            with open(dest_label, 'w') as f_out:
                f_out.writelines(converted_lines)

            stats['train_labels'] += len(converted_lines)

    # Process validation images
    print(f"Processing {len(val_images)} validation images...")
    for image_path in val_images:
        # Copy image
        dest_image = images_val / image_path.name
        shutil.copy(image_path, dest_image)

        # Find and convert label
        base_name = image_path.stem
        label_files = list(Path(YOLO_LABELS_DIR).glob(f"{base_name}*.txt"))

        if label_files:
            label_file = label_files[0]
            dest_label = labels_val / (image_path.stem + '.txt')

            # Convert to single class
            with open(label_file, 'r') as f_in:
                lines = f_in.readlines()

            converted_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    # Change class_id to 0 (single class)
                    converted_lines.append(f"0 {' '.join(parts[1:])}\n")

            with open(dest_label, 'w') as f_out:
                f_out.writelines(converted_lines)

            stats['val_labels'] += len(converted_lines)

    print(f"\n✓ Conversion complete:")
    print(f"  Train: {stats['train_images']} images, {stats['train_labels']} labels")
    print(f"  Val: {stats['val_images']} images, {stats['val_labels']} labels")

    return stats


def train_cell_detector(
    data_yaml: Path = None,
    epochs: int = 50,
    batch_size: int = 16,
    image_size: int = 640,
    device: str = 'auto'
) -> str:
    """
    Train YOLO cell detector on APC dataset.

    Args:
        data_yaml: Path to data.yaml file
        epochs: Number of training epochs
        batch_size: Batch size
        image_size: Training image size
        device: Device to train on (note: 'auto' will be resolved automatically)

    Returns:
        Path to trained model
    """
    if not YOLO_AVAILABLE:
        raise ImportError("ultralytics YOLO is not installed. Run: pip install ultralytics")

    # Resolve device automatically
    if device == 'auto':
        device = "0" if torch.cuda.is_available() else "cpu"

    # Print device status
    if device == "cpu":
        print(f"Device: CPU")
    else:
        print(f"Device: CUDA")

    # Prepare dataset if not provided
    if data_yaml is None:
        dataset_dir = prepare_yolo_dataset_single_class()
        convert_apc_to_single_class(dataset_dir)
        data_yaml = dataset_dir / 'data.yaml'

    # Load model
    model = YOLO('yolov8n.pt')  # YOLOv8 nano for speed

    # Train
    print(f"\n{'='*60}")
    print("TRAINING CELL DETECTOR")
    print(f"{'='*60}")
    print(f"Data config: {data_yaml}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {image_size}")
    print(f"{'='*60}\n")

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch_size,
        imgsz=image_size,
        device=device,
        project=str(CHECKPOINTS_DIR),
        name='cell_detector',
        exist_ok=True,
        patience=10,
        save_period=10,
        verbose=True
    )

    # Get best model path
    best_model_path = CHECKPOINTS_DIR / 'cell_detector' / 'weights' / 'best.pt'

    # Copy to main checkpoints directory
    dest_path = CHECKPOINTS_DIR / 'cell_detector.pt'
    if best_model_path.exists():
        shutil.copy(best_model_path, dest_path)
        print(f"\n✓ Best model saved to {dest_path}")
    else:
        print(f"\nWarning: Best model not found at {best_model_path}")

    return str(dest_path)


if __name__ == '__main__':
    print("Cell Detection Module")

    if not YOLO_AVAILABLE:
        print("\n✗ ultralytics not installed.")
        print("Install with: pip install ultralytics")
    else:
        print("\n✓ ultralytics YOLO is available")

        # Test detector creation
        try:
            detector = CellDetector()
            print("✓ Cell detector initialized")
        except Exception as e:
            print(f"✗ Error: {e}")

        print("\nTo train a new detector:")
        print("  from ml.models.cell_detector import train_cell_detector")
        print("  train_cell_detector()")
