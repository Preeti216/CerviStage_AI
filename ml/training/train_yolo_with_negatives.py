"""
YOLO Training with Negative Samples

This script trains YOLOv8 to detect ONLY cervical cells,
using blood cell and other microscopy images as negative examples.

Key concept: Negative images have NO annotations, teaching YOLO
to NOT detect anything in blood smears and other non-cervical samples.

Usage:
    python ml/training/train_yolo_with_negatives.py --quick_test
    python ml/training/train_yolo_with_negatives.py --full_train
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
from datetime import datetime
import json

# Add project root to path
PROJECT_ROOT = Path("c:/Users/Preeti/CerviStage_AI")
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("✗ ultralytics YOLO not installed. Install with: pip install ultralytics")


# Configuration
ML_ROOT = PROJECT_ROOT / "ml"
DATA_DIR = ML_ROOT / "data"
CHECKPOINTS_DIR = ML_ROOT / "models" / "checkpoints"

# Dataset paths
ORIGINAL_DATASET = DATA_DIR / "cell_detection_yolo"
NEGATIVE_DATASET = DATA_DIR / "cell_detection_yolo_negative"

# Model paths
ORIGINAL_MODEL = CHECKPOINTS_DIR / "cell_detector.pt"
BACKUP_MODEL = ML_ROOT / "models" / "yolo_cervical_cells_before_negative_training.pt"
NEW_MODEL_BASE = "yolo_cervical_cells_v2"


def check_prerequisites() -> dict:
    """Check if all prerequisites are met."""
    print(f"\n{'='*60}")
    print("CHECKING PREREQUISITES")
    print(f"{'='*60}")

    status = {
        'yolo_available': YOLO_AVAILABLE,
        'backup_exists': BACKUP_MODEL.exists(),
        'original_dataset_exists': ORIGINAL_DATASET.exists(),
        'negative_dataset_exists': NEGATIVE_DATASET.exists(),
        'original_model_exists': ORIGINAL_MODEL.exists(),
    }

    for key, value in status.items():
        symbol = "✓" if value else "✗"
        print(f"{symbol} {key}: {value}")

    return status


def backup_existing_model():
    """Backup the existing working model if not already backed up."""
    if ORIGINAL_MODEL.exists() and not BACKUP_MODEL.exists():
        print(f"\n{'='*60}")
        print("Backing up existing model")
        print(f"{'='*60}")

        shutil.copy(ORIGINAL_MODEL, BACKUP_MODEL)
        print(f"✓ Backed up to: {BACKUP_MODEL}")
    elif BACKUP_MODEL.exists():
        print(f"✓ Backup already exists: {BACKUP_MODEL}")


def prepare_negative_dataset(args) -> Path:
    """Prepare or verify the negative dataset."""
    print(f"\n{'='*60}")
    print("PREPARING NEGATIVE DATASET")
    print(f"{'='*60}")

    if NEGATIVE_DATASET.exists() and not args.force_reprepare:
        print(f"✓ Negative dataset already exists: {NEGATIVE_DATASET}")
        return NEGATIVE_DATASET

    # Import the preparation script
    try:
        from ml.training.prepare_yolo_negative_training import main as prepare_main
        print("Running dataset preparation...")

        # Run the preparation
        result = prepare_main()
        if result:
            output_dir, yaml_path, splits = result
            print(f"✓ Dataset prepared: {output_dir}")
            return output_dir
        else:
            print("✗ Dataset preparation failed or cancelled")
            return None

    except ImportError as e:
        print(f"✗ Could not import preparation script: {e}")
        print("\nPlease manually prepare the dataset:")
        print("1. Download datasets as per DATASET_REQUIREMENTS.md")
        print("2. Run: python ml/training/prepare_yolo_negative_training.py")
        return None


def train_with_negatives(args, data_yaml: Path) -> str:
    """Train YOLO with negative samples using transfer learning."""

    if not YOLO_AVAILABLE:
        raise ImportError("ultralytics YOLO is not installed")

    print(f"\n{'='*60}")
    print("TRAINING YOLO WITH NEGATIVE SAMPLES")
    print(f"{'='*60}")
    print(f"Dataset: {data_yaml}")
    print(f"Transfer learning from: {ORIGINAL_MODEL}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Image size: {args.img_size}")
    print(f"Device: {args.device}")
    print(f"{'='*60}\n")

    # Determine device
    device = args.device
    if device == 'auto':
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"

    # Load pretrained model (transfer learning)
    if ORIGINAL_MODEL.exists():
        print(f"✓ Loading existing model for transfer learning: {ORIGINAL_MODEL}")
        model = YOLO(str(ORIGINAL_MODEL))
    else:
        print(f"✗ Existing model not found, starting from pretrained YOLOv8n")
        model = YOLO('yolov8n.pt')

    # Create versioned output name
    version_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"cell_detector_v2_{version_suffix}"

    # Training configuration optimized for negative training
    # Higher confidence threshold to reduce false positives
    training_args = {
        'data': str(data_yaml),
        'epochs': args.epochs,
        'batch': args.batch_size,
        'imgsz': args.img_size,
        'device': device,
        'project': str(CHECKPOINTS_DIR),
        'name': run_name,
        'exist_ok': True,
        'patience': 15,  # More patience for convergence
        'save_period': 10,
        'verbose': True,
        'plots': True,
        'val': True,

        # Augmentation settings
        'hsv_h': 0.015,  # HSV hue augmentation
        'hsv_s': 0.7,    # HSV saturation
        'hsv_v': 0.4,    # HSV value
        'degrees': 0.5,  # Rotation
        'translate': 0.1,  # Translation
        'scale': 0.5,    # Scale
        'shear': 0.0,    # Shear
        'perspective': 0.0,  # Perspective
        'flipud': 0.0,   # Vertical flip
        'fliplr': 0.5,   # Horizontal flip (realistic for microscopy)
        'mosaic': 0.0,   # Mosaic augmentation (disable for negative training)
        'mixup': 0.0,    # Mixup augmentation (disable for negative training)
    }

    print(f"Training configuration:")
    for key, value in training_args.items():
        if key not in ['data', 'project', 'name']:
            print(f"  {key}: {value}")

    # Train
    results = model.train(**training_args)

    # Get paths
    best_model_path = CHECKPOINTS_DIR / run_name / 'weights' / 'best.pt'
    last_model_path = CHECKPOINTS_DIR / run_name / 'weights' / 'last.pt'

    # Copy to main checkpoints with version name
    versioned_name = f"{NEW_MODEL_BASE}_{version_suffix}.pt"
    dest_path = CHECKPOINTS_DIR / versioned_name

    if best_model_path.exists():
        shutil.copy(best_model_path, dest_path)
        print(f"\n✓ Best model saved to: {dest_path}")

        # Also create a symlink/copy to the standard name
        standard_path = CHECKPOINTS_DIR / f"{NEW_MODEL_BASE}.pt"
        shutil.copy(best_model_path, standard_path)
        print(f"✓ Also copied to: {standard_path}")

    return str(dest_path)


def evaluate_model(model_path: Path, data_yaml: Path):
    """Evaluate the trained model on test set."""
    print(f"\n{'='*60}")
    print("EVALUATING MODEL")
    print(f"{'='*60}")

    if not YOLO_AVAILABLE:
        print("✗ YOLO not available for evaluation")
        return

    model = YOLO(str(model_path))

    # Run validation
    metrics = model.val(data=str(data_yaml), split='test')

    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    # Save metrics
    metrics_file = model_path.parent / f"{model_path.stem}_metrics.json"
    metrics_dict = {
        'map50': float(metrics.box.map50),
        'map50_95': float(metrics.box.map),
        'precision': float(metrics.box.mp),
        'recall': float(metrics.box.mr),
        'model_path': str(model_path),
        'timestamp': datetime.now().isoformat()
    }

    with open(metrics_file, 'w') as f:
        json.dump(metrics_dict, f, indent=2)

    print(f"\n✓ Metrics saved to: {metrics_file}")

    return metrics_dict


def test_on_negative_images(model_path: Path):
    """Test model on negative images to verify no false positives."""
    print(f"\n{'='*60}")
    print("TESTING ON NEGATIVE IMAGES")
    print(f"{'='*60}")

    if not YOLO_AVAILABLE:
        return

    model = YOLO(str(model_path))

    # Check if negative dataset has test split
    test_images_dir = NEGATIVE_DATASET / "images" / "test"

    if not test_images_dir.exists():
        print(f"✗ Test directory not found: {test_images_dir}")
        return

    # Get a sample of negative test images
    import random
    test_images = list(test_images_dir.glob("*.jpg"))[:20]  # Test first 20

    if not test_images:
        print("✗ No test images found")
        return

    print(f"Testing on {len(test_images)} negative images...")

    false_positives = 0
    total_detections = 0

    for img_path in test_images:
        results = model(str(img_path), verbose=False)

        for result in results:
            detections = result.boxes
            if len(detections) > 0:
                # Check if any detection passes confidence threshold
                confidences = detections.conf.cpu().numpy() if hasattr(detections, 'conf') else []
                high_conf = [c for c in confidences if c > 0.25]  # YOLO default threshold

                if high_conf:
                    false_positives += 1
                    total_detections += len(high_conf)

    print(f"\n{'='*60}")
    print("NEGATIVE IMAGE TEST RESULTS")
    print(f"{'='*60}")
    print(f"Total negative images tested: {len(test_images)}")
    print(f"Images with false detections: {false_positives} ({100*false_positives/len(test_images):.1f}%)")
    print(f"Total false detections: {total_detections}")

    if false_positives == 0:
        print("✓ PERFECT: No false positives on negative images!")
    elif false_positives < len(test_images) * 0.1:
        print(f"✓ GOOD: <10% false positive rate")
    else:
        print(f"⚠ WARNING: High false positive rate")

    return {
        'total_images': len(test_images),
        'false_positives': false_positives,
        'total_detections': total_detections
    }


def main():
    parser = argparse.ArgumentParser(description="Train YOLO with negative samples")

    # Mode
    parser.add_argument('--prepare_only', action='store_true',
                       help='Only prepare dataset, do not train')
    parser.add_argument('--quick_test', action='store_true',
                       help='Quick test with minimal settings')
    parser.add_argument('--full_train', action='store_true',
                       help='Full training with all epochs')

    # Dataset
    parser.add_argument('--force_reprepare', action='store_true',
                       help='Reprepare dataset even if exists')

    # Training
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--img_size', type=int, default=640,
                       help='Image size')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device (auto/cpu/0)')

    # Evaluation
    parser.add_argument('--skip_eval', action='store_true',
                       help='Skip evaluation')
    parser.add_argument('--test_negative', action='store_true',
                       help='Test on negative images')

    args = parser.parse_args()

    # Adjust for quick test
    if args.quick_test:
        args.epochs = 10
        args.batch_size = 8

    print("="*60)
    print("YOLO TRAINING WITH NEGATIVE SAMPLES")
    print("="*60)

    # Check prerequisites
    status = check_prerequisites()

    if not status['yolo_available']:
        print("\n✗ YOLO not available. Install with: pip install ultralytics")
        return 1

    if not status['original_dataset_exists']:
        print(f"\n✗ Original dataset not found: {ORIGINAL_DATASET}")
        return 1

    if not status['original_model_exists']:
        print(f"\n⚠ Original model not found: {ORIGINAL_MODEL}")
        print("Will train from YOLOv8n pretrained weights")

    # Backup existing model
    backup_existing_model()

    # Prepare negative dataset
    negative_dataset = prepare_negative_dataset(args)

    if negative_dataset is None:
        print("\n✗ Dataset preparation failed")
        return 1

    data_yaml = negative_dataset / 'data.yaml'

    if args.prepare_only:
        print("\n✓ Dataset preparation complete (prepare_only mode)")
        return 0

    # Train
    try:
        model_path = train_with_negatives(args, data_yaml)
        print(f"\n✓ Training complete: {model_path}")

        # Evaluate
        if not args.skip_eval:
            evaluate_model(Path(model_path), data_yaml)

        # Test on negatives
        if args.test_negative or args.full_train:
            test_on_negative_images(Path(model_path))

        print(f"\n{'='*60}")
        print("TRAINING COMPLETE")
        print(f"{'='*60}")
        print(f"Model saved: {model_path}")
        print(f"\nTo use this model:")
        print(f"1. Update ml/config.py to point to new model")
        print(f"2. Or update predictor to load: {model_path}")
        print(f"3. Test with the four test cases")

        return 0

    except Exception as e:
        print(f"\n✗ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
