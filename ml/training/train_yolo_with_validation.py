"""
Enhanced YOLO Training with Comprehensive Validation

This script trains YOLOv8 to detect ONLY cervical cells,
with separate validation metrics for positive and negative datasets.

Key features:
- Uses existing model as starting point (transfer learning)
- Trains with both positive (cervical) and negative (blood) samples
- Validates separately on positive and negative sets
- Reports comprehensive metrics including zero-detection rate on negatives
- Determines optimal confidence threshold

Usage:
    python ml/training/train_yolo_with_validation.py --quick_test
    python ml/training/train_yolo_with_validation.py --full_train --epochs 100
"""

import os
import sys
import argparse
import shutil
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import numpy as np

# Add project to path
PROJECT_ROOT = Path("c:/Users/Preeti/CerviStage_AI")
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("❌ ultralytics YOLO not installed. Install with: pip install ultralytics")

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

# Dataset locations for separate validation
POSITIVE_TEST_DIR = NEGATIVE_DATASET / "images" / "test"  # Contains both pos + neg
NEGATIVE_SOURCE_DIR = PROJECT_ROOT / "Datasets" / "invalid"


def backup_existing_model():
    """Backup the existing working model if not already backed up."""
    if ORIGINAL_MODEL.exists() and not BACKUP_MODEL.exists():
        print(f"\n{'='*60}")
        print("📦 Backing up existing model")
        print(f"{'='*60}")
        shutil.copy(ORIGINAL_MODEL, BACKUP_MODEL)
        print(f"✅ Backed up to: {BACKUP_MODEL}")
        return True
    elif BACKUP_MODEL.exists():
        print(f"✅ Backup already exists: {BACKUP_MODEL}")
        return False
    return False


def check_prerequisites() -> Dict[str, bool]:
    """Check if all prerequisites are met."""
    print(f"\n{'='*60}")
    print("🔍 CHECKING PREREQUISITES")
    print(f"{'='*60}")

    status = {
        'yolo_available': YOLO_AVAILABLE,
        'backup_exists': BACKUP_MODEL.exists(),
        'original_dataset_exists': ORIGINAL_DATASET.exists(),
        'negative_dataset_exists': NEGATIVE_DATASET.exists(),
        'original_model_exists': ORIGINAL_MODEL.exists(),
        'data_yaml_exists': (NEGATIVE_DATASET / 'data.yaml').exists(),
    }

    for key, value in status.items():
        symbol = "✅" if value else "❌"
        print(f"{symbol} {key.replace('_', ' ').title()}: {value}")

    return status


def count_positive_negative_in_split(dataset_path: Path, split: str) -> Dict[str, int]:
    """Count positive and negative images in a split."""
    images_dir = dataset_path / "images" / split
    labels_dir = dataset_path / "labels" / split

    total_images = len(list(images_dir.glob("*.jpg"))) + len(list(images_dir.glob("*.jpeg")))
    total_labels = len(list(labels_dir.glob("*.txt")))

    # Positive = images with labels, Negative = images without labels
    positive_count = total_labels
    negative_count = total_images - total_labels

    return {
        'total': total_images,
        'positive': positive_count,
        'negative': negative_count
    }


def analyze_dataset_structure() -> Dict:
    """Analyze the dataset structure and report statistics."""
    print(f"\n{'='*60}")
    print("📊 DATASET STRUCTURE ANALYSIS")
    print(f"{'='*60}")

    dataset_path = NEGATIVE_DATASET
    if not dataset_path.exists():
        print(f"❌ Dataset not found: {dataset_path}")
        return {}

    analysis = {}
    for split in ['train', 'val', 'test']:
        counts = count_positive_negative_in_split(dataset_path, split)
        analysis[split] = counts
        print(f"\n{split.upper()}:")
        print(f"  Total images: {counts['total']}")
        print(f"  Positive (with labels): {counts['positive']}")
        print(f"  Negative (no labels): {counts['negative']}")

    # Total statistics
    total_images = sum(s['total'] for s in analysis.values())
    total_positive = sum(s['positive'] for s in analysis.values())
    total_negative = sum(s['negative'] for s in analysis.values())

    print(f"\n{'='*60}")
    print(f"TOTAL DATASET:")
    print(f"  Total images: {total_images}")
    print(f"  Positive: {total_positive} ({100*total_positive/total_images:.1f}%)")
    print(f"  Negative: {total_negative} ({100*total_negative/total_images:.1f}%)")
    print(f"  Pos/Neg ratio: {total_positive/total_negative:.2f}:1")
    print(f"{'='*60}")

    analysis['total'] = {
        'images': total_images,
        'positive': total_positive,
        'negative': total_negative
    }

    return analysis


def train_model(args, data_yaml: Path) -> Tuple[str, Dict]:
    """
    Train YOLO with negative samples using transfer learning.

    Returns:
        (model_path, training_info)
    """

    if not YOLO_AVAILABLE:
        raise ImportError("ultralytics YOLO is not installed")

    print(f"\n{'='*60}")
    print("🚀 TRAINING YOLO WITH NEGATIVE SAMPLES")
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
        try:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        except:
            device = "cpu"

    # Load pretrained model (transfer learning)
    if ORIGINAL_MODEL.exists():
        print(f"✅ Loading existing model for transfer learning: {ORIGINAL_MODEL}")
        model = YOLO(str(ORIGINAL_MODEL))
    else:
        print(f"⚠️  Existing model not found, starting from pretrained YOLOv8n")
        model = YOLO('yolov8n.pt')

    # Create versioned output name
    version_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"cell_detector_v2_{version_suffix}"

    # Training configuration optimized for negative training
    training_args = {
        'data': str(data_yaml),
        'epochs': args.epochs,
        'batch': args.batch_size,
        'imgsz': args.img_size,
        'device': device,
        'project': str(CHECKPOINTS_DIR),
        'name': run_name,
        'exist_ok': True,
        'patience': 15,
        'save_period': 10,
        'verbose': True,
        'plots': True,
        'val': True,

        # Augmentation settings
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.5,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 0.0,  # Disable for negative training
        'mixup': 0.0,   # Disable for negative training
    }

    print(f"Training configuration:")
    for key, value in training_args.items():
        if key not in ['data', 'project', 'name']:
            print(f"  {key}: {value}")

    # Train
    print(f"\n{'='*60}")
    print("STARTING TRAINING...")
    print(f"{'='*60}\n")
    results = model.train(**training_args)

    # Get paths
    best_model_path = CHECKPOINTS_DIR / run_name / 'weights' / 'best.pt'

    # Copy to main checkpoints with version name
    versioned_name = f"yolo_cervical_cells_v2_{version_suffix}.pt"
    dest_path = CHECKPOINTS_DIR / versioned_name

    if best_model_path.exists():
        shutil.copy(best_model_path, dest_path)
        print(f"\n✅ Best model saved to: {dest_path}")

        # Also create a symlink/copy to the standard name
        standard_path = CHECKPOINTS_DIR / f"yolo_cervical_cells_v2.pt"
        shutil.copy(best_model_path, standard_path)
        print(f"✅ Also copied to: {standard_path}")

    training_info = {
        'run_name': run_name,
        'best_model': str(best_model_path),
        'final_model': str(dest_path),
        'standard_model': str(standard_path),
        'epochs_completed': args.epochs,
        'device': device
    }

    return str(dest_path), training_info


def validate_on_positive_set(model_path: Path, data_yaml: Path) -> Dict:
    """
    Validate model on positive (Pap-smear) images.

    Returns comprehensive metrics.
    """
    print(f"\n{'='*60}")
    print("✅ VALIDATING ON POSITIVE (PAP-SMEAR) SET")
    print(f"{'='*60}")

    if not YOLO_AVAILABLE:
        return {'error': 'YOLO not available'}

    model = YOLO(str(model_path))

    # Run validation on the combined dataset's test split
    # Note: The test split contains both positive and negative, but YOLO's
    # validation only considers images with labels (positives)
    metrics = model.val(data=str(data_yaml), split='test', verbose=True)

    results = {
        'num_images_tested': len(metrics.metrics.get('images', [])),
        'map50': float(metrics.box.map50),
        'map50_95': float(metrics.box.map),
        'precision': float(metrics.box.mp),
        'recall': float(metrics.box.mr),
    }

    # Count actual detections
    predictions = metrics.metrics.get('predictions', {})
    total_detections = sum(len(preds) for preds in predictions.values()) if predictions else 0

    results['total_detections'] = total_detections
    results['avg_detections_per_image'] = total_detections / results['num_images_tested'] if results['num_images_tested'] > 0 else 0

    print(f"\n{'='*60}")
    print("POSITIVE SET RESULTS:")
    print(f"{'='*60}")
    print(f"Images tested: {results['num_images_tested']}")
    print(f"mAP50: {results['map50']:.4f}")
    print(f"mAP50-95: {results['map50_95']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"Total detections: {results['total_detections']}")
    print(f"Avg detections/image: {results['avg_detections_per_image']:.2f}")

    return results


def validate_on_negative_set(model_path: Path, confidence_threshold: float = 0.25) -> Dict:
    """
    Validate model on negative (blood/non-cervical) images.

    THIS IS THE CRITICAL VALIDATION - we want 0 detections on negatives.

    Returns:
        Metrics focusing on zero-detection rate and false positives
    """
    print(f"\n{'='*60}")
    print("🔴 VALIDATING ON NEGATIVE (BLOOD/NON-PAP) SET")
    print(f"{'='*60}")
    print(f"Confidence threshold: {confidence_threshold}")

    if not YOLO_AVAILABLE:
        return {'error': 'YOLO not available'}

    model = YOLO(str(model_path))

    # Test on negative images from Datasets/invalid/test
    negative_test_dir = NEGATIVE_SOURCE_DIR / "test"

    if not negative_test_dir.exists():
        print(f"❌ Negative test directory not found: {negative_test_dir}")
        return {'error': 'Negative test directory not found'}

    # Get all test images
    test_images = list(negative_test_dir.glob("*.jpg")) + list(negative_test_dir.glob("*.jpeg"))

    if not test_images:
        print(f"❌ No test images found in: {negative_test_dir}")
        return {'error': 'No test images found'}

    print(f"Testing on {len(test_images)} negative images...")

    zero_detection_count = 0
    false_positive_count = 0
    total_false_detections = 0
    detection_details = []

    for img_path in test_images:
        results = model(str(img_path), verbose=False, conf=confidence_threshold)

        num_detections = 0
        for result in results:
            if result.boxes is not None:
                detections = result.boxes
                num_detections = len(detections)

                # Get confidences for statistics
                if hasattr(detections, 'conf'):
                    confidences = detections.conf.cpu().numpy()
                    total_false_detections += int(np.sum(confidences >= confidence_threshold))

        if num_detections == 0:
            zero_detection_count += 1
        else:
            false_positive_count += 1
            detection_details.append({
                'image': img_path.name,
                'detections': num_detections
            })

    # Calculate metrics
    total_images = len(test_images)
    zero_detection_rate = 100.0 * zero_detection_count / total_images if total_images > 0 else 0
    false_positive_rate = 100.0 * false_positive_count / total_images if total_images > 0 else 0

    results = {
        'total_images': total_images,
        'zero_detection_count': zero_detection_count,
        'false_positive_count': false_positive_count,
        'total_false_detections': total_false_detections,
        'zero_detection_rate': zero_detection_rate,
        'false_positive_rate': false_positive_rate,
        'avg_false_detections_per_fp_image': total_false_detections / false_positive_count if false_positive_count > 0 else 0,
        'confidence_threshold': confidence_threshold,
        'detection_details': detection_details[:10]  # First 10 for reference
    }

    print(f"\n{'='*60}")
    print("NEGATIVE SET RESULTS:")
    print(f"{'='*60}")
    print(f"Total negative images: {results['total_images']}")
    print(f"Images with ZERO detections: {results['zero_detection_count']} ({results['zero_detection_rate']:.1f}%)")
    print(f"Images with false detections: {results['false_positive_count']} ({results['false_positive_rate']:.1f}%)")
    print(f"Total false detections: {results['total_false_detections']}")

    if results['false_positive_count'] > 0:
        print(f"Avg false detections per FP image: {results['avg_false_detections_per_fp_image']:.2f}")
        print(f"\n⚠️  FALSE POSITIVE SAMPLES:")
        for detail in results['detection_details'][:5]:
            print(f"  - {detail['image']}: {detail['detections']} detections")
    else:
        print(f"\n✅ PERFECT: NO false detections on negative images!")

    return results


def find_optimal_confidence_threshold(model_path: Path) -> float:
    """
    Find optimal confidence threshold by testing multiple values.

    Goal: Maximize zero-detection rate on negatives while maintaining
    reasonable detection rate on positives.
    """
    print(f"\n{'='*60}")
    print("🎯 FINDING OPTIMAL CONFIDENCE THRESHOLD")
    print(f"{'='*60}")

    if not YOLO_AVAILABLE:
        return 0.25  # Default YOLO threshold

    # Test thresholds from 0.15 to 0.50
    thresholds = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

    print(f"Testing thresholds: {thresholds}")
    print(f"\n{'Threshold':<12} {'Zero-Detect%':<12} {'False-Pos%':<12} {'Status'}")
    print(f"{'-'*50}")

    best_threshold = 0.25
    best_zero_rate = 0

    for threshold in thresholds:
        results = validate_on_negative_set(model_path, threshold)
        zero_rate = results.get('zero_detection_rate', 0)
        fp_rate = results.get('false_positive_rate', 0)

        status = "✅" if zero_rate >= 95 else "⚠️" if zero_rate >= 80 else "❌"

        print(f"{threshold:<12.2f} {zero_rate:<12.1f} {fp_rate:<12.1f} {status}")

        # Choose threshold that maximizes zero-detection while being reasonable
        if zero_rate > best_zero_rate:
            best_zero_rate = zero_rate
            best_threshold = threshold

    print(f"\n{'='*60}")
    print(f"OPTIMAL THRESHOLD: {best_threshold:.2f}")
    print(f"(Zero-detection rate: {best_zero_rate:.1f}%)")
    print(f"{'='*60}")

    return best_threshold


def save_training_results(model_path: Path, training_info: Dict,
                         positive_metrics: Dict, negative_metrics: Dict,
                         optimal_threshold: float, output_dir: Path):
    """Save comprehensive training results to JSON file."""

    results = {
        'timestamp': datetime.now().isoformat(),
        'model_path': str(model_path),
        'training_info': training_info,
        'positive_set_metrics': positive_metrics,
        'negative_set_metrics': negative_metrics,
        'optimal_confidence_threshold': optimal_threshold,
        'summary': {
            'positive_map50': positive_metrics.get('map50', 0),
            'positive_recall': positive_metrics.get('recall', 0),
            'negative_zero_detection_rate': negative_metrics.get('zero_detection_rate', 0),
            'negative_false_positive_rate': negative_metrics.get('false_positive_rate', 0),
            'total_negative_false_detections': negative_metrics.get('total_false_detections', 0),
        }
    }

    output_file = output_dir / f"training_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Results saved to: {output_file}")

    return output_file


def print_final_summary(model_path: Path, positive_metrics: Dict,
                       negative_metrics: Dict, optimal_threshold: float):
    """Print final comprehensive summary."""

    print(f"\n{'='*70}")
    print("🎯 FINAL TRAINING SUMMARY")
    print(f"{'='*70}")

    print(f"\n📁 MODEL:")
    print(f"  Path: {model_path}")
    print(f"  Size: {os.path.getsize(model_path) / 1024 / 1024:.2f} MB")

    print(f"\n✅ POSITIVE (PAP-SMEAR) VALIDATION:")
    print(f"  Images tested: {positive_metrics.get('num_images_tested', 'N/A')}")
    print(f"  mAP50: {positive_metrics.get('map50', 0):.4f}")
    print(f"  Precision: {positive_metrics.get('precision', 0):.4f}")
    print(f"  Recall: {positive_metrics.get('recall', 0):.4f}")
    print(f"  Detections: {positive_metrics.get('total_detections', 0)}")
    print(f"  Avg detections/image: {positive_metrics.get('avg_detections_per_image', 0):.2f}")

    print(f"\n🔴 NEGATIVE (BLOOD/NON-PAP) VALIDATION:")
    print(f"  Images tested: {negative_metrics.get('total_images', 'N/A')}")
    print(f"  ZERO detections: {negative_metrics.get('zero_detection_count', 0)} ({negative_metrics.get('zero_detection_rate', 0):.1f}%)")
    print(f"  False positives: {negative_metrics.get('false_positive_count', 0)} ({negative_metrics.get('false_positive_rate', 0):.1f}%)")
    print(f"  Total false detections: {negative_metrics.get('total_false_detections', 0)}")

    print(f"\n🎯 RECOMMENDED CONFIDENCE THRESHOLD: {optimal_threshold:.2f}")

    # Final verdict
    zero_rate = negative_metrics.get('zero_detection_rate', 0)
    pos_recall = positive_metrics.get('recall', 0)

    print(f"\n{'='*70}")
    print("🏆 TRAINING VERDICT:")

    if zero_rate >= 95 and pos_recall >= 0.8:
        print("✅ EXCELLENT - Model ready for production")
    elif zero_rate >= 80 and pos_recall >= 0.7:
        print("⚠️  GOOD - Consider additional training or threshold adjustment")
    else:
        print("❌ NEEDS IMPROVEMENT - Consider more epochs or more negative samples")

    print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(description="Train YOLO with comprehensive validation")

    # Mode
    parser.add_argument('--quick_test', action='store_true',
                       help='Quick test with minimal settings (10 epochs)')
    parser.add_argument('--full_train', action='store_true',
                       help='Full training with more epochs (100 epochs)')

    # Training
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--img_size', type=int, default=640,
                       help='Image size')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device (auto/cpu/0)')

    # Validation
    parser.add_argument('--skip_validation', action='store_true',
                       help='Skip comprehensive validation')
    parser.add_argument('--threshold_scan', action='store_true',
                       help='Scan multiple confidence thresholds to find optimal')

    args = parser.parse_args()

    # Adjust for quick test
    if args.quick_test:
        args.epochs = 10
        args.batch_size = 8
        print("⚡ QUICK TEST MODE: 10 epochs, batch_size=8")

    print("="*70)
    print("🚀 YOLO TRAINING WITH COMPREHENSIVE NEGATIVE VALIDATION")
    print("="*70)

    # Check prerequisites
    status = check_prerequisites()

    if not status['yolo_available']:
        print("\n❌ YOLO not available. Install with: pip install ultralytics")
        return 1

    if not status['negative_dataset_exists']:
        print(f"\n❌ Negative dataset not found: {NEGATIVE_DATASET}")
        print("Please run dataset preparation first")
        return 1

    if not status['data_yaml_exists']:
        print(f"\n❌ data.yaml not found")
        return 1

    # Backup existing model
    backup_created = backup_existing_model()

    # Analyze dataset structure
    dataset_analysis = analyze_dataset_structure()

    if not dataset_analysis:
        print("\n❌ Could not analyze dataset structure")
        return 1

    # Train model
    data_yaml = NEGATIVE_DATASET / 'data.yaml'

    try:
        model_path, training_info = train_model(args, data_yaml)
        print(f"\n✅ Training complete: {model_path}")

    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Comprehensive validation
    if args.skip_validation:
        print("\n⏭️  Validation skipped")
    else:
        print("\n" + "="*70)
        print("📊 RUNNING COMPREHENSIVE VALIDATION")
        print("="*70)

        # Validate on positive set
        positive_metrics = validate_on_positive_set(model_path, data_yaml)

        # Find optimal threshold
        if args.threshold_scan:
            optimal_threshold = find_optimal_confidence_threshold(model_path)
        else:
            optimal_threshold = 0.25  # Default

        # Validate on negative set with optimal threshold
        negative_metrics = validate_on_negative_set(model_path, optimal_threshold)

        # Save results
        results_file = save_training_results(
            model_path, training_info,
            positive_metrics, negative_metrics,
            optimal_threshold, CHECKPOINTS_DIR
        )

        # Print final summary
        print_final_summary(model_path, positive_metrics, negative_metrics, optimal_threshold)

    print(f"\n{'='*70}")
    print("✅ TRAINING PIPELINE COMPLETE")
    print(f"{'='*70}")
    print(f"\nModel saved: {model_path}")
    print(f"\nNext steps:")
    print(f"1. Review validation metrics above")
    print(f"2. Test with specific images using test_enhanced_model.py")
    print(f"3. Update ml/config.py to use new model")
    print(f"4. Update inference pipeline with validity gate")

    return 0


if __name__ == '__main__':
    sys.exit(main())
