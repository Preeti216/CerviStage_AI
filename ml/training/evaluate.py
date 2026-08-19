"""
CerviStage AI - Comprehensive Evaluation Script
Evaluates cell detection and Bethesda classification models
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
import cv2

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml.config import (
    BETHESDA_CLASSES, NUM_CLASSES, CLASS_DISPLAY_NAMES,
    CHECKPOINTS_DIR, LOGS_DIR
)
from ml.dataset import load_apc_dataset, split_by_image
from ml.dataset.preprocessor import CellCropsDataset
from ml.models.cell_classifier import CervicalCellClassifier
from ml.models.cell_detector import CellDetector, YOLO_AVAILABLE
from ml.training.augment import get_validation_augmentation
from ml.training.metrics import MetricsCalculator


class ComprehensiveEvaluator:
    """
    Comprehensive evaluation of CerviStage AI pipeline.

    Evaluates:
    1. Cell detection performance
    2. Bethesda classification performance
    3. End-to-end pipeline performance
    """

    def __init__(self, device: str = 'auto'):
        """Initialize evaluator."""
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"Evaluation device: {self.device}")

    def evaluate_classification(
        self,
        model_path: str = None,
        test_df = None
    ) -> Dict:
        """
        Evaluate Bethesda classification model.

        Args:
            model_path: Path to model checkpoint
            test_df: Test DataFrame (if None, loads and splits dataset)

        Returns:
            Dictionary with evaluation results
        """
        print("\n" + "="*60)
        print("CLASSIFICATION EVALUATION")
        print("="*60)

        # Load dataset if not provided
        if test_df is None:
            print("Loading dataset...")
            df = load_apc_dataset()
            train_df, val_df, test_df = split_by_image(df)
            print(f"Test set: {len(test_df)} cells from {test_df['csv_file'].nunique()} images")

        # Create dataset and loader
        test_dataset = CellCropsDataset(test_df, transform=get_validation_augmentation())
        test_loader = DataLoader(
            test_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=2
        )

        # Load model
        if model_path is None:
            model_path = CHECKPOINTS_DIR / 'best_model.pth'

        print(f"Loading model from: {model_path}")
        model = CervicalCellClassifier(num_classes=NUM_CLASSES)
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model = model.to(self.device)
        model.eval()

        # Evaluate
        metrics = MetricsCalculator()
        criterion = nn.CrossEntropyLoss()

        print("Running evaluation...")
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                metrics.update(outputs, labels, loss.item())

        # Compute metrics
        results = metrics.compute()

        # Print results
        print("\n" + "-"*60)
        print("OVERALL METRICS")
        print("-"*60)
        print(f"Accuracy: {results['accuracy']:.4f}")
        print(f"Macro Precision: {results['macro_precision']:.4f}")
        print(f"Macro Recall: {results['macro_recall']:.4f}")
        print(f"Macro F1: {results['macro_f1']:.4f}")
        print(f"Weighted F1: {results['weighted_f1']:.4f}")

        print("\n" + "-"*60)
        print("PER-CLASS PERFORMANCE")
        print("-"*60)
        for class_name in BETHESDA_CLASSES:
            precision = results.get(f'{class_name}_precision', 0.0)
            recall = results.get(f'{class_name}_recall', 0.0)
            f1 = results.get(f'{class_name}_f1', 0.0)

            # Get counts from confusion matrix
            conf_matrix = results.get('confusion_matrix')
            if conf_matrix is not None:
                class_idx = BETHESDA_CLASSES.index(class_name)
                total = conf_matrix[class_idx].sum()
                correct = conf_matrix[class_idx, class_idx]
                incorrect = total - correct
            else:
                total, correct, incorrect = 0, 0, 0

            print(f"{class_name:>8}: P={precision:.3f} R={recall:.3f} F1={f1:.3f} | {correct}/{total} correct")

        # Print classification report
        print("\n" + "-"*60)
        print("CLASSIFICATION REPORT")
        print("-"*60)
        print(metrics.get_classification_report())

        # Print confusion matrix
        print("\n" + "-"*60)
        print("CONFUSION MATRIX")
        print("-"*60)
        self._print_confusion_matrix(results['confusion_matrix'])

        # Prepare summary results
        summary = {
            'overall': {
                'accuracy': float(results['accuracy']),
                'macro_precision': float(results['macro_precision']),
                'macro_recall': float(results['macro_recall']),
                'macro_f1': float(results['macro_f1']),
                'weighted_f1': float(results['weighted_f1'])
            },
            'per_class': {},
            'confusion_matrix': results['confusion_matrix'].tolist() if results.get('confusion_matrix') is not None else []
        }

        for class_name in BETHESDA_CLASSES:
            summary['per_class'][class_name] = {
                'precision': float(results.get(f'{class_name}_precision', 0.0)),
                'recall': float(results.get(f'{class_name}_recall', 0.0)),
                'f1': float(results.get(f'{class_name}_f1', 0.0))
            }

        return summary

    def evaluate_detection(
        self,
        detector_path: str = None,
        test_images: List[str] = None,
        test_labels: List[str] = None
    ) -> Dict:
        """
        Evaluate cell detection performance.

        Args:
            detector_path: Path to YOLO detector
            test_images: List of test image paths
            test_labels: List of corresponding label paths

        Returns:
            Dictionary with detection metrics
        """
        print("\n" + "="*60)
        print("CELL DETECTION EVALUATION")
        print("="*60)

        if not YOLO_AVAILABLE:
            print("⚠ YOLO not available. Skipping detection evaluation.")
            return {}

        if detector_path is None:
            detector_path = CHECKPOINTS_DIR / 'cell_detector.pt'

        if not os.path.exists(detector_path):
            print(f"⚠ Detector not found at {detector_path}")
            print("To train a detector, run:")
            print("  from ml.models.cell_detector import train_cell_detector")
            print("  train_cell_detector()")
            return {}

        # Load detector
        print(f"Loading detector from: {detector_path}")
        detector = CellDetector(model_path=str(detector_path))

        # Load test data if not provided
        if test_images is None:
            from ml.config import YOLO_IMAGES_DIR, YOLO_LABELS_DIR

            test_images = list(Path(YOLO_IMAGES_DIR).glob('*.jpg'))[:20]  # Test on 20 images
            test_labels = []
            for img_path in test_images:
                label_files = list(Path(YOLO_LABELS_DIR).glob(f"{img_path.stem}*.txt"))
                if label_files:
                    test_labels.append(label_files[0])

        print(f"Testing on {len(test_images)} images...")

        # Simple detection metrics (count-based)
        detected_counts = []
        ground_truth_counts = []

        for img_path, label_path in zip(test_images, test_labels):
            # Count ground truth cells
            gt_count = 0
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    gt_count = len([line for line in f if line.strip()])

            ground_truth_counts.append(gt_count)

            # Count detected cells
            detections = detector.detect(str(img_path))
            detected_counts.append(len(detections))

        # Compute metrics
        detected_counts = np.array(detected_counts)
        ground_truth_counts = np.array(ground_truth_counts)

        avg_detected = detected_counts.mean()
        avg_gt = ground_truth_counts.mean()

        print(f"\nAverage cells per image:")
        print(f"  Ground truth: {avg_gt:.1f}")
        print(f"  Detected: {avg_detected:.1f}")
        print(f"  Difference: {avg_detected - avg_gt:.1f}")

        summary = {
            'avg_ground_truth_cells': float(avg_gt),
            'avg_detected_cells': float(avg_detected),
            'avg_difference': float(avg_detected - avg_gt),
            'test_images': len(test_images)
        }

        return summary

    def _print_confusion_matrix(self, conf_matrix: np.ndarray):
        """Print confusion matrix in readable format."""
        if conf_matrix is None:
            return

        print("\n             Predicted")
        print("             ", end="")
        for cls in BETHESDA_CLASSES:
            print(f"{cls[:4]:>6}", end=" ")
        print()

        for i, true_cls in enumerate(BETHESDA_CLASSES):
            print(f"True {true_cls[:4]:<6}", end=" ")
            for j in range(len(BETHESDA_CLASSES)):
                print(f"{conf_matrix[i, j]:>6}", end=" ")
            print()

    def plot_confusion_matrix(
        self,
        conf_matrix: np.ndarray,
        output_path: str = None
    ):
        """
        Plot confusion matrix as heatmap.

        Args:
            conf_matrix: Confusion matrix array
            output_path: Path to save plot
        """
        if conf_matrix is None:
            return

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            conf_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=BETHESDA_CLASSES,
            yticklabels=BETHESDA_CLASSES,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Bethesda Classification Confusion Matrix', fontsize=14, pad=20)
        plt.xlabel('Predicted Class', fontsize=12)
        plt.ylabel('True Class', fontsize=12)
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"✓ Confusion matrix plot saved to {output_path}")

        plt.close()

    def save_evaluation_report(
        self,
        results: Dict,
        output_path: str = None
    ):
        """
        Save evaluation results to JSON file.

        Args:
            results: Dictionary with evaluation results
            output_path: Path to save report
        """
        if output_path is None:
            output_path = CHECKPOINTS_DIR / 'evaluation_results_v2.json'

        output_path = Path(output_path)

        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n✓ Evaluation report saved to {output_path}")


def main():
    """Main evaluation function."""
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate CerviStage AI models')
    parser.add_argument('--model-path', type=str, help='Path to model checkpoint')
    parser.add_argument('--detector-path', type=str, help='Path to cell detector')
    parser.add_argument('--output', type=str, help='Output path for results')
    parser.add_argument('--plot', action='store_true', help='Generate confusion matrix plot')
    args = parser.parse_args()

    # Create evaluator
    evaluator = ComprehensiveEvaluator()

    # Run evaluation
    all_results = {}

    # Classification evaluation
    classification_results = evaluator.evaluate_classification(args.model_path)
    all_results['classification'] = classification_results

    # Detection evaluation
    detection_results = evaluator.evaluate_detection(args.detector_path)
    if detection_results:
        all_results['detection'] = detection_results

    # Generate plot if requested
    if args.plot and classification_results.get('confusion_matrix'):
        conf_matrix = np.array(classification_results['confusion_matrix'])
        plot_path = CHECKPOINTS_DIR / 'confusion_matrix_v2.png'
        evaluator.plot_confusion_matrix(conf_matrix, plot_path)

    # Save results
    evaluator.save_evaluation_report(all_results, args.output)

    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)


if __name__ == '__main__':
    main()
