"""
CerviStage AI - Training Metrics
Metrics calculation and evaluation utilities
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from typing import Dict, List, Optional
from ml.config import BETHESDA_CLASSES


class MetricsCalculator:
    """
    Calculate and aggregate training/validation metrics.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all metrics."""
        self.predictions = []
        self.targets = []
        self.losses = []

    def update(self, outputs: torch.Tensor, targets: torch.Tensor, loss: float):
        """
        Update metrics with a new batch.

        Args:
            outputs: Model predictions (logits)
            targets: Ground truth labels
            loss: Batch loss value
        """
        # Get predictions
        preds = torch.argmax(outputs, dim=1)

        # Convert to numpy and store
        self.predictions.extend(preds.cpu().numpy().tolist())
        self.targets.extend(targets.cpu().numpy().tolist())
        self.losses.append(loss)

    def compute(self) -> Dict:
        """
        Compute all metrics.

        Returns:
            Dictionary with metric values
        """
        if not self.targets:
            return {}

        targets = np.array(self.targets)
        predictions = np.array(self.predictions)

        # Basic metrics
        accuracy = accuracy_score(targets, predictions)

        # Precision, recall, F1
        precision, recall, f1, support = precision_recall_fscore_support(
            targets, predictions, average='macro', zero_division=0
        )

        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            targets, predictions, average='weighted', zero_division=0
        )

        # Per-class metrics
        per_class_precision = {}
        per_class_recall = {}
        per_class_f1 = {}

        precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
            targets, predictions, average=None, zero_division=0
        )

        for i, class_name in enumerate(BETHESDA_CLASSES):
            if i < len(precision_per_class):
                per_class_precision[class_name] = precision_per_class[i]
                per_class_recall[class_name] = recall_per_class[i]
                per_class_f1[class_name] = f1_per_class[i]

        # Confusion matrix
        conf_matrix = confusion_matrix(targets, predictions)

        # Average loss
        avg_loss = np.mean(self.losses) if self.losses else 0.0

        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'macro_precision': precision,
            'macro_recall': recall,
            'macro_f1': f1,
            'weighted_precision': weighted_precision,
            'weighted_recall': weighted_recall,
            'weighted_f1': weighted_f1,
            'confusion_matrix': conf_matrix,
            **{f'{cls}_precision': per_class_precision.get(cls, 0.0) for cls in BETHESDA_CLASSES},
            **{f'{cls}_recall': per_class_recall.get(cls, 0.0) for cls in BETHESDA_CLASSES},
            **{f'{cls}_f1': per_class_f1.get(cls, 0.0) for cls in BETHESDA_CLASSES},
        }

    def get_classification_report(self) -> str:
        """
        Get sklearn classification report as string.

        Returns:
            Formatted classification report
        """
        if not self.targets:
            return "No data"

        targets = np.array(self.targets)
        predictions = np.array(self.predictions)

        return classification_report(
            targets, predictions,
            target_names=BETHESDA_CLASSES,
            zero_division=0
        )


class EarlyStopping:
    """
    Early stopping to prevent overfitting.

    Monitors a metric and stops training when it stops improving.
    """

    def __init__(self, patience: int = 10, mode: str = 'max', min_delta: float = 0.0):
        """
        Initialize early stopping.

        Args:
            patience: Number of epochs to wait before stopping
            mode: 'max' for metrics to maximize, 'min' for metrics to minimize
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        """
        Check if should stop training.

        Args:
            score: Current metric value

        Returns:
            True if should stop training
        """
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True

        return False


def print_metrics(results: Dict, prefix: str = "", detailed: bool = False):
    """
    Print metrics in a formatted way.

    Args:
        results: Dictionary with metric values
        prefix: Prefix to add to each line
        detailed: Whether to print detailed per-class metrics
    """
    if not results:
        print(f"{prefix}No metrics to display")
        return

    # Print main metrics
    print(f"{prefix}Loss: {results.get('loss', 0):.4f}")
    print(f"{prefix}Accuracy: {results.get('accuracy', 0):.4f}")
    print(f"{prefix}Macro F1: {results.get('macro_f1', 0):.4f}")

    if detailed:
        print(f"{prefix}Macro Precision: {results.get('macro_precision', 0):.4f}")
        print(f"{prefix}Macro Recall: {results.get('macro_recall', 0):.4f}")

        # Per-class metrics
        print(f"\n{prefix}Per-Class Performance:")
        for class_name in BETHESDA_CLASSES:
            f1 = results.get(f'{class_name}_f1', 0.0)
            precision = results.get(f'{class_name}_precision', 0.0)
            recall = results.get(f'{class_name}_recall', 0.0)
            print(f"{prefix}  {class_name}: P={precision:.3f} R={recall:.3f} F1={f1:.3f}")


def print_confusion_matrix(conf_matrix: np.ndarray):
    """
    Print confusion matrix in a readable format.

    Args:
        conf_matrix: Confusion matrix array
    """
    print("\nConfusion Matrix:")
    print("             Predicted")
    print("             ", end="")
    for cls in BETHESDA_CLASSES:
        print(f"{cls[:4]:>4}", end=" ")
    print()

    for i, true_cls in enumerate(BETHESDA_CLASSES):
        print(f"True {true_cls[:4]:<4}", end=" ")
        for j in range(len(BETHESDA_CLASSES)):
            print(f"{conf_matrix[i, j]:>4}", end=" ")
        print()


def compute_class_weights(labels: List[int]) -> torch.Tensor:
    """
    Compute class weights for handling imbalanced data.

    Args:
        labels: List of class labels

    Returns:
        Tensor of class weights
    """
    import collections

    # Count occurrences
    counter = collections.Counter(labels)
    total = len(labels)

    # Compute weights (inverse frequency)
    weights = []
    for i in range(len(BETHESDA_CLASSES)):
        count = counter.get(i, 1)
        weight = total / (len(BETHESDA_CLASSES) * count)
        weights.append(weight)

    return torch.tensor(weights, dtype=torch.float32)


if __name__ == '__main__':
    # Test metrics calculator
    print("Testing MetricsCalculator...")

    calc = MetricsCalculator()

    # Simulate some predictions
    for i in range(10):
        outputs = torch.randn(8, 6)
        targets = torch.randint(0, 6, (8,))
        loss = 0.5
        calc.update(outputs, targets, loss)

    results = calc.compute()
    print(f"✓ Metrics computed")
    print(f"  Accuracy: {results['accuracy']:.4f}")
    print(f"  Macro F1: {results['macro_f1']:.4f}")

    print("\n✓ All tests passed")
