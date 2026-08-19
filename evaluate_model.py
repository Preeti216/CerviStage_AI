"""
Evaluate the trained CerviStage AI model on the test split.
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent))

from ml.config import (
    BEST_MODEL_PATH, CHECKPOINTS_DIR,
    BETHESDA_CLASSES, CLASS_TO_ID, CLASS_DISPLAY_NAMES,
    IMAGE_SIZE, BATCH_SIZE,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO
)
from ml.dataset.loader import load_apc_dataset, print_dataset_summary
from ml.dataset.splitter import split_by_image
from ml.dataset.preprocessor import CellCropsDataset, get_validation_augmentation
from ml.models.cell_classifier import CervicalCellClassifier

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Create output directories
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

def load_model(model_path):
    """Load the trained model."""
    print(f"\nLoading model from: {model_path}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    # Load checkpoint
    checkpoint = torch.load(model_path, weights_only=False, map_location=device)

    # Create model
    model = CervicalCellClassifier(num_classes=len(BETHESDA_CLASSES))
    model.load_state_dict(checkpoint['model_state_dict'])

    # Move to device
    model = model.to(device)
    model.eval()

    print(f"✓ Model loaded successfully")
    if 'val_f1' in checkpoint:
        print(f"  Validation F1: {checkpoint['val_f1']:.4f}")
    if 'epoch' in checkpoint:
        print(f"  Trained for: {checkpoint['epoch']} epochs")

    return model

def evaluate_model(model, test_loader):
    """
    Evaluate the model on test data.

    Returns:
        Dictionary with all evaluation metrics
    """
    print("\nEvaluating model on test set...")

    all_preds = []
    all_labels = []
    all_confidences = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            # Get predictions
            probs = torch.softmax(outputs, dim=1)
            confidences, preds = torch.max(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())

    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_confidences = np.array(all_confidences)

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)

    # Per-class metrics
    precision = precision_score(all_labels, all_preds, average=None, zero_division=0)
    recall = recall_score(all_labels, all_preds, average=None, zero_division=0)
    f1 = f1_score(all_labels, all_preds, average=None, zero_division=0)

    # Macro metrics
    macro_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    macro_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    # Confusion matrix
    conf_matrix = confusion_matrix(all_labels, all_preds)

    # Per-class correct/incorrect counts
    class_counts = {}
    for i, class_name in enumerate(BETHESDA_CLASSES):
        class_mask = all_labels == i
        total_in_class = class_mask.sum()
        correct_in_class = ((all_labels == i) & (all_preds == i)).sum()
        incorrect_in_class = total_in_class - correct_in_class

        class_counts[class_name] = {
            'total': int(total_in_class),
            'correct': int(correct_in_class),
            'incorrect': int(incorrect_in_class)
        }

    # Average loss
    avg_loss = total_loss / len(test_loader)

    return {
        'accuracy': accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'avg_loss': avg_loss,
        'per_class': {
            class_name: {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i]),
                'total': class_counts[class_name]['total'],
                'correct': class_counts[class_name]['correct'],
                'incorrect': class_counts[class_name]['incorrect']
            }
            for i, class_name in enumerate(BETHESDA_CLASSES)
        },
        'confusion_matrix': conf_matrix.tolist(),
        'total_samples': len(all_labels),
        'predictions': all_preds.tolist(),
        'labels': all_labels.tolist(),
        'confidences': all_confidences.tolist()
    }

def plot_confusion_matrix(conf_matrix, class_names, save_path):
    """Create and save confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # Create heatmap using matplotlib
    im = ax.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    # Set ticks and labels
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=[CLASS_DISPLAY_NAMES.get(c, c) for c in class_names],
        yticklabels=[CLASS_DISPLAY_NAMES.get(c, c) for c in class_names],
        title='CerviStage AI - Confusion Matrix (Test Set)',
        ylabel='True Class',
        xlabel='Predicted Class'
    )

    # Rotate the tick labels for better readability
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations
    thresh = conf_matrix.max() / 2.0
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            ax.text(j, i, format(conf_matrix[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if conf_matrix[i, j] > thresh else "black")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Confusion matrix saved to: {save_path}")

def print_evaluation_results(results):
    """Print evaluation results in a formatted way."""
    print("\n" + "=" * 80)
    print("CERVISTAGE AI - MODEL EVALUATION RESULTS")
    print("=" * 80)

    print(f"\nTest Set Statistics:")
    print(f"  Total Samples: {results['total_samples']}")

    print(f"\nOverall Metrics:")
    print(f"  Accuracy:       {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"  Macro Precision: {results['macro_precision']:.4f}")
    print(f"  Macro Recall:    {results['macro_recall']:.4f}")
    print(f"  Macro F1:        {results['macro_f1']:.4f}")
    print(f"  Avg Loss:        {results['avg_loss']:.4f}")

    print(f"\nPer-Class Metrics:")
    print(f"{'Class':<15} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Correct':>8} {'Total':>6}")
    print("-" * 65)

    for class_name in BETHESDA_CLASSES:
        metrics = results['per_class'][class_name]
        print(f"{CLASS_DISPLAY_NAMES.get(class_name, class_name):<15} "
              f"{metrics['precision']:>10.4f} "
              f"{metrics['recall']:>10.4f} "
              f"{metrics['f1']:>10.4f} "
              f"{metrics['correct']:>8} "
              f"{metrics['total']:>6}")

    print(f"\nPrediction Counts:")
    print(f"{'Class':<25} {'Correct':>10} {'Incorrect':>10} {'Total':>8}")
    print("-" * 60)

    for class_name in BETHESDA_CLASSES:
        metrics = results['per_class'][class_name]
        print(f"{CLASS_DISPLAY_NAMES.get(class_name, class_name):<25} "
              f"{metrics['correct']:>10} "
              f"{metrics['incorrect']:>10} "
              f"{metrics['total']:>8}")

def main():
    """Main evaluation function."""
    print("=" * 80)
    print("CERVISTAGE AI - MODEL EVALUATION")
    print("=" * 80)

    # 1. Load dataset
    print("\n1. Loading dataset...")
    try:
        df = load_apc_dataset()
        print(f"✓ Loaded {len(df)} cells from {df['csv_file'].nunique()} images")
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        return

    # 2. Split dataset
    print("\n2. Splitting dataset...")
    train_df, val_df, test_df = split_by_image(df)

    print(f"  Training:   {len(train_df)} cells from {train_df['csv_file'].nunique()} images")
    print(f"  Validation: {len(val_df)} cells from {val_df['csv_file'].nunique()} images")
    print(f"  Test:       {len(test_df)} cells from {test_df['csv_file'].nunique()} images")

    # 3. Load model
    print("\n3. Loading trained model...")
    try:
        model = load_model(BEST_MODEL_PATH)
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return

    # 4. Create test dataset and loader
    print("\n4. Preparing test data...")
    test_dataset = CellCropsDataset(
        test_df,
        transform=get_validation_augmentation()
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )
    print(f"✓ Test loader ready: {len(test_dataset)} samples")

    # 5. Evaluate model
    print("\n5. Evaluating model...")
    results = evaluate_model(model, test_loader)

    # 6. Print results
    print_evaluation_results(results)

    # 7. Save results to JSON
    results_path = CHECKPOINTS_DIR / 'evaluation_results.json'
    save_results = {
        'model_path': str(BEST_MODEL_PATH),
        'test_set_size': len(test_dataset),
        'test_images': test_df['csv_file'].nunique(),
        'metrics': {
            'accuracy': float(results['accuracy']),
            'macro_precision': float(results['macro_precision']),
            'macro_recall': float(results['macro_recall']),
            'macro_f1': float(results['macro_f1']),
            'avg_loss': float(results['avg_loss'])
        },
        'per_class_metrics': results['per_class'],
        'confusion_matrix': results['confusion_matrix']
    }

    with open(results_path, 'w') as f:
        json.dump(save_results, f, indent=2)
    print(f"\n✓ Results saved to: {results_path}")

    # 8. Save confusion matrix plot
    conf_matrix_path = CHECKPOINTS_DIR / 'confusion_matrix.png'
    plot_confusion_matrix(
        np.array(results['confusion_matrix']),
        BETHESDA_CLASSES,
        conf_matrix_path
    )

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)

if __name__ == '__main__':
    main()
