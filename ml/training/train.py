"""
CerviStage AI - Main Training Script
Train the cervical cell classification model on the APC dataset
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml.config import *
from ml.dataset import load_apc_dataset, split_by_image, print_dataset_summary
from ml.dataset.preprocessor import CellCropsDataset
from ml.models.cell_classifier import CervicalCellClassifier
from ml.training.augment import get_training_augmentation, get_validation_augmentation
from ml.training.metrics import MetricsCalculator, EarlyStopping, print_metrics, print_confusion_matrix, compute_class_weights


def create_data_loaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame = None
) -> tuple:
    """
    Create PyTorch DataLoaders for training.

    Args:
        train_df: Training annotations
        val_df: Validation annotations
        test_df: Optional test annotations

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    print("Creating data loaders...")

    # Create datasets
    train_dataset = CellCropsDataset(train_df, transform=get_training_augmentation())
    val_dataset = CellCropsDataset(val_df, transform=get_validation_augmentation())

    # Handle class imbalance with weighted sampling
    train_labels = train_df['bethesda_system'].map(CLASS_TO_ID).values
    class_weights = compute_class_weights(train_labels.tolist())
    sample_weights = [class_weights[label] for label in train_labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    test_loader = None
    if test_df is not None and len(test_df) > 0:
        test_dataset = CellCropsDataset(test_df, transform=get_validation_augmentation())
        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True
        )

    print(f"✓ Train batches: {len(train_loader)}")
    print(f"✓ Val batches: {len(val_loader)}")
    if test_loader:
        print(f"✓ Test batches: {len(test_loader)}")

    print(f"✓ Class weights: {class_weights.numpy()}")

    return train_loader, val_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler,
    scaler: GradScaler,
    device: torch.device,
    epoch: int
) -> MetricsCalculator:
    """
    Train for one epoch.

    Args:
        model: Model to train
        dataloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        scaler: Gradient scaler for mixed precision
        device: Training device
        epoch: Current epoch number

    Returns:
        MetricsCalculator with epoch results
    """
    model.train()
    metrics = MetricsCalculator()

    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # Mixed precision training
        with autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        # Backward pass
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

        # Update metrics
        metrics.update(outputs, labels, loss.item())

        # Print progress
        if (batch_idx + 1) % 20 == 0:
            print(f"  Batch [{batch_idx + 1}/{len(dataloader)}] Loss: {loss.item():.4f}")

    # Step scheduler
    if scheduler and isinstance(scheduler, (optim.lr_scheduler.CosineAnnealingLR, optim.lr_scheduler.StepLR)):
        scheduler.step()

    return metrics


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> MetricsCalculator:
    """
    Validate the model.

    Args:
        model: Model to validate
        dataloader: Validation data loader
        criterion: Loss function
        device: Device to use

    Returns:
        MetricsCalculator with validation results
    """
    model.eval()
    metrics = MetricsCalculator()

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            metrics.update(outputs, labels, loss.item())

    return metrics


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    save_dir: Path = None
) -> dict:
    """
    Main training loop.

    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Training device
        save_dir: Directory to save checkpoints

    Returns:
        Dictionary with training history
    """
    save_dir = save_dir or CHECKPOINTS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Learning rate scheduler
    if USE_LR_SCHEDULER:
        if LR_SCHEDULER_TYPE == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=EPOCHS,
                eta_min=MIN_LR
            )
        elif LR_SCHEDULER_TYPE == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=LR_STEP_SIZE,
                gamma=LR_GAMMA
            )
        else:  # plateau
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='min',
                factor=LR_GAMMA,
                patience=5,
                min_lr=MIN_LR
            )
    else:
        scheduler = None

    # Mixed precision training
    scaler = GradScaler()

    # Early stopping
    early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE, mode='max')

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'train_f1': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1': [],
        'best_val_f1': 0.0
    }

    best_val_f1 = 0.0

    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        print("-" * 60)

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device, epoch
        )
        train_results = train_metrics.compute()

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)
        val_results = val_metrics.compute()

        # Update history
        history['train_loss'].append(train_results.get('loss', 0))
        history['train_acc'].append(train_results.get('accuracy', 0))
        history['train_f1'].append(train_results.get('macro_f1', 0))
        history['val_loss'].append(val_results.get('loss', 0))
        history['val_acc'].append(val_results.get('accuracy', 0))
        history['val_f1'].append(val_results.get('macro_f1', 0))

        # Print results
        print(f"\nTrain:", end=" ")
        print_metrics(train_results, prefix="", detailed=False)

        print(f"Val:", end=" ")
        print_metrics(val_results, prefix="", detailed=False)

        # Step plateau scheduler
        if scheduler and isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_results.get('loss', 0))

        # Save best model
        current_val_f1 = val_results.get('macro_f1', 0)
        if current_val_f1 > best_val_f1:
            best_val_f1 = current_val_f1
            history['best_val_f1'] = best_val_f1

            checkpoint_path = save_dir / 'best_model.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': best_val_f1,
                'config': {
                    'num_classes': NUM_CLASSES,
                    'model_type': MODEL_TYPE
                }
            }, checkpoint_path)
            print(f"✓ Saved best model (F1: {best_val_f1:.4f})")

        # Early stopping check
        if early_stopping(current_val_f1):
            print(f"\n✓ Early stopping at epoch {epoch}")
            break

    # Save final model
    final_checkpoint_path = save_dir / 'final_model.pth'
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_f1': current_val_f1,
        'history': history
    }, final_checkpoint_path)
    print(f"✓ Saved final model")

    return history


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train CerviStage AI model')
    parser.add_argument('--quick-test', action='store_true', help='Quick test with limited data')
    args = parser.parse_args()

    print("=" * 60)
    print("CERVISTAGE AI - TRAINING")
    print("=" * 60)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Create output directories
    create_output_directories()

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load dataset
    print("\nLoading APC dataset...")
    try:
        df = load_apc_dataset()
        print(f"✓ Loaded {len(df)} cells from {df['csv_file'].nunique()} images")
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return

    # Print dataset summary
    print_dataset_summary(df)

    # Split dataset
    print("\nSplitting dataset...")
    train_df, val_df, test_df = split_by_image(df)

    # Quick test mode
    if args.quick_test:
        print("Quick test mode - using limited data")
        train_df = train_df.head(100)
        val_df = val_df.head(20)

    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(train_df, val_df, test_df)

    # Create model
    print("\nCreating model...")
    model = CervicalCellClassifier(num_classes=NUM_CLASSES, dropout=DROPOUT_RATE)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Train model
    history = train_model(model, train_loader, val_loader, device)

    # Evaluate on test set
    if test_loader is not None:
        print("\n" + "=" * 60)
        print("TEST SET EVALUATION")
        print("=" * 60)

        # Load best model
        best_checkpoint = torch.load(CHECKPOINTS_DIR / 'best_model.pth', weights_only=False)
        model.load_state_dict(best_checkpoint['model_state_dict'])

        test_metrics = validate(model, test_loader, nn.CrossEntropyLoss(), device)
        test_results = test_metrics.compute()

        print("\nTest Results:")
        print_metrics(test_results, detailed=True)

        print("\nClassification Report:")
        print(test_metrics.get_classification_report())

        print("\nConfusion Matrix:")
        conf_matrix = test_results.get('confusion_matrix')
        if conf_matrix is not None:
            print_confusion_matrix(conf_matrix)

        # Save evaluation report
        with open(EVALUATION_REPORT_FILE, 'w') as f:
            f.write("CERVISTAGE AI - MODEL EVALUATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Dataset: APC Cervical Cytology\n")
            f.write(f"Total Cells: {len(train_df) + len(val_df) + len(test_df)}\n")
            f.write(f"Train/Val/Test Split: {TRAIN_RATIO:.0%}/{VAL_RATIO:.0%}/{TEST_RATIO:.0%} (by image)\n\n")

            f.write("=== PER-CLASS PERFORMANCE ===\n")
            for class_name in BETHESDA_CLASSES:
                precision = test_results.get(f'{class_name}_precision', 0)
                recall = test_results.get(f'{class_name}_recall', 0)
                f1 = test_results.get(f'{class_name}_f1', 0)
                f.write(f"{class_name:>8}: P={precision:.3f} R={recall:.3f} F1={f1:.3f}\n")

            f.write(f"\n=== OVERALL METRICS ===\n")
            f.write(f"Overall Accuracy: {test_results.get('accuracy', 0):.4f}\n")
            f.write(f"Macro F1-Score: {test_results.get('macro_f1', 0):.4f}\n")
            f.write(f"Weighted F1-Score: {test_results.get('weighted_f1', 0):.4f}\n")

            f.write(f"\n=== CONFUSION MATRIX ===\n")
            if conf_matrix is not None:
                f.write(str(conf_matrix))

            f.write(f"\n\n=== TRAINING SUMMARY ===\n")
            f.write(f"Best Validation F1: {history['best_val_f1']:.4f}\n")
            f.write(f"Total Epochs: {len(history['train_loss'])}\n")

        print(f"\n✓ Evaluation report saved to {EVALUATION_REPORT_FILE}")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
