"""
Test training script step by step
"""

import sys
import torch
from ml.dataset import load_apc_dataset, split_by_image, print_dataset_summary
from ml.training.train import create_data_loaders, train_model
from ml.models.cell_classifier import CervicalCellClassifier
from ml.config import *

print("Step 1: Loading dataset...")
try:
    df = load_apc_dataset()
    print(f"✓ Loaded {len(df)} cells from {df['csv_file'].nunique()} images")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nStep 2: Printing dataset summary...")
print_dataset_summary(df)

print("\nStep 3: Splitting dataset...")
try:
    train_df, val_df, test_df = split_by_image(df)
    print(f"✓ Split complete")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nStep 4: Quick test mode - limiting data...")
train_df = train_df.head(100)
val_df = val_df.head(20)
print(f"✓ Limited data for quick test")

print("\nStep 5: Creating data loaders...")
try:
    train_loader, val_loader, test_loader = create_data_loaders(train_df, val_df, test_df)
    print(f"✓ Data loaders created")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nStep 6: Creating model...")
try:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CervicalCellClassifier(num_classes=NUM_CLASSES, dropout=DROPOUT_RATE)
    model = model.to(device)
    print(f"✓ Model created on {device}")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nStep 7: Starting training...")
try:
    history = train_model(model, train_loader, val_loader, device)
    print(f"✓ Training complete")
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n✓ All steps completed successfully!")
