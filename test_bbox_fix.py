"""Test the fixed bbox matching logic"""
from ml.dataset.loader import load_apc_dataset
from ml.dataset.preprocessor import CellCropsDataset, get_validation_augmentation
import cv2
import os

print("Loading dataset...")
df = load_apc_dataset()
print(f"Loaded {len(df)} cells from {df['csv_file'].nunique()} images")

# Test with image 0004 which has 5 cells with different classes
test_image = "0004.csv"
image_cells = df[df['csv_file'] == test_image]
print(f"\nTest image {test_image} has {len(image_cells)} cells:")
print(image_cells[['cell_id', 'bethesda_system', 'nucleus_x', 'nucleus_y']].to_string())

# Create dataset with validation transform
dataset = CellCropsDataset(image_cells, transform=get_validation_augmentation())

# Load YOLO bboxes for comparison
from ml.dataset.preprocessor import load_yolo_bboxes
yolo_path = image_cells.iloc[0]['yolo_label_path']
bboxes = load_yolo_bboxes(yolo_path)
print(f"\nYOLO bboxes: {len(bboxes)} bboxes")
for i, (cx, cy, w, h, cls) in enumerate(bboxes):
    print(f"  BBox {i}: class={cls}, center=({cx:.3f}, {cy:.3f})")

# Test loading each cell
print("\n=== Testing cell crop extraction ===")
for i in range(len(image_cells)):
    cell_tensor, label = dataset[i]
    row = image_cells.iloc[i]
    print(f"Cell {i}: {row['bethesda_system']:8} at ({int(row['nucleus_x'])}, {int(row['nucleus_y'])}) → label={label}")

# Verify that cells from same image get different crops
print("\n=== Verification ===")
print("✓ Different cells should have different bboxes")
print("✓ The bbox index should match the cell index within the image")

# Test that the crops are actually different
crops_different = True
prev_crop_hash = None
for i in range(min(3, len(image_cells))):
    cell_tensor, _ = dataset[i]
    # Convert tensor to bytes for comparison
    current_hash = hash(cell_tensor.numpy().tobytes())
    if prev_crop_hash is not None and current_hash == prev_crop_hash:
        crops_different = False
        print(f"✗ Cell {i} has the same crop as previous cell!")
    prev_crop_hash = current_hash

if crops_different:
    print("✓ All tested cells have different crops")
else:
    print("✗ Some cells have identical crops - bug may still exist!")
