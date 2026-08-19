"""Verify dataset loading and paths"""
from ml.dataset.loader import load_apc_dataset
from ml.config import BETHESDA_CLASSES
import os

df = load_apc_dataset()
print('=== Dataset Loading Verification ===')
print(f'Total cells: {len(df)}')
print(f'Total images: {df["csv_file"].nunique()}')

print('\n=== Class Distribution After Normalization ===')
for class_name in BETHESDA_CLASSES:
    count = (df['bethesda_system'] == class_name).sum()
    pct = (count / len(df)) * 100
    print(f'{class_name:12}: {count:4} cells ({pct:5.1f}%)')

print('\n=== Sample Records (5 cells) ===')
for i in range(min(5, len(df))):
    row = df.iloc[i]
    print(f'CSV: {row["csv_file"]:8} | Class: {row["bethesda_system"]:8} | Coords: ({int(row["nucleus_x"])}, {int(row["nucleus_y"])})')

print('\n=== Verify Image Paths Exist ===')
points_exists = df['points_image_path'].apply(os.path.exists).all()
yolo_exists = df['yolo_image_path'].apply(os.path.exists).all()
yolo_label_exists = df['yolo_label_path'].apply(os.path.exists).all()
print(f'Points images exist: {points_exists}')
print(f'YOLO images exist: {yolo_exists}')
print(f'YOLO labels exist: {yolo_label_exists}')

print('\n=== Image Filename Examples ===')
print('Points image:', df.iloc[0]['points_image_path'])
print('YOLO image:', df.iloc[0]['yolo_image_path'])
print('YOLO label:', df.iloc[0]['yolo_label_path'])
