"""
Audit the dataset loading and label mapping
"""

from ml.dataset import load_apc_dataset
from ml.config import CLASS_NAME_NORMALIZATION, CLASS_TO_ID, BETHESDA_CLASSES
import pandas as pd

print('=== Dataset Audit ===')
df = load_apc_dataset()
print(f'Total cells: {len(df)}')
print(f'Total images: {df["csv_file"].nunique()}')

print('\n=== Original CSV Labels (Before Normalization) ===')
# Load raw data to see original labels
raw_data = []
import os
csv_dir = r"C:\Users\Preeti\Desktop\Haegl\CerviStageAI-folder\APCData cervical cytology cells\APCData cervical cytology cells\APCData_points\labels\csv"
for csv_file in os.listdir(csv_dir)[:10]:
    if csv_file.endswith('.csv'):
        csv_path = os.path.join(csv_dir, csv_file)
        temp_df = pd.read_csv(csv_path)
        raw_data.extend(temp_df['bethesda_system'].tolist())

from collections import Counter
raw_counts = Counter(raw_data)
print("Raw CSV labels found:")
for label, count in raw_counts.most_common():
    print(f"  {label}: {count}")

print('\n=== Class Name Normalization Mapping ===')
print(f"Normalization mapping: {CLASS_NAME_NORMALIZATION}")

print('\n=== After Normalization ===')
normalized_counts = df['bethesda_system'].value_counts()
for class_name, count in normalized_counts.items():
    print(f'{class_name}: {count}')

print('\n=== Class to ID Mapping ===')
for class_name, class_id in CLASS_TO_ID.items():
    print(f'{class_name}: ID {class_id}')

print('\n=== Sample of Loaded Data ===')
print(df[['csv_file', 'bethesda_system', 'nucleus_x', 'nucleus_y']].head(10))

print('\n=== Check for Label Issues ===')
# Check if all cells from same image have consistent labels
image_class_variance = df.groupby('csv_file')['bethesda_system'].nunique()
multi_class_images = image_class_variance[image_class_variance > 1]
print(f'Images with multiple cell types: {len(multi_class_images)}')
print(f'Sample multi-class images: {multi_class_images.head(5).index.tolist()}')
