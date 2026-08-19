"""
Comprehensive Dataset Audit for CerviStage AI
Verifies the complete APC dataset structure and mappings
"""

import os
import json
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict

# Dataset paths
DATASET_DIR = Path(r"C:\Users\Preeti\Desktop\Haegl\CerviStageAI-folder\APCData cervical cytology cells\APCData cervical cytology cells")
POINTS_DIR = DATASET_DIR / "APCData_points"
CSV_DIR = POINTS_DIR / "labels" / "csv"
JSON_DIR = POINTS_DIR / "labels" / "json"
IMAGES_DIR = POINTS_DIR / "images"
YOLO_DIR = DATASET_DIR / "APCData_YOLO"

print("=" * 80)
print("COMPREHENSIVE APC DATASET AUDIT")
print("=" * 80)

# ============================================================================
# 1. VERIFY DIRECTORY STRUCTURE
# ============================================================================
print("\n1. DIRECTORY STRUCTURE")
print("-" * 80)

dirs_to_check = {
    "CSV Labels": CSV_DIR,
    "JSON Labels": JSON_DIR,
    "Images": IMAGES_DIR,
    "YOLO Labels": YOLO_DIR / "labels",
    "YOLO Images": YOLO_DIR / "images" if (YOLO_DIR / "images").exists() else None
}

for name, path in dirs_to_check.items():
    if path and path.exists():
        file_count = len(list(path.glob("*")))
        print(f"✓ {name}: {path} ({file_count} files)")
    else:
        print(f"✗ {name}: Missing or not accessible")

# ============================================================================
# 2. LOAD AND AUDIT CSV FILES (GROUND TRUTH)
# ============================================================================
print("\n2. CSV FILES (GROUND TRUTH LABELS)")
print("-" * 80)

csv_files = sorted(CSV_DIR.glob("*.csv"))
print(f"Found {len(csv_files)} CSV files")

all_csv_data = []
class_counts = Counter()
image_to_cells = defaultdict(list)
csv_to_image_map = {}

# Read first few CSV files to understand structure
print("\nSample CSV files structure:")
sample_csv_files = csv_files[:5]
for csv_file in sample_csv_files:
    df = pd.read_csv(csv_file)
    print(f"\n{csv_file.name}:")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Rows: {len(df)}")
    if len(df) > 0:
        print(f"  Sample row: {df.iloc[0].to_dict()}")

# ============================================================================
# 3. LOAD ALL CSV DATA AND VERIFY MAPPINGS
# ============================================================================
print("\n3. COMPREHENSIVE CSV DATA AUDIT")
print("-" * 80)

missing_csv_files = []
mismatched_cells = []

for csv_file in csv_files:
    try:
        df = pd.read_csv(csv_file)

        # Track which image this CSV corresponds to
        csv_id = csv_file.stem

        # Get the image filename from the first row
        if len(df) > 0 and 'image_filename' in df.columns:
            image_filename = df.iloc[0]['image_filename']
            csv_to_image_map[csv_id] = image_filename

            # Verify the image exists
            image_path = IMAGES_DIR / image_filename
            if not image_path.exists():
                missing_csv_files.append((csv_id, image_filename))
        else:
            print(f"Warning: {csv_file.name} has no image_filename column or is empty")

        # Collect all cell data
        for _, row in df.iterrows():
            cell_data = {
                'csv_file': csv_id,
                'image_filename': row.get('image_filename', 'unknown'),
                'cell_id': row.get('cell_id', 'unknown'),
                'bethesda_system': row.get('bethesda_system', 'unknown'),
                'nucleus_x': row.get('nucleus_x', None),
                'nucleus_y': row.get('nucleus_y', None)
            }
            all_csv_data.append(cell_data)
            class_counts[cell_data['bethesda_system']] += 1
            image_to_cells[cell_data['csv_file']].append(cell_data)

    except Exception as e:
        print(f"Error reading {csv_file.name}: {e}")

print(f"\nTotal cells loaded from CSV: {len(all_csv_data)}")
print(f"Unique images in CSV: {len(image_to_cells)}")

# ============================================================================
# 4. CLASS DISTRIBUTION (ORIGINAL LABELS)
# ============================================================================
print("\n4. CLASS DISTRIBUTION (ORIGINAL CSV LABELS)")
print("-" * 80)

for class_name, count in class_counts.most_common():
    percentage = (count / len(all_csv_data)) * 100
    print(f"{class_name:20}: {count:4} cells ({percentage:5.1f}%)")

# ============================================================================
# 5. IMAGE TO CSV MAPPING VERIFICATION
# ============================================================================
print("\n5. IMAGE TO CSV MAPPING VERIFICATION")
print("-" * 80)

# Check for missing images
if missing_csv_files:
    print(f"⚠ Images referenced in CSV but not found: {len(missing_csv_files)}")
    for csv_id, img_name in missing_csv_files[:5]:
        print(f"  {csv_id}: {img_name}")
else:
    print("✓ All CSV-referenced images found")

# Verify image files match CSV files
image_files = set([f.stem for f in IMAGES_DIR.glob("*.jpg")])
csv_ids = set(csv_to_image_map.keys())

unmatched_images = image_files - csv_ids
unmatched_csv = csv_ids - image_files

if unmatched_images:
    print(f"⚠ Images without corresponding CSV: {len(unmatched_images)}")
    print(f"  Sample: {list(unmatched_images)[:5]}")

if unmatched_csv:
    print(f"⚠ CSV files without corresponding images: {len(unmatched_csv)}")
    print(f"  Sample: {list(unmatched_csv)[:5]}")

# ============================================================================
# 6. SAMPLE RECORDS (First 20)
# ============================================================================
print("\n6. SAMPLE RECORDS (First 20 cells)")
print("-" * 80)
print("CSV File → Image Filename → Cell ID → Class → Coordinates")
print("-" * 80)

for i, cell in enumerate(all_csv_data[:20]):
    coords = f"({cell['nucleus_x']}, {cell['nucleus_y']})"
    print(f"{cell['csv_file']:8} → {cell['image_filename']:30} → {cell['cell_id']:6} → "
          f"{cell['bethesda_system']:12} → {coords}")

# ============================================================================
# 7. JSON ANNOTATION AUDIT
# ============================================================================
print("\n7. JSON ANNOTATION AUDIT")
print("-" * 80)

json_files = sorted(JSON_DIR.glob("*.json"))
print(f"Found {len(json_files)} JSON files")

# Read a sample JSON file to understand structure
if json_files:
    sample_json = json_files[0]
    with open(sample_json, 'r') as f:
        sample_data = json.load(f)
    print(f"\nSample JSON structure from {sample_json.name}:")
    print(f"Keys: {list(sample_data.keys())}")
    if 'shapes' in sample_data and len(sample_data['shapes']) > 0:
        print(f"Sample shape: {sample_data['shapes'][0]}")

# ============================================================================
# 8. CELL-LEVEL VERIFICATION
# ============================================================================
print("\n8. CELL-LEVEL VERIFICATION")
print("-" * 80)

# Check for cells with missing coordinates
cells_no_coords = [c for c in all_csv_data if c['nucleus_x'] is None or c['nucleus_y'] is None]
if cells_no_coords:
    print(f"⚠ Cells with missing coordinates: {len(cells_no_coords)}")
else:
    print("✓ All cells have coordinates")

# Check for duplicate cell IDs across different images
cell_id_sources = defaultdict(list)
for cell in all_csv_data:
    cell_id_sources[cell['cell_id']].append(cell['csv_file'])

duplicate_cells = {cid: sources for cid, sources in cell_id_sources.items() if len(sources) > 1}
if duplicate_cells:
    print(f"⚠ Cell IDs appearing in multiple images: {len(duplicate_cells)}")
    for cid, sources in list(duplicate_cells.items())[:5]:
        print(f"  Cell {cid} appears in: {sources}")
else:
    print("✓ No duplicate cell IDs across images")

# ============================================================================
# 9. MULTI-CLASS IMAGES CHECK
# ============================================================================
print("\n9. MULTI-CLASS IMAGES CHECK")
print("-" * 80)

multi_class_images = {}
for csv_id, cells in image_to_cells.items():
    classes_in_image = set([c['bethesda_system'] for c in cells])
    if len(classes_in_image) > 1:
        multi_class_images[csv_id] = {
            'classes': classes_in_image,
            'cell_count': len(cells)
        }

if multi_class_images:
    print(f"Images with multiple cell types: {len(multi_class_images)}")
    print("Sample multi-class images:")
    for csv_id, info in list(multi_class_images.items())[:5]:
        print(f"  {csv_id}: {info['classes']} ({info['cell_count']} cells)")
else:
    print("✓ Each image contains cells of only one class")

# ============================================================================
# 10. YOLO LABELS CHECK
# ============================================================================
print("\n10. YOLO LABELS CHECK")
print("-" * 80)

yolo_label_dir = YOLO_DIR / "labels"
if yolo_label_dir.exists():
    yolo_files = list(yolo_label_dir.glob("*.txt"))
    print(f"Found {len(yolo_files)} YOLO label files")

    # Read a sample YOLO file
    if yolo_files:
        sample_yolo = yolo_files[0]
        with open(sample_yolo, 'r') as f:
            yolo_content = f.read()
        print(f"\nSample YOLO file ({sample_yolo.name}):")
        print(yolo_content[:200])
else:
    print("YOLO labels directory not found")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("AUDIT SUMMARY")
print("=" * 80)

issues_found = []
if missing_csv_files:
    issues_found.append(f"Missing images: {len(missing_csv_files)}")
if cells_no_coords:
    issues_found.append(f"Cells without coordinates: {len(cells_no_coords)}")
if duplicate_cells:
    issues_found.append(f"Duplicate cell IDs: {len(duplicate_cells)}")
if unmatched_images:
    issues_found.append(f"Images without CSV: {len(unmatched_images)}")
if unmatched_csv:
    issues_found.append(f"CSV without images: {len(unmatched_csv)}")

if issues_found:
    print("⚠ ISSUES FOUND:")
    for issue in issues_found:
        print(f"  - {issue}")
else:
    print("✓ No critical issues found in dataset structure")

print(f"\nDataset Statistics:")
print(f"  Total CSV files: {len(csv_files)}")
print(f"  Total cells: {len(all_csv_data)}")
print(f"  Total images: {len(image_to_cells)}")
print(f"  Classes: {len(class_counts)}")
print(f"  Multi-class images: {len(multi_class_images)}")

print("\n" + "=" * 80)
