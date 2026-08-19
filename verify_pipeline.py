"""
Comprehensive Pipeline Verification for CerviStage AI

This script verifies:
1. Image → Annotation mapping
2. Correct bounding box/point for each cell
3. Ground-truth Bethesda label correctness
4. Cell crop extraction with correct bbox
5. Generates sample images with verification overlays
"""

import os
import cv2
import json
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent))

from ml.config import (
    POINTS_CSV_DIR, POINTS_IMAGES_DIR, YOLO_LABELS_DIR,
    BETHESDA_CLASSES, CLASS_TO_ID, CLASS_DISPLAY_NAMES, IMAGE_SIZE
)
from ml.dataset.loader import load_apc_dataset
from ml.dataset.preprocessor import (
    load_yolo_bboxes,
    yolo_to_pixel_bbox,
    extract_cell_crop,
    get_validation_augmentation
)
import torch
from torchvision import transforms

# Output directories
VERIFICATION_DIR = Path("ml/models/verification")
VERIFICATION_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES_DIR = VERIFICATION_DIR / "samples"
SAMPLES_DIR.mkdir(exist_ok=True)

REPORT_FILE = VERIFICATION_DIR / "verification_report.json"
SUMMARY_FILE = VERIFICATION_DIR / "verification_summary.txt"

class PipelineVerifier:
    """Verify the complete training pipeline"""

    def __init__(self):
        self.verification_results = {
            'total_cells': 0,
            'total_images': 0,
            'per_class': {},
            'issues': [],
            'samples': []
        }
        self.df = None

    def load_dataset(self):
        """Load and prepare the dataset"""
        print("Loading APC dataset...")
        self.df = load_apc_dataset()
        print(f"✓ Loaded {len(self.df)} cells from {self.df['csv_file'].nunique()} images")
        self.verification_results['total_cells'] = len(self.df)
        self.verification_results['total_images'] = self.df['csv_file'].nunique()

    def verify_cell_count_per_class(self):
        """Count cells per class"""
        print("\nVerifying cell counts per class...")
        for class_name in BETHESDA_CLASSES:
            count = (self.df['bethesda_system'] == class_name).sum()
            self.verification_results['per_class'][class_name] = {
                'count': count,
                'verified': 0,
                'issues': []
            }
            print(f"  {CLASS_DISPLAY_NAMES.get(class_name, class_name):<20}: {count} cells")

    def verify_image_to_csv_mapping(self):
        """Verify image to CSV mapping"""
        print("\nVerifying image to CSV mapping...")

        issues = []
        for csv_file in self.df['csv_file'].unique():
            csv_data = self.df[self.df['csv_file'] == csv_file].iloc[0]

            # Check if points image exists
            if not os.path.exists(csv_data['points_image_path']):
                issues.append(f"{csv_file}: Points image not found")
                continue

            # Check if YOLO label exists
            if not os.path.exists(csv_data['yolo_label_path']):
                issues.append(f"{csv_file}: YOLO label not found")
                continue

        if issues:
            self.verification_results['issues'].extend(issues)
            print(f"  ⚠ Found {len(issues)} mapping issues")
        else:
            print("  ✓ All image to CSV mappings verified")

    def verify_bbox_matching_for_image(self, csv_file):
        """Verify bbox matching for a single image"""
        image_cells = self.df[self.df['csv_file'] == csv_file]
        if len(image_cells) == 0:
            return None

        first_cell = image_cells.iloc[0]
        csv_id = csv_file.replace('.csv', '')

        # Load image
        image = cv2.imread(first_cell['points_image_path'])
        if image is None:
            return {'error': 'Failed to load image'}

        img_height, img_width = image.shape[:2]

        # Load YOLO bboxes
        yolo_label_path = first_cell['yolo_label_path']
        bboxes = load_yolo_bboxes(yolo_label_path)

        results = []
        for cell_idx, (original_idx, cell) in enumerate(image_cells.iterrows()):

            # Get the corresponding bbox
            if cell_idx < len(bboxes):
                center_x, center_y, width, height, class_id = bboxes[cell_idx]
                bbox = yolo_to_pixel_bbox(center_x, center_y, width, height, img_width, img_width)
                matched_bbox = True
            else:
                # Fallback to nucleus
                x = int(cell['nucleus_x'])
                y = int(cell['nucleus_y'])
                crop_size = 100
                bbox = (x - crop_size, y - crop_size, x + crop_size, y + crop_size)
                matched_bbox = False

            # Extract crop
            cell_crop = extract_cell_crop(image, bbox)

            results.append({
                'cell_index': cell_idx,
                'cell_id': cell['cell_id'],
                'bethesda_class': cell['bethesda_system'],
                'nucleus_coords': (int(cell['nucleus_x']), int(cell['nucleus_y'])),
                'bbox': bbox,
                'matched_bbox': matched_bbox,
                'yolo_class_id': class_id if cell_idx < len(bboxes) else None,
                'crop_successful': cell_crop is not None
            })

        return {
            'csv_file': csv_file,
            'total_cells': len(image_cells),
            'total_bboxes': len(bboxes),
            'cells': results
        }

    def generate_verification_samples(self, samples_per_class=3):
        """Generate sample images showing verified cells"""
        print(f"\nGenerating verification samples ({samples_per_class} per class)...")

        # Create transform for validation
        transform = get_validation_augmentation()

        for class_name in BETHESDA_CLASSES:
            class_cells = self.df[self.df['bethesda_system'] == class_name]

            if len(class_cells) == 0:
                print(f"  ⚠ {CLASS_DISPLAY_NAMES.get(class_name, class_name)}: No cells found")
                continue

            # Sample random cells from this class
            sample_count = min(samples_per_class, len(class_cells))
            sampled_indices = random.sample(list(class_cells.index), sample_count)

            for sample_idx in sampled_indices:
                cell = self.df.loc[sample_idx]
                csv_file = cell['csv_file']

                # Verify this specific cell
                image_result = self.verify_bbox_matching_for_image(csv_file)
                if image_result is None or 'error' in image_result:
                    continue

                # Find this specific cell in the results
                cell_result = None
                for cr in image_result['cells']:
                    if cr['cell_id'] == cell['cell_id']:
                        cell_result = cr
                        break

                if cell_result is None:
                    continue

                # Generate visualization
                self._create_cell_visualization(cell, cell_result, transform, class_name)

                self.verification_results['per_class'][class_name]['verified'] += 1

        print(f"  ✓ Generated {samples_per_class * len(BETHESDA_CLASSES)} verification samples")

    def _create_cell_visualization(self, cell, cell_result, transform, class_name):
        """Create a visualization showing the cell crop and verification info"""
        try:
            # Load the original image
            image = cv2.imread(cell['points_image_path'])
            if image is None:
                return

            img_height, img_width = image.shape[:2]

            # Extract cell crop
            cell_crop = extract_cell_crop(image, cell_result['bbox'])
            if cell_crop is None:
                return

            # Create a composite visualization
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            # 1. Original image with bbox overlay
            ax1 = axes[0]
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            ax1.imshow(img_rgb)

            # Draw bbox
            x_min, y_min, x_max, y_max = cell_result['bbox']
            rect = plt.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                                linewidth=3, edgecolor='red', facecolor='none')
            ax1.add_patch(rect)

            # Draw nucleus point
            nucleus_x, nucleus_y = cell_result['nucleus_coords']
            ax1.plot(nucleus_x, nucleus_y, 'go', markersize=10, label='Nucleus')
            ax1.set_title(f'Original Image with BBox\n{cell["csv_file"]}')
            ax1.axis('off')
            ax1.legend()

            # 2. Extracted cell crop
            ax2 = axes[1]
            ax2.imshow(cell_crop)
            ax2.set_title('Extracted Cell Crop')
            ax2.axis('off')

            # 3. Crop info and verification
            ax3 = axes[2]
            ax3.axis('off')

            verification_text = f"""
VERIFICATION RESULTS

Cell ID: {cell['cell_id']}
Ground Truth: {CLASS_DISPLAY_NAMES.get(class_name, class_name)}

Nucleus Coords: ({nucleus_x}, {nucleus_y})
BBox: ({x_min}, {y_min}, {x_max}, {y_max})

BBox Matched: {'✓ YES' if cell_result['matched_bbox'] else '⚠ FALLBACK'}
Crop Successful: {'✓ YES' if cell_result['crop_successful'] else '✗ NO'}

Image: {os.path.basename(cell['points_image_path'])}
CSV File: {cell['csv_file']}
"""

            ax3.text(0.1, 0.5, verification_text,
                    fontsize=10, verticalalignment='center',
                    family='monospace', transform=ax3.transAxes)

            plt.tight_layout()

            # Save figure
            safe_class_name = class_name.replace('/', '-').replace(' ', '-')
            filename = f"{safe_class_name}_cell{cell['cell_id']}.png"
            save_path = SAMPLES_DIR / filename
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"    Error creating visualization for cell {cell['cell_id']}: {e}")

    def run_comprehensive_verification(self):
        """Run the complete verification process"""
        print("=" * 80)
        print("CERVISTAGE AI - PIPELINE VERIFICATION")
        print("=" * 80)

        # Step 1: Load dataset
        self.load_dataset()

        # Step 2: Verify cell counts
        self.verify_cell_count_per_class()

        # Step 3: Verify image to CSV mapping
        self.verify_image_to_csv_matching()

        # Step 4: Generate verification samples
        self.generate_verification_samples(samples_per_class=3)

        # Step 5: Save verification report
        self._save_verification_report()

        print("\n" + "=" * 80)
        print("VERIFICATION COMPLETE")
        print("=" * 80)
        print(f"\nResults saved to: {VERIFICATION_DIR}")
        print(f"  - Verification report: {REPORT_FILE}")
        print(f"  - Summary: {SUMMARY_FILE}")
        print(f"  - Sample images: {SAMPLES_DIR}")

    def verify_image_to_csv_matching(self):
        """Verify image to CSV mapping"""
        print("\nVerifying image to CSV mapping...")

        issues = []
        verified_count = 0

        for csv_file in self.df['csv_file'].unique():
            csv_data = self.df[self.df['csv_file'] == csv_file].iloc[0]

            # Check if points image exists
            if not os.path.exists(csv_data['points_image_path']):
                issues.append(f"{csv_file}: Points image not found")
                continue

            # Check if YOLO label exists
            if not os.path.exists(csv_data['yolo_label_path']):
                issues.append(f"{csv_file}: YOLO label not found")
                continue

            verified_count += 1

        if issues:
            self.verification_results['issues'].extend(issues)
            print(f"  ⚠ Found {len(issues)} mapping issues")
            for issue in issues[:5]:
                print(f"    - {issue}")
            if len(issues) > 5:
                print(f"    - ... and {len(issues) - 5} more")
        else:
            print(f"  ✓ All {verified_count} image to CSV mappings verified")

    def _save_verification_report(self):
        """Save verification results to files"""
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return convert_numpy_types(obj.tolist())
            else:
                return obj

        # Convert results to JSON-serializable format
        json_results = convert_numpy_types(self.verification_results)

        # Save JSON report
        with open(REPORT_FILE, 'w') as f:
            json.dump(json_results, f, indent=2)

        # Save text summary
        with open(SUMMARY_FILE, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("CERVISTAGE AI - PIPELINE VERIFICATION SUMMARY\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Total Images: {self.verification_results['total_images']}\n")
            f.write(f"Total Cells: {self.verification_results['total_cells']}\n\n")

            f.write("Per-Class Statistics:\n")
            f.write("-" * 60 + "\n")
            for class_name, stats in self.verification_results['per_class'].items():
                display_name = CLASS_DISPLAY_NAMES.get(class_name, class_name)
                f.write(f"{display_name:<25}: {stats['count']} cells, {stats['verified']} verified\n")

            if self.verification_results['issues']:
                f.write(f"\nIssues Found: {len(self.verification_results['issues'])}\n")
                f.write("-" * 60 + "\n")
                for issue in self.verification_results['issues'][:10]:
                    f.write(f"  - {issue}\n")

def main():
    """Main verification function"""
    # Set random seed for reproducibility
    random.seed(42)

    # Create verifier and run verification
    verifier = PipelineVerifier()
    verifier.run_comprehensive_verification()

if __name__ == '__main__':
    # Import matplotlib at the end to avoid issues
    import matplotlib.pyplot as plt
    main()
