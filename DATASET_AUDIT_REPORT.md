# CerviStage AI - Dataset Audit Report

## Executive Summary

After comprehensive inspection of the APC dataset, I found **ONE CRITICAL BUG** causing the model's poor performance. The dataset structure and labels are correct, but the training pipeline has a fatal flaw.

---

## Dataset Structure Verification ✅

### Directory Structure
- **CSV Labels (Ground Truth)**: 425 files found
- **JSON Annotations**: 420 files found
- **Images (Points format)**: 425 files found
- **YOLO Labels**: 425 files found
- **YOLO Images**: 425 files found

### Class Distribution (Cell-Level)
| Class | Count | Percentage |
|-------|-------|------------|
| NILM (Negative) | 2,076 | 58.0% |
| LSIL | 444 | 12.4% |
| HSIL | 419 | 11.7% |
| ASC-US | 336 | 9.4% |
| ASC-H | 178 | 5.0% |
| SCC | 126 | 3.5% |
| **TOTAL** | **3,579** | **100%** |

### Dataset Statistics
- **Total Images**: 425
- **Total Cells**: 3,579
- **Average Cells/Image**: 8.4
- **Multi-class Images**: 383 (90% of images contain multiple cell types)

---

## ✅ NO ISSUES FOUND IN:

1. **Dataset Loading**: CSV files are correctly matched to images using base ID (e.g., "0001")
2. **Label Normalization**: Class names correctly normalized (Negative → NILM, ASCUS → ASC-US, etc.)
3. **Coordinate Mapping**: Nucleus coordinates are present and valid for all cells
4. **File Paths**: All image and label file paths are valid and accessible
5. **Class Balance**: Reasonable class distribution (no extreme imbalance)

---

## 🚨 CRITICAL BUG FOUND

### Bug: Incorrect Bounding Box Matching in Training

**Location**: `ml/dataset/preprocessor.py`, lines 245-246

**Current Code (WRONG)**:
```python
# Use first YOLO bbox (could match by cell_id if available)
center_x, center_y, width, height, _ = bboxes[0]
```

**Problem**: When processing multiple cells from the same image, the code uses `bboxes[0]` (the first bounding box) for ALL cells instead of matching each cell to its corresponding bounding box.

**Impact**: This causes the model to be trained on INCORRECT cell crops. For example:
- Image 0004 has 5 cells: 1 NILM + 4 ASC-H
- The YOLO file has 5 bboxes in matching order
- But the training code uses bbox[0] (NILM cell) for ALL 5 training samples
- The model learns from wrong crops, leading to poor predictions

### Evidence from Image 0004:

**CSV (Ground Truth)**:
```
cell_id, bethesda_system, nucleus_x, nucleus_y
11538, Negative, 254, 22
11539, ASC-H, 879, 770
11540, ASC-H, 836, 868
11541, ASC-H, 903, 863
11542, ASC-H, 989, 849
```

**YOLO Labels (corresponding bboxes)**:
```
class_id, center_x, center_y, width, height
0 (NILM), 0.132..., 0.072..., ...  ← Cell 11538
2 (ASC-H), 0.435..., 0.498..., ...  ← Cell 11539
2 (ASC-H), 0.483..., 0.550..., ...  ← Cell 11540
2 (ASC-H), 0.441..., 0.562..., ...  ← Cell 11541
2 (ASC-H), 0.411..., 0.565..., ...  ← Cell 11542
```

**Current Behavior**: All 5 cells get the crop from bbox[0] (the NILM cell at coordinates 254, 22)

---

## YOLO Class ID Mapping

The YOLO labels use 0-indexed class IDs:
- `0` = NILM
- `1` = ASC-US
- `2` = ASC-H
- `3` = LSIL
- `4` = HSIL
- `5` = SCC

This matches the model's output classes, so the class mapping is correct.

---

## Required Fix

The `CellCropsDataset.__getitem__` method needs to match each cell to its corresponding YOLO bounding box by INDEX, not always use `bboxes[0]`.

**Correct Logic**:
1. Find the index of the current cell within its image's group
2. Use that same index to select the corresponding YOLO bounding box
3. If the index exceeds the number of bboxes, fall back to nucleus-based cropping

---

## Additional Findings

### Multi-Class Images
383 out of 425 images (90%) contain cells of multiple Bethesda classes. This is expected and correct for cervical cytology samples.

### Sample Records (First 5 Cells)
```
CSV File  | Image Filename          | Cell ID | Class   | Coordinates
----------|------------------------|---------|---------|-------------
0001.csv  | 192fdf242a51220e.png   | 11535   | NILM    | (786, 338)
0001.csv  | 192fdf242a51220e.png   | 11536   | NILM    | (1818, 103)
0001.csv  | 192fdf242a51220e.png   | 11537   | NILM    | (2007, 1007)
0004.csv  | 0258cee5bf0fa3be.png   | 11538   | NILM    | (254, 22)
0004.csv  | 0258cee5bf0fa3be.png   | 11539   | ASC-H   | (879, 770)
```

---

## Recommendations

1. **URGENT**: Fix the bbox matching bug in `ml/dataset/preprocessor.py`
2. **URGENT**: Retrain the model with the corrected training pipeline
3. **Verify**: After fixing, test that each cell gets its correct crop
4. **Monitor**: Check that training loss decreases and validation accuracy improves

---

## Conclusion

The dataset is well-structured and correctly labeled. The poor model performance is NOT due to data quality issues but rather a **critical bug in the training pipeline** that uses incorrect bounding boxes for cell crops. Fixing this bug should significantly improve model performance.

**Status**: Dataset ✅ | Training Pipeline ❌ (Critical Bug Found)
