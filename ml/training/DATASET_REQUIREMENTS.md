# Dataset Requirements for YOLO Negative Training

## Status: MANUAL DOWNLOAD REQUIRED

Due to limited environment (no git/kaggle CLI access), you need to manually download the following datasets:

---

## Required Datasets (Download Manually)

### 1. BCCD Blood Cell Count and Detection Dataset
**Source:** https://www.kaggle.com/datasets/orvile/bccd-blood-cell-count-and-detection-dataset

**What to download:** 
- Download the ZIP file from Kaggle
- Extract to: `C:\Users\Preeti\Desktop\Haegl\CerviStageAI-folder\Datasets\BCCD\`

**Expected structure after extraction:**
```
C:\Users\Preeti\Desktop\Haegl\CerviStageAI-folder\Datasets\BCCD\
├── BCCD\
│   ├── Annotations\
│   ├── JPEGImages\
│   └── (other files)
```

### 2. Blood Cell Images Dataset
**Source:** https://www.kaggle.com/datasets/paultimothymooney/blood-cells

**What to download:**
- Download the ZIP file from Kaggle  
- Extract to: `C:\Users\Preeti\Desktop\Haegl\CerviStageAI-folder\Datasets\BloodCells\`

**Expected structure after extraction:**
```
C:\Users\Preeti\Desktop\Haegl\CerviStageAI-folder\Datasets\BloodCells\
├── dataset2-master\
│   ├── dataset2-master\
│   │   ├── images\
│   │   │   ├── TEST\
│   │   │   │   ├── EOSINOPHIL\
│   │   │   │   ├── LYMPHOCYTE\
│   │   │   │   ├── MONOCYTE\
│   │   │   │   └── NEUTROPHIL\
│   │   │   └── TRAIN\
│   │   │       └── (same subdirs)
```

### 3. Chula-RBC-12 Dataset (Optional)
**Source:** https://github.com/Chula-PIC-Lab/Chula-RBC-12-Dataset

**Download instructions:**
1. Visit the GitHub repository
2. Download "RBC_dataset.zip" from the repository
3. Extract to: `C:\Users\Preeti\Desktop\Haegl\CerviStageAI-folder\Datasets\ChulaRBC\`

---

## How These Datasets Will Be Used

**IMPORTANT:** These datasets will be used as NEGATIVE examples. This means:

1. **Blood cell images will NOT be labeled** - They will be added as microscopy images without any YOLO annotations
2. This teaches YOLO to recognize: "This is a microscopy image, but it doesn't contain cervical cells"
3. No bounding boxes will be created for blood cells
4. Blood cells should result in: NO CERVICAL CELLS DETECTED

---

## Alternative: Quick Test with Minimal Data

For initial testing, you can start with just 20-30 blood cell images:

1. Download BCCD dataset (smallest)
2. Extract just the `JPEGImages` folder
3. Place in: `C:\Users\Preeti\Desktop\Haegl\CerviStageAI-folder\Datasets\BCCD\JPEGImages\`
4. Run the preparation script with `--quick_test` flag

---

## After Download

Once datasets are downloaded, run:

```bash
cd c:\Users\Preeti\CerviStage_AI
python ml/training/prepare_yolo_negative_training.py
```

This script will:
- Scan for downloaded datasets
- Organize images appropriately
- Create proper train/val/test splits
- Generate the updated data.yaml
- Verify data integrity

---

## Verification

The script will report:
- ✓ Number of cervical cell images (positives)
- ✓ Number of blood cell images (negatives)  
- ✓ Train/val/test split sizes
- ✗ Any missing datasets or corrupted files

---

## Quick Reference

| Dataset | Min Images | Use | Target Location |
|---------|------------|-----|-----------------|
| BCCD | 364 | Negative microscopy | `Datasets\BCCD\` |
| BloodCells | 12,500 | Negative microscopy | `Datasets\BloodCells\` |
| ChulaRBC | 738 | Negative microscopy | `Datasets\ChulaRBC\` |
| APCData | 425 | Positive cervical cells | Already exists |

---

**Note:** The Pap-smear dataset (APCData) already exists and will be preserved.
