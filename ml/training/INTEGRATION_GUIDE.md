# Integration Guide: YOLO Training with Negative Samples

## Overview

This guide explains how to integrate the enhanced YOLO training with negative samples into your CerviStage AI application.

## What Has Been Created

### 1. Dataset Preparation
- **DATASET_REQUIREMENTS.md**: Instructions for downloading required negative datasets
- **prepare_yolo_negative_training.py**: Script to organize and prepare the dataset

### 2. Training Scripts
- **train_yolo_with_negatives.py**: Training script with transfer learning support

### 3. Enhanced Inference
- **enhanced_predictor.py**: Enhanced predictor with image type classification
- **enhanced_views.py**: Updated Django views for better UX

### 4. Backups Created
- `yolo_cervical_cells_before_negative_training.pt`: Backup of current model
- `cell_detector_backup/`: Full checkpoint backup

---

## Step-by-Step Integration

### Step 1: Download Required Datasets

**MANUAL ACTION REQUIRED**

Download these datasets to your local machine:

1. **BCCD Dataset** (Blood Cell Count and Detection)
   - Source: https://www.kaggle.com/datasets/orvile/bccd-blood-cell-count-and-detection-dataset
   - Extract to: `C:\Users\Preeti\Desktop\Haegl\CerviStageAI-folder\Datasets\BCCD\`

2. **Blood Cells Dataset** (Optional but recommended)
   - Source: https://www.kaggle.com/datasets/paultimothymooney/blood-cells
   - Extract to: `C:\Users\Preeti\Desktop\Haegl\CerviStageAI-folder\Datasets\BloodCells\`

**Quick Test Option**: For initial testing, you can download just BCCD (smallest, ~364 images).

### Step 2: Prepare the Dataset

```powershell
cd c:\Users\Preeti\CerviStage_AI
python ml\training\prepare_yolo_negative_training.py
```

This will:
- Scan your existing cervical cell dataset (positives)
- Scan downloaded blood cell datasets (negatives)
- Detect and remove duplicates
- Create train/val/test splits
- Generate `data.yaml` for YOLO training

**Output**: `c:\Users\Preeti\CerviStage_AI\ml\data\cell_detection_yolo_negative\`

### Step 3: Train the Enhanced Model

```powershell
cd c:\Users\Preeti\CerviStage_AI
python ml\training\train_yolo_with_negatives.py --quick_test
```

For full training:
```powershell
python ml\training\train_yolo_with_negatives.py --full_train
```

**New model will be saved as**: `ml/models/checkpoints/yolo_cervical_cells_v2_YYYYMMDD_HHMMSS.pt`

### Step 4: Update the Application to Use Enhanced Model

#### Option A: Update Configuration (Recommended)

Edit `ml/config.py`:
```python
# Change model path to new version
BEST_MODEL_PATH = BASE_DIR / 'ml' / 'models' / 'checkpoints' / 'yolo_cervical_cells_v2.pt'

# Or use versioned path
# BEST_MODEL_PATH = BASE_DIR / 'ml' / 'models' / 'checkpoints' / 'yolo_cervical_cells_v2_20250818_143000.pt'
```

#### Option B: Copy Over Existing Model

```powershell
Copy-Item "c:\Users\Preeti\CerviStage_AI\ml\models\checkpoints\yolo_cervical_cells_v2.pt" `
          -Destination "c:\Users\Preeti\CerviStage_AI\ml\models\checkpoints\cell_detector.pt" `
          -Force
```

### Step 5: Update Django Views (Optional but Recommended)

Replace the `index` function in `analysis/views.py`:

```python
# In analysis/views.py, replace:
# from ml.inference.predictor import get_predictor
# predictor = get_predictor()

# With:
from ml.inference.enhanced_predictor import get_enhanced_predictor
predictor = get_enhanced_predictor()

# And update the result handling to use analysis_info
```

Or import from enhanced_views:
```python
from analysis.enhanced_views import index_enhanced as index
```

### Step 6: Update Template for Enhanced Feedback

Add to `templates/analysis/index.html`:

```html
{% if analysis_info %}
<div class="alert alert-{{ analysis_info.color }} d-flex align-items-center" role="alert">
    <i class="bi bi-{{ analysis_info.icon }} fs-1 me-3"></i>
    <div>
        <h5 class="alert-heading">{{ analysis_info.title }}</h5>
        <p class="mb-0">{{ message }}</p>
    </div>
    <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
</div>
{% endif %}
```

---

## Testing the Integration

### Test Case 1: Pap-smear with Cervical Cells

**Expected**: Normal analysis with cell detections and classification

```powershell
python ml\training\test_enhanced_model.py --test-case pap_smear --image "path\to\pap\smear.jpg"
```

### Test Case 2: Blood Smear

**Expected**: "Blood smear detected" message, NO false detections

```powershell
python ml\training\test_enhanced_model.py --test-case blood_smear --image "path\to\blood\smear.jpg"
```

### Test Case 3: Other Microscopy

**Expected**: "Non-cervical microscopy" message, NO detections

### Test Case 4: Normal Photo

**Expected**: "Not a microscopy image" error

---

## Rollback Procedure

If you need to revert to the previous model:

```powershell
# Restore backup
Copy-Item "c:\Users\Preeti\CerviStage_AI\ml\models\yolo_cervical_cells_before_negative_training.pt" `
          -Destination "c:\Users\Preeti\CerviStage_AI\ml\models\checkpoints\cell_detector.pt" `
          -Force

# Or use full checkpoint backup
Copy-Item "c:\Users\Preeti\CerviStage_AI\ml\models\cell_detector_backup\*" `
          -Destination "c:\Users\Preeti\CerviStage_AI\ml\models\checkpoints\cell_detector\" `
          -Recurse -Force
```

---

## What Changed in the Model Behavior

### Before (Original Model):
- Detected circular objects in microscopy images
- Could false-detect blood cells as cervical cells
- Limited discrimination between sample types

### After (Enhanced Model):
- Trained with NEGATIVE samples (blood cells)
- Learns to NOT detect in blood smears
- Zero detections on microscopy → likely blood/other sample
- Better specificity for cervical cells only

### Key Insight:
**Negative images have NO annotations.** This teaches YOLO:
- "This is a microscopy image"
- "But it contains NO cervical cells"
- "Therefore: Don't detect anything"

---

## Troubleshooting

### Issue: "No negative images found"
**Solution**: Download datasets as per DATASET_REQUIREMENTS.md

### Issue: Training is very slow
**Solution**: Use `--quick_test` flag for initial testing, reduces epochs to 10

### Issue: Model still detects blood cells
**Solution**:
1. Check that negative images were properly included (no labels)
2. Increase training epochs
3. Lower confidence threshold in predictor

### Issue: Enhanced predictor import fails
**Solution**: Falls back to standard predictor automatically. Check:
```python
from ml.inference.enhanced_predictor import get_enhanced_predictor
```

---

## File Structure Summary

```
c:\Users\Preeti\CerviStage_AI\
├── ml/
│   ├── data/
│   │   ├── cell_detection_yolo/           # Original dataset
│   │   └── cell_detection_yolo_negative/   # NEW: Dataset with negatives
│   ├── inference/
│   │   ├── predictor.py                     # Original predictor
│   │   └── enhanced_predictor.py           # NEW: Enhanced predictor
│   ├── models/
│   │   ├── checkpoints/
│   │   │   ├── cell_detector.pt            # Current model
│   │   │   └── yolo_cervical_cells_v2*.pt  # NEW: Trained with negatives
│   │   └── yolo_cervical_cells_before_negative_training.pt  # Backup
│   └── training/
│       ├── prepare_yolo_negative_training.py  # NEW: Dataset prep
│       └── train_yolo_with_negatives.py       # NEW: Training script
└── analysis/
    ├── views.py                              # Original views
    └── enhanced_views.py                     # NEW: Enhanced views
```

---

## Next Steps After Integration

1. ✅ **Download Datasets** - Manual download required
2. ✅ **Prepare Dataset** - Run preparation script
3. ✅ **Train Model** - Run training script
4. ✅ **Update Config** - Point to new model
5. ✅ **Update Views** - Use enhanced predictor
6. ✅ **Test** - Verify all 4 test cases
7. **Monitor** - Watch for false positives/negatives in production
8. **Iterate** - Add more negative samples if needed

---

## Contact & Support

For issues or questions:
- Check logs: `c:\Users\Preeti\CerviStage_AI\ml\training\logs\`
- Review training metrics: `ml/models/checkpoints/cell_detector_v2_*/results.csv`
- Compare models using test scripts

---

## Performance Metrics to Monitor

After integration, monitor:
1. **False Positive Rate** on blood smears (should be < 5%)
2. **True Positive Rate** on cervical cells (should remain > 90%)
3. **User Feedback** on "blood smear" vs "cervical" classification

---

**Last Updated**: 2025-08-18
**Version**: 2.0 - Enhanced with Negative Sample Training
