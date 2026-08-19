# Quick Start Guide - YOLO Training with Negative Samples

## 🚀 Ready to Train!

All preparation is complete. Here's exactly what to do:

---

## Step 1: Train the Model (10-15 minutes for quick test)

```powershell
cd c:\Users\Preeti\CerviStage_AI
py ml\training\train_yolo_with_validation.py --quick_test
```

**What this does:**
- Loads your existing model (transfer learning)
- Trains for 10 epochs on combined dataset (630 images)
- Validates on positive Pap-smear images
- Validates on negative blood images
- Finds optimal confidence threshold
- Reports all metrics

**Expected output:**
```
✅ TRAINING COMPLETE
Positive set: mAP50, precision, recall
Negative set: Zero-detection rate (target: 100%)
Optimal threshold: [0.25 - 0.50]
```

---

## Step 2: Review Training Results

The script will display:

**POSITIVE SET (Pap-smear):**
```
Images tested: 43
mAP50: 0.xxxx
Precision: 0.xxxx
Recall: 0.xxxx
```

**NEGATIVE SET (Blood):**
```
Total images: 31
Images with ZERO detections: XX/31 (XX%)
Images with false detections: XX/31 (XX%)
```

**If negative zero-detection is < 80%:**
- Consider full training: `--full_train --epochs 100`
- Or add more negative samples from BCCD dataset (364 images available)

---

## Step 3: Test All 7 Scenarios

```powershell
py ml\training\test_all_scenarios.py
```

**Tests:**
1. ✅ Valid Pap-smear → cells detected → classification
2. ✅ Normal/NILM → cells detected → classification
3. ✅ Abnormal → cells detected → classification
4. ❌ Blood smear → 0 cells → INVALID IMAGE
5. ❌ Blood cells → 0 cells → INVALID IMAGE
6. ❌ Other microscopy → 0 cells → INVALID IMAGE
7. ❌ Unrelated image → 0 cells → INVALID IMAGE

---

## Step 4: Update Django to Use Enhanced Predictor

**Option A: Quick (recommended for testing)**

Replace in `analysis/views.py`:
```python
# Find this line:
from ml.inference.predictor import get_predictor

# Replace with:
from ml.inference.enhanced_predictor import get_enhanced_predictor

# And this:
predictor = get_predictor()

# With:
predictor = get_enhanced_predictor()
```

**Option B: Import updated views**

Add to `analysis/views.py`:
```python
from analysis.updated_views import index_with_validity_gate as index
```

---

## Step 5: Update Model Path in Config

After training, update `ml/config.py`:
```python
# Find:
BEST_MODEL_PATH = MODELS_DIR / 'best_model.pth'

# Replace with:
BEST_MODEL_PATH = BASE_DIR / 'ml' / 'models' / 'checkpoints' / 'yolo_cervical_cells_v2.pt'
```

---

## 📊 What to Expect

### Blood Smear Test (Critical):

**Before Training:**
```
Blood smear → May detect blood cells → False LSIL/HSIL classification ❌
```

**After Training:**
```
Blood smear → 0 detections → INVALID IMAGE → No classification ✅
```

### Valid Pap Smear:

**Before and After:**
```
Pap smear → Detects cervical cells → Bethesda classification ✅
```

---

## 🔧 If Results Are Not Perfect

**Problem: False positives on blood images**

**Solutions:**
1. **Lower confidence threshold** (in config.py):
   ```python
   YOLO_DETECTION_CONFIDENCE_THRESHOLD = 0.30  # Increase from 0.25
   ```

2. **Train longer:**
   ```powershell
   py ml\training\train_yolo_with_validation.py --full_train --epochs 100
   ```

3. **Add more negative samples** (364 BCCD images available)

---

## 📁 Important Files

**Training & Testing:**
- `ml/training/train_yolo_with_validation.py` - Main training script
- `ml/training/test_all_scenarios.py` - Comprehensive testing
- `ml/training/FINAL_SUMMARY.md` - Complete answers to all questions

**Inference:**
- `ml/inference/enhanced_predictor.py` - Enhanced predictor with validity gate
- `analysis/updated_views.py` - Updated Django views

**Configuration:**
- `ml/config.py` - Updated with new thresholds

**Datasets:**
- `ml/data/cell_detection_yolo_negative/` - Combined dataset (630 images)
- `Datasets/invalid/` - Negative images (205 images)

---

## ⏱️ Time Estimates

- Quick test training: ~10-15 minutes
- Full training: ~30-60 minutes
- Testing all scenarios: ~2 minutes

---

## 🎯 Success Criteria

**Training is successful if:**
1. ✅ Positive set: Precision > 0.80, Recall > 0.80
2. ✅ Negative set: Zero-detection rate > 95%
3. ✅ Blood smears: Return INVALID IMAGE (0 cells)
4. ✅ Pap smears: Return classification (cells detected)

---

## 🆘 Troubleshooting

**"No module 'ultralytics'"**
```powershell
pip install ultralytics
```

**"CUDA out of memory"**
```powershell
py ml\training\train_yolo_with_validation.py --quick_test --batch_size 8
```

**"Model not found"**
```powershell
# Check model exists:
Test-Path ml\models\checkpoints\cell_detector.pt
```

---

## 📞 Need Help?

Check logs:
```
ml/models/checkpoints/cell_detector_v2_*/results.csv
ml/training/test_results/*.json
```

---

**Ready to start training? Run Step 1 command above!** 🚀
