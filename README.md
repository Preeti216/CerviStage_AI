# CerviStage AI

An AI-based cervical cytology screening prototype built with Django and PyTorch.

## ⚠️ Important Disclaimer

**This is a research/prototype system for demonstration purposes only. It is NOT intended for clinical diagnosis.** Always consult qualified healthcare professionals for cervical cancer screening and diagnosis.

## Project Overview

CerviStage AI analyzes cervical cytology (Pap smear) microscopy images using deep learning to classify individual cells according to the Bethesda system:

- **NILM / Negative** - Negative for intraepithelial lesion or malignancy
- **ASC-US** - Atypical squamous cells of undetermined significance
- **ASC-H** - Atypical squamous cells, cannot exclude HSIL
- **LSIL** - Low-grade squamous intraepithelial lesion
- **HSIL** - High-grade squamous intraepithelial lesion
- **SCC** - Squamous cell carcinoma

## Dataset

This project uses the **APC Cervical Cytology Dataset** containing:
- 425 microscopy images
- 3,579 annotated individual cells
- Cell-level Bethesda classifications
- YOLO format bounding box annotations

**Key Feature:** Each microscopy image contains multiple cells with different classifications, requiring cell-level analysis (not image-level).

## Project Structure

```
CerviStage_AI/
├── manage.py                      # Django management script
├── requirements.txt               # Python dependencies
├── cervistage/                    # Django project configuration
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── analysis/                      # Main Django app
│   ├── views.py                   # Analysis views
│   ├── urls.py
│   └── templates/
├── ml/                            # Machine learning pipeline
│   ├── config.py                  # Configuration settings
│   ├── dataset/                   # Dataset handling
│   │   ├── loader.py             # APC dataset loader
│   │   ├── preprocessor.py       # Cell extraction
│   │   └── splitter.py           # Train/val/test split
│   ├── models/                    # Model architectures
│   │   ├── cell_classifier.py    # EfficientNet-B3 classifier
│   │   └── ood_detector.py       # Out-of-distribution detection
│   ├── training/                  # Training pipeline
│   │   ├── train.py              # Main training script
│   │   ├── augment.py            # Data augmentation
│   │   └── metrics.py            # Evaluation metrics
│   └── inference/                 # Inference modules
│       └── predictor.py           # Production predictor
├── static/                        # Static files
├── templates/                     # HTML templates
└── models/                        # Saved model checkpoints
```

## Installation

### Prerequisites

- Python 3.8+
- pip

### Setup

1. **Clone the repository:**
```bash
cd CerviStage_AI
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Configure dataset path:**
   - Edit `ml/config.py` to set your APC dataset path
   - Or set environment variable: `CERVISTAGE_DATASET_PATH`

## Usage

### Training the Model

Train the model on the APC dataset:

```bash
python -m ml.training.train
```

Options:
- `--skip-crop`: Skip cell crop extraction (if already done)
- `--quick-test`: Quick test with limited data

The training pipeline:
1. Loads APC dataset with cell-level annotations
2. Splits data by image (prevents leakage)
3. Extracts individual cell crops using YOLO annotations
4. Trains EfficientNet-B3 classifier
5. Evaluates on test set
6. Saves best model to `ml/models/best_model.pth`

### Running the Web Application

1. **Run migrations:**
```bash
python manage.py migrate
```

2. **Start the development server:**
```bash
python manage.py runserver
```

3. **Open in browser:**
```
http://localhost:8000
```

### Using the API

Health check endpoint:
```bash
curl http://localhost:8000/health
```

## Model Architecture

- **Backbone:** EfficientNet-B3 (pre-trained on ImageNet)
- **Input:** 224×224 RGB cell crops
- **Output:** 6 Bethesda classes
- **Parameters:** ~10M trainable

### Training Configuration

- Batch size: 32
- Learning rate: 0.001 (with cosine annealing)
- Optimizer: AdamW
- Augmentation: Rotation, flip, color jitter
- Early stopping: 10 epochs patience

## ASC-H Handling

ASC-H (Atypical Squamous Cells, cannot exclude HSIL) is maintained as a separate category in accordance with Bethesda system guidelines. This ensures proper classification of cells that cannot definitively exclude high-grade lesions.

## Invalid Image Detection

The system uses advanced Out-of-Distribution (OOD) detection to reject invalid images:
- Mahalanobis distance in feature space
- Energy-based OOD scores
- Monte Carlo Dropout uncertainty

## Evaluation Metrics

The model is evaluated using:
- Overall accuracy
- Per-class precision, recall, F1
- Macro F1-score
- Confusion matrix

Example evaluation report is saved to `ml/logs/evaluation_report.txt`.

## Development vs Production

### Development Mode
- Django development server
- CPU-based inference
- Debug mode enabled

### Production Deployment
- Use production WSGI server (Gunicorn)
- GPU support when available
- ONNX export for faster inference
- Security settings enabled

## Limitations

1. **Prototype Only:** Not for clinical use
2. **Dataset Size:** Limited to APC dataset (3,579 cells)
3. **Cell Detection:** Uses simple blob detection (production should use trained detector)
4. **Class Imbalance:** Negative class dominates (58% of cells)
5. **Validation:** Requires medical professional validation

## Future Improvements

- [ ] Train dedicated cell detection model
- [ ] Increase dataset size
- [ ] Add explainability visualizations
- [ ] Implement batch processing
- [ ] Add user authentication
- [ ] Export to DICOM format
- [ ] Mobile app support

## Citation

If you use this project in research, please cite the APC dataset and this implementation.

## License

This project is for research and educational purposes.

## Contact

For questions or issues, please open an issue on the repository.

---

**Remember:** This is a prototype tool. Always rely on qualified healthcare professionals for medical diagnosis and treatment decisions.
