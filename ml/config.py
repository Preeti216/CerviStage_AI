"""
CerviStage AI - Configuration
Dataset paths, model configurations, and training parameters
"""

import os
from pathlib import Path

# =============================================================================
# DATASET CONFIGURATION
# =============================================================================

# Primary dataset path
APC_DATASET_PATH = r"C:\Users\Preeti\Desktop\Haegl\CerviStageAI-folder\APCData cervical cytology cells\APCData cervical cytology cells"
DATASET_PATH = os.environ.get('CERVISTAGE_DATASET_PATH', APC_DATASET_PATH)

# Dataset subdirectories
POINTS_DIR = os.path.join(DATASET_PATH, 'APCData_points')
YOLO_DIR = os.path.join(DATASET_PATH, 'APCData_YOLO')

# Points dataset paths
POINTS_IMAGES_DIR = os.path.join(POINTS_DIR, 'images')
POINTS_LABELS_DIR = os.path.join(POINTS_DIR, 'labels')
POINTS_CSV_DIR = os.path.join(POINTS_LABELS_DIR, 'csv')

# YOLO dataset paths
YOLO_IMAGES_DIR = os.path.join(YOLO_DIR, 'images')
YOLO_LABELS_DIR = os.path.join(YOLO_DIR, 'labels')
YOLO_CLASSES_FILE = os.path.join(YOLO_DIR, 'classes.txt')

# =============================================================================
# BETHESDA CLASS CONFIGURATION
# =============================================================================

# Six Bethesda system classes (using NIH/Bethesda standard nomenclature)
BETHESDA_CLASSES = ['NILM', 'ASC-US', 'ASC-H', 'LSIL', 'HSIL', 'SCC']
NUM_CLASSES = len(BETHESDA_CLASSES)

# Class mappings
CLASS_TO_ID = {name: i for i, name in enumerate(BETHESDA_CLASSES)}
ID_TO_CLASS = {i: name for i, name in enumerate(BETHESDA_CLASSES)}

# Class display names for UI (using full Bethesda system terminology)
CLASS_DISPLAY_NAMES = {
    'NILM': 'NILM / Negative',
    'ASC-US': 'ASC-US',
    'ASC-H': 'ASC-H',
    'LSIL': 'LSIL',
    'HSIL': 'HSIL',
    'SCC': 'SCC'
}

# Class name normalization mapping (for CSV to YOLO consistency)
CLASS_NAME_NORMALIZATION = {
    'Negative': 'NILM',
    'ASCUS': 'ASC-US',
    'ASCH': 'ASC-H',
    # YOLO classes already use standard names
}

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# Model architecture
MODEL_TYPE = 'efficientnet_b3'
BACKBONE = 'efficientnet_b3'
DROPOUT_RATE = 0.3

# Image processing
IMAGE_SIZE = 224  # EfficientNet default input size
CROP_SIZE = 224   # Cell crop size for training
CELL_PADDING = 10 # Padding around detected cells

# Normalization (ImageNet statistics - used for pretrained models)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# =============================================================================
# TRAINING CONFIGURATION
# =============================================================================

# Data split (by image ID to prevent leakage)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# Training hyperparameters
BATCH_SIZE = 32
NUM_WORKERS = 4
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
MOMENTUM = 0.9

# Training schedule
EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10
GRADIENT_CLIP_NORM = 1.0

# Learning rate scheduling
USE_LR_SCHEDULER = True
LR_SCHEDULER_TYPE = 'cosine'  # 'cosine', 'step', 'plateau'
LR_STEP_SIZE = 10
LR_GAMMA = 0.1
MIN_LR = 1e-6

# =============================================================================
# DATA AUGMENTATION
# =============================================================================

# Training augmentation parameters
TRAIN_ROTATION = 15
TRAIN_HORIZONTAL_FLIP = True
TRAIN_VERTICAL_FLIP = True
TRAIN_BRIGHTNESS = 0.2
TRAIN_CONTRAST = 0.2
TRAIN_SATURATION = 0.1

# =============================================================================
# OUTPUT CONFIGURATION
# =============================================================================

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
ML_ROOT = PROJECT_ROOT / 'ml'

# Model checkpoints
MODELS_DIR = ML_ROOT / 'models'
CHECKPOINTS_DIR = MODELS_DIR / 'checkpoints'
BEST_MODEL_PATH = MODELS_DIR / 'best_model.pth'
FINAL_MODEL_PATH = MODELS_DIR / 'final_model.pth'
IMAGE_VALIDATOR_PATH = MODELS_DIR / 'image_validator.pth'

# Processed data
PROCESSED_DATA_DIR = ML_ROOT / 'processed_data'
TRAIN_CROPS_DIR = PROCESSED_DATA_DIR / 'train_crops'
VAL_CROPS_DIR = PROCESSED_DATA_DIR / 'val_crops'
TEST_CROPS_DIR = PROCESSED_DATA_DIR / 'test_crops'

# Logs and metrics
LOGS_DIR = ML_ROOT / 'logs'
TRAINING_LOG_FILE = LOGS_DIR / 'training.log'
EVALUATION_REPORT_FILE = LOGS_DIR / 'evaluation_report.txt'

# =============================================================================
# INFERENCE CONFIGURATION
# =============================================================================

# Inference settings
INFERENCE_BATCH_SIZE = 16
CONFIDENCE_THRESHOLD = 0.5  # Classification confidence threshold

# YOLO Detection confidence threshold
# Cells detected with confidence below this threshold are ignored
YOLO_DETECTION_CONFIDENCE_THRESHOLD = 0.25  # Default YOLO threshold

# Minimum number of confident detections required for image to be valid
# If fewer than this many cells are confidently detected, image is INVALID
MIN_CELLS_REQUIRED = 1

# Invalid image detection
IMAGE_VALIDATOR_THRESHOLD = 0.5

# =============================================================================
# OOD DETECTION CONFIGURATION
# =============================================================================
OOD_THRESHOLD = 0.5
MAHALANOBIS_WEIGHT = 0.4
ENERGY_WEIGHT = 0.4
MC_DROPOUT_WEIGHT = 0.2

# =============================================================================
# DJANGO CONFIGURATION
# =============================================================================

# Media settings
MAX_UPLOAD_SIZE_MB = 10
ALLOWED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================

def validate_dataset_paths():
    """Validate that all required dataset paths exist."""
    required_paths = [
        POINTS_IMAGES_DIR,
        POINTS_CSV_DIR,
        YOLO_IMAGES_DIR,
        YOLO_LABELS_DIR
    ]

    missing = []
    for path in required_paths:
        if not os.path.exists(path):
            missing.append(path)

    if missing:
        raise FileNotFoundError(f"Missing dataset paths: {missing}")

    return True


def create_output_directories():
    """Create necessary output directories if they don't exist."""
    directories = [
        CHECKPOINTS_DIR,
        PROCESSED_DATA_DIR,
        TRAIN_CROPS_DIR,
        VAL_CROPS_DIR,
        TEST_CROPS_DIR,
        LOGS_DIR
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    return True


def normalize_class_name(name: str) -> str:
    """
    Normalize class names to Bethesda standard.

    Args:
        name: Raw class name from dataset

    Returns:
        Normalized class name
    """
    # Strip whitespace
    name = name.strip()

    # Apply normalization mapping
    if name in CLASS_NAME_NORMALIZATION:
        return CLASS_NAME_NORMALIZATION[name]

    # Return as-is if already standard
    return name


if __name__ == '__main__':
    # Validate and create directories
    print("CerviStage AI Configuration")
    print(f"Dataset Path: {DATASET_PATH}")
    print(f"Bethesda Classes: {BETHESDA_CLASSES}")
    print(f"Model Architecture: {MODEL_TYPE}")
    print(f"Training Epochs: {EPOCHS}")

    try:
        validate_dataset_paths()
        print("✓ Dataset paths validated")
        create_output_directories()
        print("✓ Output directories created")
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
