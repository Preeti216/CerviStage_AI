"""
Enhanced Cervical Cell Predictor with Validity Gate

This enhanced predictor implements a proper validity gate:
- Checks if cervical cells are confidently detected by YOLO
- Returns INVALID IMAGE if no confident detections
- Only sends valid crops to Bethesda classifier
- Prevents false classifications on blood/non-cervical images

Key improvement: For negative images (blood smears), YOLO should produce 0 detections,
which triggers immediate INVALID IMAGE response without running the classifier.
"""

import os
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import logging
import traceback
from PIL import Image
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml.models.cell_classifier import CervicalCellClassifier
from ml.models.cell_detector import CellDetector, YOLO_AVAILABLE
from ml.models.image_validator import ImageValidator
from ml.config import (
    BETHESDA_CLASSES, NUM_CLASSES, CROP_SIZE, CELL_PADDING,
    CONFIDENCE_THRESHOLD, YOLO_DETECTION_CONFIDENCE_THRESHOLD, MIN_CELLS_REQUIRED,
    CLASS_DISPLAY_NAMES, BEST_MODEL_PATH, IMAGE_VALIDATOR_PATH, IMAGE_VALIDATOR_THRESHOLD
)
from ml.training.augment import get_inference_transform

# Configure logging
logger = logging.getLogger(__name__)

# Transform for preprocessing
transform = get_inference_transform()


class EnhancedCervicalCellPredictor:
    """
    Enhanced cervical cell predictor with proper validity gate.

    Key features:
    - Validates that cervical cells are confidently detected
    - Returns INVALID IMAGE for negative/blood samples
    - Only classifies valid cervical cell crops
    - Prevents false positives on non-cervical images
    """

    def __init__(
        self,
        model_path: str = None,
        validator_path: str = None,
        device: str = None,
        use_yolo_detection: bool = True,
        detection_confidence_threshold: float = YOLO_DETECTION_CONFIDENCE_THRESHOLD,
        min_cells_required: int = MIN_CELLS_REQUIRED
    ):
        """
        Initialize enhanced predictor.

        Args:
            model_path: Path to trained classification model
            validator_path: Path to image validator (optional)
            device: torch device ('cuda' or 'cpu')
            use_yolo_detection: Use YOLO for cell detection
            detection_confidence_threshold: Minimum confidence for valid detection
            min_cells_required: Minimum confident detections for valid image
        """
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.detection_confidence_threshold = detection_confidence_threshold
        self.min_cells_required = min_cells_required

        logger.info(f"Initializing enhanced predictor on device: {self.device}")
        logger.info(f"Detection confidence threshold: {self.detection_confidence_threshold}")
        logger.info(f"Minimum cells required: {self.min_cells_required}")

        # Load cell classifier model
        if model_path is None:
            model_path = str(BEST_MODEL_PATH)

        logger.info(f"Loading cell classifier from: {model_path}")
        logger.info(f"Model file exists: {os.path.exists(model_path)}")

        self.model = self._load_model(model_path)
        self.model.to(self.device)
        self.model.eval()

        logger.info("✓ Cell classifier loaded successfully")

        # Load cell detector
        self.cell_detector = None
        self.use_yolo_detection = use_yolo_detection and YOLO_AVAILABLE

        if self.use_yolo_detection:
            try:
                logger.info("Loading YOLO cell detector...")
                self.cell_detector = CellDetector(device=str(self.device))
                logger.info("✓ YOLO cell detector loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load YOLO detector: {e}")
                logger.warning("Falling back to blob detection")
                self.use_yolo_detection = False

        if not self.use_yolo_detection:
            logger.info("Using blob detection fallback")

        # Load image validator (optional)
        self.validator = None
        if validator_path and os.path.exists(validator_path):
            logger.info(f"Loading image validator from: {validator_path}")
            try:
                self.validator = self._load_validator(validator_path)
                self.validator.to(self.device)
                self.validator.eval()
                logger.info("✓ Image validator loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load validator: {e}")
                self.validator = None

        logger.info("✓ Enhanced predictor initialized successfully")

    def _load_model(self, model_path: str) -> CervicalCellClassifier:
        """Load trained cell classifier from checkpoint."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        try:
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

            # Create model
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                num_classes = checkpoint.get('config', {}).get('num_classes', NUM_CLASSES)
            else:
                state_dict = checkpoint
                num_classes = NUM_CLASSES

            model = CervicalCellClassifier(num_classes=num_classes)
            model.load_state_dict(state_dict, strict=True)

            val_f1 = checkpoint.get('val_f1', 'N/A')
            logger.info(f"Model loaded (Val F1: {val_f1})")

            return model

        except Exception as e:
            logger.error(f"Failed to load model: {e}\n{traceback.format_exc()}")
            raise

    def _load_validator(self, validator_path: str) -> ImageValidator:
        """Load image validator from checkpoint."""
        try:
            checkpoint = torch.load(validator_path, map_location='cpu', weights_only=False)

            # Create validator
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint

            validator = ImageValidator()
            validator.load_state_dict(state_dict, strict=True)

            val_acc = checkpoint.get('val_acc', 'N/A')
            logger.info(f"Validator loaded (Val Acc: {val_acc})")

            return validator

        except Exception as e:
            logger.error(f"Failed to load validator: {e}")
            raise

    def _is_valid_image(self, image_path: str) -> Tuple[bool, Optional[str]]:
        """
        Validate image format and basic properties.

        Returns:
            (is_valid, error_message)
        """
        if not os.path.exists(image_path):
            return False, "Image file not found"

        # Check file extension
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        file_ext = os.path.splitext(image_path)[1].lower()

        if file_ext not in valid_extensions:
            return False, f"Invalid file type: {file_ext}. Allowed: {valid_extensions}"

        # Check file size (max 10MB)
        file_size = os.path.getsize(image_path)
        max_size = 10 * 1024 * 1024  # 10MB

        if file_size > max_size:
            return False, f"File too large: {file_size / 1024 / 1024:.2f}MB (max: 10MB)"

        # Check minimum file size (1KB)
        if file_size < 1024:
            return False, f"File too small: {file_size} bytes (min: 1KB)"

        # Try to load with OpenCV
        try:
            image = cv2.imread(image_path)
            if image is None:
                return False, "Could not read image file (may be corrupted)"

            # Check image dimensions
            height, width = image.shape[:2]
            if width < 50 or height < 50:
                return False, f"Image too small: {width}x{height} (min: 50x50)"

            if width > 4096 or height > 4096:
                return False, f"Image too large: {width}x{height} (max: 4096x4096)"

        except Exception as e:
            return False, f"Error loading image: {str(e)}"

        # Optional: Run image validator if available
        if self.validator is not None:
            try:
                from torchvision import transforms
                transform_validator = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                ])

                img_pil = Image.open(image_path).convert('RGB')
                input_tensor = transform_validator(img_pil).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    prob = self.validator.predict_proba(input_tensor).item()

                logger.info(f"Validator probability: {prob:.4f}")

                if prob < IMAGE_VALIDATOR_THRESHOLD:
                    return False, "Image does not appear to be a valid cervical cytology sample"

            except Exception as e:
                logger.warning(f"Validator prediction failed: {e}")
                # Continue without validator - rely on YOLO detection

        return True, None

    def _detect_cells(self, image_path: str) -> Tuple[List[Dict], int]:
        """
        Detect cells in microscopy image with confidence filtering.

        Returns:
            (confident_detections, total_detections)
        """
        logger.debug(f"Starting cell detection for: {image_path}")

        # Use YOLO detection if available
        if self.use_yolo_detection and self.cell_detector is not None:
            return self._detect_cells_yolo(image_path)

        # Fallback to blob detection
        logger.debug("Using blob detection fallback")
        return self._detect_cells_blob(image_path)

    def _detect_cells_yolo(self, image_path: str) -> Tuple[List[Dict], int]:
        """
        Detect cells using YOLO with confidence filtering.

        Returns:
            (confident_detections, total_detections_before_filtering)
        """
        logger.debug(f"Starting YOLO cell detection for: {image_path}")

        try:
            # Use YOLO detector
            all_detected_cells = self.cell_detector.detect(image_path)

            logger.debug(f"YOLO detected {len(all_detected_cells)} total cells (before filtering)")

            # Filter by detection confidence threshold
            confident_cells = []
            low_confidence_count = 0

            for cell_data in all_detected_cells:
                detection_conf = cell_data.get('confidence', 1.0)

                if detection_conf >= self.detection_confidence_threshold:
                    confident_cells.append({
                        'bbox': cell_data['bbox'],
                        'center': cell_data['center'],
                        'confidence': detection_conf,
                        'size': (
                            cell_data['bbox'][2] - cell_data['bbox'][0],
                            cell_data['bbox'][3] - cell_data['bbox'][1]
                        )
                    })
                else:
                    low_confidence_count += 1

            logger.info(f"YOLO detection: {len(confident_cells)} confident, {low_confidence_count} low-confidence filtered out")

            return confident_cells, len(all_detected_cells)

        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
            logger.info("Falling back to blob detection")
            return self._detect_cells_blob(image_path)

    def _detect_cells_blob(self, image_path: str) -> Tuple[List[Dict], int]:
        """
        Detect cells using contour-based blob detection (fallback).

        Returns:
            (detections, total_count)
        """
        logger.debug(f"Starting blob detection for: {image_path}")

        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        logger.debug(f"Image loaded for detection. Shape: {image.shape}")

        # Simple blob detection (fallback)
        # This is less accurate than YOLO but provides a fallback
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Find contours
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            # Filter by area (cell-like size)
            if 500 < area < 50000:
                x, y, w, h = cv2.boundingRect(contour)
                detections.append({
                    'bbox': (x, y, x + w, y + h),
                    'center': (x + w // 2, y + h // 2),
                    'confidence': 1.0,  # Blob detection has no confidence
                    'size': (w, h)
                })

        logger.info(f"Blob detection: {len(detections)} cells detected")

        return detections, len(detections)

    def _extract_cell_crop(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> Image.Image:
        """Extract cell crop from image."""
        x_min, y_min, x_max, y_max = bbox

        # Extract crop
        crop = image[y_min:y_max, x_min:x_max]

        # Convert to PIL
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(crop_rgb)

        return pil_image

    def _classify_cell(self, cell_image: Image.Image) -> Tuple[str, float]:
        """
        Classify a single cell image.

        Returns:
            (class_name, confidence) tuple
        """
        # Preprocess
        input_tensor = transform(cell_image).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = F.softmax(logits, dim=1)
            confidence, pred_class = torch.max(probs, dim=1)

        class_name = BETHESDA_CLASSES[pred_class.item()]
        confidence_score = confidence.item()

        return class_name, confidence_score

    def _compute_distribution(self, cells: List[Dict]) -> Dict:
        """Compute class distribution from classified cells."""
        distribution = {class_name: 0 for class_name in BETHESDA_CLASSES}

        for cell in cells:
            class_name = cell['class']
            distribution[class_name] = distribution.get(class_name, 0) + 1

        # Remove empty classes
        return {k: v for k, v in distribution.items() if v > 0}

    def analyze(self, image_path: str) -> Dict:
        """
        Main analysis function with proper validity gate.

        Flow:
        1. Validate image format and basic properties
        2. Detect cells with confidence filtering
        3. VALIDITY GATE: Check if enough confident detections
           - If NO → INVALID IMAGE (don't run classifier)
           - If YES → Proceed to classification
        4. Classify each valid cell
        5. Return results

        For negative images (blood smears), YOLO should produce 0 confident detections,
        which triggers the INVALID IMAGE response.

        Args:
            image_path: Path to uploaded microscopy image

        Returns:
            Dictionary with analysis results
        """
        try:
            logger.info(f"{'='*60}")
            logger.info(f"Starting enhanced analysis: {image_path}")
            logger.info(f"Image exists: {os.path.exists(image_path)}")
            logger.info(f"{'='*60}")

            # Step 1: Validate image format and basic properties
            is_valid, error_msg = self._is_valid_image(image_path)
            if not is_valid:
                logger.warning(f"Image validation failed: {error_msg}")
                return {
                    'is_valid': False,
                    'error': 'INVALID_IMAGE',
                    'message': error_msg or 'The uploaded image is not a valid image.'
                }
            logger.info("✓ Image validation passed")

            # Step 2: Detect cells with confidence filtering
            logger.info("Starting cell detection with confidence filtering...")
            confident_cells, total_detections = self._detect_cells(image_path)
            logger.info(f"Detection results: {len(confident_cells)} confident detections (threshold: {self.detection_confidence_threshold})")

            # Step 3: VALIDITY GATE - Check if enough confident detections
            num_confident_detections = len(confident_cells)

            if num_confident_detections < self.min_cells_required:
                logger.warning(f"❌ VALIDITY GATE FAILED: Only {num_confident_detections} confident detections (required: {self.min_cells_required})")
                logger.warning(f"→ Returning INVALID IMAGE (classifier NOT run)")

                return {
                    'is_valid': False,
                    'error': 'NO_CERVICAL_CELLS_DETECTED',
                    'message': (
                        'This image is not a valid cervical cytology image. '
                        f'Cervical cells detected: {num_confident_detections} (minimum required: {self.min_cells_required}). '
                        'This could be a blood smear, other non-cervical sample, or an image with inadequate cellularity.'
                    ),
                    'num_cells': num_confident_detections,
                    'detection_threshold': self.detection_confidence_threshold,
                    'total_detections_before_filtering': total_detections
                }

            logger.info(f"✓ VALIDITY GATE PASSED: {num_confident_detections} confident cervical cells detected")
            logger.info("→ Proceeding to Bethesda classification")

            # Step 4: Classify each confident cell
            logger.info("Loading image for classification...")
            image = cv2.imread(image_path)

            if image is None:
                error_msg = f"Failed to load image with cv2.imread: {image_path}"
                logger.error(error_msg)
                raise ValueError(error_msg)

            logger.info(f"Image loaded successfully. Shape: {image.shape}")
            classified_cells = []

            for idx, cell in enumerate(confident_cells):
                try:
                    logger.debug(f"Classifying cell {idx + 1}/{num_confident_detections}: bbox={cell['bbox']}, detection_conf={cell.get('confidence', 1.0):.3f}")

                    # Extract cell crop
                    cell_image = self._extract_cell_crop(image, cell['bbox'])

                    # Classify
                    class_name, classification_confidence = self._classify_cell(cell_image)

                    logger.debug(f"Cell {idx + 1}: class={class_name}, classification_conf={classification_confidence:.4f}")

                    # Only include high-confidence classifications
                    if classification_confidence >= CONFIDENCE_THRESHOLD:
                        classified_cells.append({
                            'cell_id': idx + 1,
                            'class': class_name,
                            'class_display': CLASS_DISPLAY_NAMES.get(class_name, class_name),
                            'confidence': classification_confidence * 100,  # Convert to percentage
                            'bbox': list(cell['bbox']),
                            'center': list(cell['center']),
                            'detection_confidence': cell.get('confidence', 1.0)
                        })
                    else:
                        logger.debug(f"  → Classification confidence {classification_confidence:.3f} below threshold {CONFIDENCE_THRESHOLD}, excluding from results")

                except Exception as e:
                    logger.error(f"Error classifying cell {idx}: {e}\n{traceback.format_exc()}")
                    continue

            logger.info(f"Classification complete: {len(classified_cells)} high-confidence cells classified")

            # Step 5: Compute distribution and primary result
            class_distribution = self._compute_distribution(classified_cells)
            logger.info(f"Class distribution: {class_distribution}")

            # Calculate primary result based on majority voting
            primary_result = None
            if classified_cells:
                primary_class = max(class_distribution.items(), key=lambda x: x[1])[0]
                primary_result = {
                    'class': primary_class,
                    'class_display': CLASS_DISPLAY_NAMES.get(primary_class, primary_class),
                    'cell_count': class_distribution[primary_class],
                    'total_cells': len(classified_cells),
                    'percentage': (class_distribution[primary_class] / len(classified_cells)) * 100
                }
                logger.info(f"Primary result: {primary_result['class_display']} ({primary_result['cell_count']}/{len(classified_cells)} = {primary_result['percentage']:.1f}%)")

            result = {
                'is_valid': True,
                'num_cells': len(classified_cells),
                'cells': classified_cells,
                'class_distribution': class_distribution,
                'primary_result': primary_result,
                'detection_confidence_threshold': self.detection_confidence_threshold
            }

            logger.info(f"{'='*60}")
            logger.info("✓ Analysis complete - VALID CERVICAL CYTOLOGY IMAGE")
            logger.info(f"{'='*60}")

            return result

        except Exception as e:
            logger.error(f"{'='*60}")
            logger.error(f"❌ Exception in analyze(): {str(e)}")
            logger.error(f"{'='*60}")
            logger.error(f"Full traceback:\n{traceback.format_exc()}")
            return {
                'is_valid': False,
                'error': 'PROCESSING_ERROR',
                'message': f'Error processing image: {str(e)}'
            }


# Singleton predictor instance
_enhanced_predictor_instance = None


def get_enhanced_predictor(
    detection_confidence_threshold: float = YOLO_DETECTION_CONFIDENCE_THRESHOLD,
    min_cells_required: int = MIN_CELLS_REQUIRED
) -> EnhancedCervicalCellPredictor:
    """
    Get or create the singleton enhanced predictor instance.

    Args:
        detection_confidence_threshold: Minimum confidence for valid detection
        min_cells_required: Minimum confident detections for valid image

    Returns:
        EnhancedCervicalCellPredictor instance
    """
    global _enhanced_predictor_instance

    if _enhanced_predictor_instance is None:
        _enhanced_predictor_instance = EnhancedCervicalCellPredictor(
            detection_confidence_threshold=detection_confidence_threshold,
            min_cells_required=min_cells_required
        )

    return _enhanced_predictor_instance


def reset_predictor():
    """Reset the singleton predictor instance."""
    global _enhanced_predictor_instance
    _enhanced_predictor_instance = None


if __name__ == '__main__':
    # Test the enhanced predictor
    import sys

    if len(sys.argv) > 1:
        test_image = sys.argv[1]
        print(f"\n{'='*60}")
        print("Testing Enhanced Predictor with Validity Gate")
        print(f"{'='*60}")
        print(f"Image: {test_image}")
        print(f"Exists: {os.path.exists(test_image)}")

        if os.path.exists(test_image):
            predictor = get_enhanced_predictor()
            result = predictor.analyze(test_image)

            print(f"\nResults:")
            print(f"  Is Valid: {result.get('is_valid')}")
            print(f"  Num Cells: {result.get('num_cells', 0)}")
            print(f"  Error: {result.get('error', 'None')}")
            print(f"  Message: {result.get('message', 'None')[:100]}")

            if result.get('is_valid') and result.get('primary_result'):
                primary = result['primary_result']
                print(f"\n  Primary Result: {primary['class_display']}")
                print(f"  Cell Count: {primary['cell_count']}/{primary['total_cells']}")
                print(f"  Percentage: {primary['percentage']:.1f}%")
    else:
        print("Usage: python enhanced_predictor.py <image_path>")
