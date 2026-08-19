"""
CerviStage AI - Inference Module
Production inference wrapper for cervical cell classification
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
from ml.models.cell_classifier import CervicalCellClassifier
from ml.models.cell_detector import CellDetector, YOLO_AVAILABLE
from ml.models.image_validator import ImageValidator
from ml.config import (
    BETHESDA_CLASSES, NUM_CLASSES, CROP_SIZE, CELL_PADDING,
    CONFIDENCE_THRESHOLD, CLASS_DISPLAY_NAMES,
    BEST_MODEL_PATH, IMAGE_VALIDATOR_PATH, IMAGE_VALIDATOR_THRESHOLD
)
from ml.training.augment import get_inference_transform

# Configure logging
logger = logging.getLogger(__name__)

# Transform for preprocessing
transform = get_inference_transform()


class CervicalCellPredictor:
    """
    Main inference class for cervical cytology analysis.

    Handles:
    - Image validation (reject non-cytology images)
    - Cell detection
    - Cell classification
    - Result formatting

    Args:
        model_path: Path to trained model checkpoint
        validator_path: Path to image validator checkpoint
        device: torch device ('cuda' or 'cpu')
    """

    def __init__(
        self,
        model_path: str = None,
        validator_path: str = None,
        device: str = None,
        use_yolo_detection: bool = True
    ):
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        logger.info(f"Initializing predictor on device: {self.device}")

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

        logger.info("✓ Predictor initialized successfully")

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

            return validator

        except Exception as e:
            logger.error(f"Failed to load validator: {e}")
            raise

    def _is_valid_image(self, image_path: str) -> Tuple[bool, Optional[str]]:
        """
        Validate that the image is a cervical cytology sample.

        First checks basic image properties, then uses validator model if available.

        Args:
            image_path: Path to image

        Returns:
            Tuple of (is_valid, error_message)
        """
        # Basic validation
        try:
            with Image.open(image_path) as img:
                img.verify()

            # Check image dimensions (cytology images are typically large)
            with Image.open(image_path) as img:
                width, height = img.size

                # Reject very small images (likely not microscopy)
                if width < 200 or height < 200:
                    return False, "Image too small to be a valid cytology sample"

                # Reject very large aspect ratios (not typical for cytology)
                aspect_ratio = max(width, height) / min(width, height)
                if aspect_ratio > 10:
                    return False, "Image aspect ratio unusual for cytology samples"

        except Exception as e:
            logger.error(f"Image validation failed: {e}")
            return False, f"Invalid image file: {str(e)}"

        # Use validator model if available
        if self.validator is not None:
            try:
                with Image.open(image_path) as img:
                    # Convert to RGB if needed
                    if img.mode != 'RGB':
                        img = img.convert('RGB')

                    # Apply transform
                    input_tensor = transform(img).unsqueeze(0).to(self.device)

                    # Get prediction
                    with torch.no_grad():
                        prob = self.validator.predict_proba(input_tensor).item()

                    logger.info(f"Validator probability: {prob:.4f}")

                    if prob < IMAGE_VALIDATOR_THRESHOLD:
                        return False, "Image does not appear to be a valid cervical cytology sample"

            except Exception as e:
                logger.warning(f"Validator prediction failed: {e}")
                # Continue without validator - rely on basic checks

        return True, None

    def _detect_cells(self, image_path: str) -> List[Dict]:
        """
        Detect cells in a microscopy image.

        Uses YOLO-based detection if available, otherwise falls back to
        contour-based detection for cell localization.

        Args:
            image_path: Path to input image

        Returns:
            List of detected cell bounding boxes
        """
        logger.debug(f"Starting cell detection for: {image_path}")

        # Use YOLO detection if available
        if self.use_yolo_detection and self.cell_detector is not None:
            return self._detect_cells_yolo(image_path)

        # Fallback to blob detection
        logger.debug("Using blob detection fallback")
        return self._detect_cells_blob(image_path)

    def _detect_cells_yolo(self, image_path: str) -> List[Dict]:
        """
        Detect cells using YOLO model.

        Args:
            image_path: Path to input image

        Returns:
            List of detected cell bounding boxes
        """
        logger.debug(f"Starting YOLO cell detection for: {image_path}")

        try:
            # Use YOLO detector
            detected_cells = self.cell_detector.detect(image_path)

            logger.debug(f"YOLO detected {len(detected_cells)} cells")

            cells = []
            for cell_data in detected_cells:
                cells.append({
                    'bbox': cell_data['bbox'],
                    'center': cell_data['center'],
                    'confidence': cell_data.get('confidence', 1.0),
                    'size': (
                        cell_data['bbox'][2] - cell_data['bbox'][0],
                        cell_data['bbox'][3] - cell_data['bbox'][1]
                    )
                })

            logger.info(f"YOLO cell detection complete: {len(cells)} cells")

            return cells

        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
            logger.info("Falling back to blob detection")
            return self._detect_cells_blob(image_path)

    def _detect_cells_blob(self, image_path: str) -> List[Dict]:
        """
        Detect cells using contour-based blob detection (fallback method).

        Args:
            image_path: Path to input image

        Returns:
            List of detected cell bounding boxes
        """
        logger.debug(f"Starting blob detection for: {image_path}")

        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        logger.debug(f"Image loaded for detection. Shape: {image.shape}")

        # Convert to grayscale for detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Simple blob detection (using adaptive thresholding)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        logger.debug(f"Found {len(contours)} raw contours")

        cells = []
        image_height, image_width = image.shape[:2]

        for contour in contours:
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)

            # Filter by size (cells are typically 20-200 pixels)
            min_size = 20
            max_size = min(image_width, image_height) // 2

            if min_size <= w <= max_size and min_size <= h <= max_size:
                # Add padding
                x_min = max(0, x - CELL_PADDING)
                y_min = max(0, y - CELL_PADDING)
                x_max = min(image_width, x + w + CELL_PADDING)
                y_max = min(image_height, y + h + CELL_PADDING)

                cells.append({
                    'bbox': (x_min, y_min, x_max, y_max),
                    'center': ((x_min + x_max) // 2, (y_min + y_max) // 2),
                    'confidence': 1.0,  # Blob detection has no confidence
                    'size': (x_max - x_min, y_max - y_min)
                })

        logger.debug(f"Found {len(cells)} cells after filtering")

        # If no cells detected, use sliding window as fallback
        if len(cells) < 3:
            logger.info("Few cells detected, using sliding window fallback")
            cells = self._sliding_window_detection(image, image_width, image_height)

        logger.info(f"Blob detection complete: {len(cells)} cells")

        return cells

    def _sliding_window_detection(
        self,
        image: np.ndarray,
        image_width: int,
        image_height: int,
        window_size: int = 100,
        stride: int = 50
    ) -> List[Dict]:
        """
        Fallback sliding window detection for sparse images.

        Args:
            image: Input image
            image_width: Image width
            image_height: Image height
            window_size: Size of detection window
            stride: Step size for sliding window

        Returns:
            List of detected cells
        """
        cells = []

        for y in range(0, image_height - window_size, stride):
            for x in range(0, image_width - window_size, stride):
                x_min = x
                y_min = y
                x_max = x + window_size
                y_max = y + window_size

                cells.append({
                    'bbox': (x_min, y_min, x_max, y_max),
                    'center': ((x_min + x_max) // 2, (y_min + y_max) // 2),
                    'size': (window_size, window_size)
                })

        return cells[:50]  # Limit to 50 detections

    def _extract_cell_crop(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int]
    ) -> Image.Image:
        """
        Extract cell crop from image.

        Args:
            image: OpenCV image array
            bbox: Bounding box (x_min, y_min, x_max, y_max)

        Returns:
            PIL Image
        """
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

        Args:
            cell_image: PIL Image of cell crop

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

    def analyze(self, image_path: str) -> Dict:
        """
        Main analysis function - complete cervical cytology screening.

        Args:
            image_path: Path to uploaded microscopy image

        Returns:
            Dictionary with analysis results
        """
        try:
            logger.info(f"=== Starting analysis of image: {image_path} ===")
            logger.info(f"Image exists: {os.path.exists(image_path)}")

            if os.path.exists(image_path):
                img_size = os.path.getsize(image_path)
                logger.info(f"Image file size: {img_size} bytes ({img_size / 1024:.2f} KB)")

            # Step 1: Validate image
            is_valid, error_msg = self._is_valid_image(image_path)
            if not is_valid:
                logger.warning(f"Image validation failed: {error_msg}")
                return {
                    'is_valid': False,
                    'error': 'INVALID_IMAGE',
                    'message': error_msg or 'The uploaded image is not a valid cervical cytology sample.'
                }
            logger.info("Image validation passed")

            # Step 2: Detect cells
            logger.info("Starting cell detection...")
            cells = self._detect_cells(image_path)
            logger.info(f"Cell detection completed: {len(cells)} cells detected")

            if not cells:
                logger.warning("No cells detected in image")
                return {
                    'is_valid': True,
                    'num_cells': 0,
                    'cells': [],
                    'class_distribution': {},
                    'warning': 'No cells detected in image'
                }

            # Step 3: Classify each cell
            logger.info("Loading image for classification...")
            image = cv2.imread(image_path)

            if image is None:
                error_msg = f"Failed to load image with cv2.imread: {image_path}"
                logger.error(error_msg)
                raise ValueError(error_msg)

            logger.info(f"Image loaded successfully. Shape: {image.shape}")
            classified_cells = []

            for idx, cell in enumerate(cells):
                try:
                    logger.debug(f"Classifying cell {idx + 1}/{len(cells)}: bbox={cell['bbox']}")

                    # Extract cell crop
                    cell_image = self._extract_cell_crop(image, cell['bbox'])

                    # Classify
                    class_name, confidence = self._classify_cell(cell_image)

                    logger.debug(f"Cell {idx + 1}: class={class_name}, confidence={confidence:.4f}")

                    # Only include high-confidence predictions
                    if confidence >= CONFIDENCE_THRESHOLD:
                        classified_cells.append({
                            'cell_id': idx + 1,  # Sequential cell ID
                            'class': class_name,
                            'class_display': CLASS_DISPLAY_NAMES.get(class_name, class_name),
                            'confidence': confidence * 100,  # Convert to percentage for display
                            'bbox': list(cell['bbox']),  # Convert tuple to list for JSON serialization
                            'center': list(cell['center']),  # Convert tuple to list
                            'detection_confidence': cell.get('confidence', 1.0)  # From detector
                        })
                except Exception as e:
                    logger.error(f"Error classifying cell {idx}: {e}\n{traceback.format_exc()}")
                    continue

            logger.info(f"Classification complete: {len(classified_cells)} high-confidence cells out of {len(cells)} detected")

            # Step 4: Compute distribution and primary result
            class_distribution = self._compute_distribution(classified_cells)
            logger.info(f"Class distribution: {class_distribution}")

            # Calculate primary result based on majority voting
            primary_result = None
            if classified_cells:
                # Find the class with the highest count
                primary_class = max(class_distribution.items(), key=lambda x: x[1])[0]
                primary_result = {
                    'class': primary_class,
                    'class_display': CLASS_DISPLAY_NAMES.get(primary_class, primary_class),
                    'cell_count': class_distribution[primary_class],
                    'total_cells': len(classified_cells),
                    'percentage': (class_distribution[primary_class] / len(classified_cells)) * 100
                }
                logger.info(f"Primary result: {primary_result['class_display']} ({primary_result['cell_count']}/{len(classified_cells)} = {primary_result['percentage']:.1f}% of detected cells)")

            result = {
                'is_valid': True,
                'num_cells': len(classified_cells),
                'cells': classified_cells,
                'class_distribution': class_distribution,
                'primary_result': primary_result
            }

            logger.info(f"=== Analysis complete. Returning result ===")

            return result

        except Exception as e:
            logger.error(f"=== Exception in analyze(): {str(e)} ===")
            logger.error(f"Full traceback:\n{traceback.format_exc()}")
            return {
                'is_valid': False,
                'error': 'PROCESSING_ERROR',
                'message': f'Error processing image: {str(e)}'
            }

    def _compute_distribution(self, cells: List[Dict]) -> Dict:
        """
        Compute class distribution from classified cells.

        Args:
            cells: List of classified cells

        Returns:
            Dictionary with class counts
        """
        distribution = {class_name: 0 for class_name in BETHESDA_CLASSES}

        for cell in cells:
            class_name = cell['class']
            distribution[class_name] = distribution.get(class_name, 0) + 1

        # Remove empty classes
        return {k: v for k, v in distribution.items() if v > 0}

    def get_asc_h_note(self) -> str:
        """
        Get the note about ASC-H handling.

        Returns:
            Informational note string
        """
        return ("ASC-H is maintained as a separate category for accurate screening, "
                "in accordance with Bethesda system guidelines. This ensures proper "
                "classification of atypical squamous cells that cannot exclude high-grade lesions.")


# Singleton predictor instance
_predictor_instance = None


def get_predictor() -> CervicalCellPredictor:
    """
    Get or create the singleton predictor instance.

    Returns:
        CervicalCellPredictor instance
    """
    global _predictor_instance

    if _predictor_instance is None:
        # Initialize with default model path
        _predictor_instance = CervicalCellPredictor(
            model_path=str(BEST_MODEL_PATH),
            validator_path=str(IMAGE_VALIDATOR_PATH) if os.path.exists(IMAGE_VALIDATOR_PATH) else None
        )
        logger.info("Predictor initialized successfully")

    return _predictor_instance


if __name__ == '__main__':
    # Test the predictor
    print("Testing CervicalCellPredictor...")

    # You would need a trained model to test this
    # predictor = CervicalCellPredictor()
    # result = predictor.analyze("path/to/test/image.jpg")
    # print(result)

    print("Predictor module loaded")
