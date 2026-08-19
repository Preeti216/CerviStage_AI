"""
Updated Django Views with Enhanced Validity Gate

This replaces the standard analysis view with one that:
1. Uses the enhanced predictor with proper validity gate
2. Hides all classification results for invalid images
3. Only shows Bethesda classification for valid cervical cytology images

For invalid images (blood smears, non-cervical samples), displays:
❌ INVALID IMAGE
Cervical cells detected: 0
Bethesda classification: Not available
"""

import os
import time
import logging
import traceback
from django.shortcuts import render
from django.core.files.storage import default_storage
from django.http import JsonResponse
from django.conf import settings

logger = logging.getLogger(__name__)


def index_with_validity_gate(request):
    """
    Enhanced analysis view with proper validity gate.

    This view implements the validity gate logic:
    - Valid Pap-smear → Show classification results
    - Invalid (blood smear) → Show only INVALID IMAGE message
    """
    result = None
    error = None
    error_message = None
    image_url = None
    processing_time = None

    if request.method == 'POST':
        if 'cytology_image' in request.FILES:
            uploaded_file = request.FILES['cytology_image']

            logger.info(f"Image upload received: filename='{uploaded_file.name}', size={uploaded_file.size} bytes")

            # Validate file type
            if not uploaded_file.name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
                logger.warning(f"Invalid file type rejected: {uploaded_file.name}")
                error = 'INVALID_FILE_TYPE'
                error_message = 'Please upload a valid image file (JPG, PNG, BMP, or TIFF).'
            else:
                # Check file size
                max_size = settings.CERVISTAGE_SETTINGS.get('max_upload_size_mb', 10) * 1024 * 1024
                if uploaded_file.size > max_size:
                    logger.warning(f"File too large: {uploaded_file.name} ({uploaded_file.size} bytes)")
                    error = 'FILE_TOO_LARGE'
                    error_message = f'File size exceeds {settings.CERVISTAGE_SETTINGS.get("max_upload_size_mb", 10)}MB limit.'
                else:
                    try:
                        # Save uploaded file
                        timestamp = int(time.time())
                        filename = f"cytology_{timestamp}_{uploaded_file.name}"
                        file_path = default_storage.save(f'temp/{filename}', uploaded_file)
                        full_path = default_storage.path(file_path)
                        image_url = default_storage.url(file_path)

                        logger.info(f"Image saved to: {full_path}")

                        # Use ENHANCED predictor with validity gate
                        try:
                            from ml.inference.enhanced_predictor import get_enhanced_predictor
                            predictor = get_enhanced_predictor()
                            logger.info("Using ENHANCED predictor with validity gate")
                        except ImportError as e:
                            # Fallback to standard predictor
                            from ml.inference.predictor import get_predictor
                            predictor = get_predictor()
                            logger.warning(f"Enhanced predictor not available ({e}), using standard predictor")

                        logger.info(f"Predictor retrieved")

                        start_time = time.time()
                        analysis_result = predictor.analyze(full_path)
                        processing_time = time.time() - start_time

                        logger.info(f"Analysis result received in {processing_time:.2f}s")
                        logger.info(f"Result is_valid: {analysis_result.get('is_valid')}")
                        logger.info(f"Num cells: {analysis_result.get('num_cells', 0)}")

                        # Handle results based on validity
                        if analysis_result.get('is_valid'):
                            num_cells = analysis_result.get('num_cells', 0)

                            if num_cells > 0:
                                # VALID IMAGE - Show classification results
                                result = {
                                    'num_cells': num_cells,
                                    'cells': analysis_result.get('cells', []),
                                    'class_distribution': analysis_result.get('class_distribution', {}),
                                    'primary_result': analysis_result.get('primary_result'),
                                    'processing_time': f"{processing_time:.2f}",
                                    'warning': analysis_result.get('warning')
                                }
                                logger.info(f"✓ VALID IMAGE: Classification results displayed (num_cells={num_cells})")
                            else:
                                # No cells detected (edge case)
                                error = 'NO_CELLS_DETECTED'
                                error_message = 'No cervical cells were detected in this image.'
                                logger.warning("No cells detected in valid image")
                        else:
                            # INVALID IMAGE - Show error message only
                            error = analysis_result.get('error', 'INVALID_IMAGE')
                            error_message = analysis_result.get('message', 'This image is not a valid cervical cytology image.')

                            # Log the specific error for monitoring
                            if error == 'NO_CERVICAL_CELLS_DETECTED':
                                logger.info(f"✗ INVALID IMAGE (NO_CERVICAL_CELLS_DETECTED): Blood smear or non-cervical sample correctly rejected")
                            else:
                                logger.warning(f"✗ INVALID IMAGE ({error}): {error_message}")

                    except Exception as e:
                        error = 'PROCESSING_ERROR'
                        error_message = f'Error processing image: {str(e)}'
                        logger.error(f"Exception during image analysis:\n{traceback.format_exc()}")

    # Get ASC-H note
    try:
        from ml.inference.predictor import CervicalCellPredictor
        asc_h_note = CervicalCellPredictor.get_asc_h_note(CervicalCellPredictor)
    except:
        asc_h_note = None

    # Prepare class distribution (only for valid results)
    class_distribution_list = []
    if result and result.get('class_distribution'):
        for class_id, display_name in [
            ('NILM', 'NILM / Negative'),
            ('ASC-US', 'ASC-US'),
            ('ASC-H', 'ASC-H'),
            ('LSIL', 'LSIL'),
            ('HSIL', 'HSIL'),
            ('SCC', 'SCC')
        ]:
            if class_id in result['class_distribution']:
                class_distribution_list.append({
                    'class_id': class_id,
                    'display_name': display_name,
                    'count': result['class_distribution'][class_id]
                })

    context = {
        'result': result,  # Only set for valid images
        'error': error,
        'message': error_message,
        'image_url': image_url,
        'asc_h_note': asc_h_note,
        'class_distribution_list': class_distribution_list,  # Only populated for valid images
        'processing_time': processing_time
    }

    return render(request, 'analysis/index.html', context)


def health_check_with_validity_gate(request):
    """
    Enhanced health check that indicates if validity gate is active.
    """
    try:
        from ml.inference.enhanced_predictor import get_enhanced_predictor
        predictor = get_enhanced_predictor()

        return JsonResponse({
            'status': 'healthy',
            'predictor_type': 'enhanced_with_validity_gate',
            'validity_gate_active': True,
            'detection_confidence_threshold': predictor.detection_confidence_threshold,
            'min_cells_required': predictor.min_cells_required,
            'model_loaded': predictor.model is not None,
            'device': str(predictor.device)
        })
    except Exception as e:
        return JsonResponse({
            'status': 'unhealthy',
            'error': str(e)
        }, status=503)


# Template helper for displaying invalid image message
def get_invalid_image_template():
    """
    Returns HTML template snippet for invalid image display.

    Add this to your analysis/index.html template:

    {% if error and not result %}
    <div class="alert alert-danger">
        <h4>❌ INVALID IMAGE</h4>
        <p>{{ message }}</p>
        <p><strong>Cervical cells detected: 0</strong></p>
        <p><strong>Bethesda classification: Not available</strong></p>
    </div>
    {% endif %}
    """
    return """
{% if error and not result %}
<div class="alert alert-danger" role="alert">
    <div class="d-flex align-items-center">
        <div class="me-3">
            <i class="bi bi-exclamation-triangle-fill fs-1"></i>
        </div>
        <div>
            <h5 class="alert-heading">❌ INVALID IMAGE</h5>
            <p class="mb-1">{{ message }}</p>
            <hr>
            <p class="mb-0"><strong>Cervical cells detected: 0</strong></p>
            <p class="mb-0"><strong>Bethesda classification: Not available</strong></p>
        </div>
    </div>
</div>
{% endif %}
"""


# Integration instructions
INTEGRATION_INSTRUCTIONS = """
To integrate the validity gate into your Django application:

1. REPLACE the index function in analysis/views.py with:
   from analysis.updated_views import index_with_validity_gate as index

2. OR add this to your existing views.py:
   from ml.inference.enhanced_predictor import get_enhanced_predictor
   # Replace get_predictor() with get_enhanced_predictor()

3. UPDATE your template (analysis/index.html) to hide results for invalid images:

   {% if error and not result %}
   <div class="alert alert-danger">
       <h4>❌ INVALID IMAGE</h4>
       <p>{{ message }}</p>
       <p><strong>Cervical cells detected: 0</strong></p>
       <p><strong>Bethesda classification: Not available</strong></p>
   </div>
   {% endif %}

   {% if result %}
   {# Only show classification results if result exists (valid image) #}
   <div class="classification-results">
       ... your existing result display code ...
   </div>
   {% endif %}

4. TEST with blood smear images - they should show INVALID IMAGE

5. UPDATE ml/config.py if needed:
   - YOLO_DETECTION_CONFIDENCE_THRESHOLD: Adjust based on validation results
   - MIN_CELLS_REQUIRED: Usually 1, but can be increased

The validity gate ensures:
- Blood smears → 0 detections → INVALID IMAGE
- Non-cervical microscopy → 0 detections → INVALID IMAGE
- Valid Pap smears → detections → classification shown
"""
