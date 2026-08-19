"""
Enhanced Django views for CerviStage AI with improved zero-detection handling.

This replaces the standard analysis view with one that:
1. Uses the enhanced predictor for better image type classification
2. Provides appropriate guidance for each scenario
3. Handles the 4 test cases: Pap-smear, blood-smear, other microscopy, normal photos

Integration:
- Replace the index function in analysis/views.py with this version
- Or import specific functions as needed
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

# Analysis result types for better UX
ANALYSIS_TYPES = {
    'cervical_cells_detected': {
        'title': 'Cervical Cells Detected',
        'icon': 'success',
        'color': 'green',
        'show_results': True
    },
    'blood_smear': {
        'title': 'Blood Smear Detected',
        'icon': 'warning',
        'color': 'orange',
        'message': 'This appears to be a blood smear or hematology sample.',
        'action': 'Please upload a cervical cytology (Pap smear) image.'
    },
    'other_microscopy': {
        'title': 'Non-Cervical Microscopy Image',
        'icon': 'info',
        'color': 'blue',
        'message': 'This appears to be a microscopy image, but no cervical cells were found.',
        'action': 'Please ensure this is a Pap smear sample with adequate cellularity.'
    },
    'non_microscopy': {
        'title': 'Not a Microscopy Image',
        'icon': 'error',
        'color': 'red',
        'message': 'This does not appear to be a microscopy image.',
        'action': 'CerviStage AI is designed for cervical cytology images.'
    },
    'unknown': {
        'title': 'Unable to Analyze',
        'icon': 'error',
        'color': 'red',
        'message': 'Could not analyze this image.',
        'action': 'Please try with a clearer Pap smear image.'
    }
}


def index_enhanced(request):
    """
    Enhanced analysis view with improved zero-detection handling.

    This version provides appropriate feedback for all image types:
    1. Pap-smear with cervical cells → Normal analysis
    2. Blood-smear → Specific guidance
    3. Other microscopy → General guidance
    4. Normal photos → Clear error message
    """
    result = None
    error = None
    error_message = None
    image_url = None
    processing_time = None
    analysis_info = None  # New field for enhanced info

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

                        # Use enhanced predictor
                        try:
                            from ml.inference.enhanced_predictor import get_enhanced_predictor
                            predictor = get_enhanced_predictor()
                            logger.info("Using ENHANCED predictor with negative-sample handling")
                        except ImportError:
                            # Fallback to standard predictor
                            from ml.inference.predictor import get_predictor
                            predictor = get_predictor()
                            logger.warning("Enhanced predictor not available, using standard predictor")

                        logger.info(f"Predictor retrieved: model_loaded={predictor.model is not None if hasattr(predictor, 'model') else 'N/A'}")

                        start_time = time.time()
                        analysis_result = predictor.analyze(full_path)
                        processing_time = time.time() - start_time

                        logger.info(f"Analysis complete in {processing_time:.2f}s")

                        # Check the analysis type
                        analysis_type = analysis_result.get('analysis_type', 'unknown')
                        num_cells = analysis_result.get('num_cells', 0)
                        is_valid = analysis_result.get('is_valid', False)

                        logger.info(f"Analysis type: {analysis_type}, cells: {num_cells}, valid: {is_valid}")

                        if analysis_type == 'cervical_cells_detected' and is_valid and num_cells > 0:
                            # SUCCESS CASE: Cervical cells detected
                            result = {
                                'num_cells': num_cells,
                                'cells': analysis_result.get('cells', []),
                                'class_distribution': analysis_result.get('class_distribution', {}),
                                'primary_result': analysis_result.get('primary_result'),
                                'processing_time': f"{processing_time:.2f}",
                                'warning': analysis_result.get('warning')
                            }
                            logger.info(f"✓ Successful analysis: {num_cells} cervical cells")

                        else:
                            # ZERO-DETECTION OR INVALID CASES
                            error = analysis_result.get('error', 'NO_CERVICAL_CELLS_DETECTED')
                            error_message = analysis_result.get('message', 'Could not detect cervical cells in this image.')

                            # Store analysis info for template
                            analysis_info = {
                                'type': analysis_type,
                                'title': ANALYSIS_TYPES.get(analysis_type, ANALYSIS_TYPES['unknown'])['title'],
                                'icon': ANALYSIS_TYPES.get(analysis_type, ANALYSIS_TYPES['unknown'])['icon'],
                                'color': ANALYSIS_TYPES.get(analysis_type, ANALYSIS_TYPES['unknown'])['color'],
                                'details': analysis_result.get('image_classification', {})
                            }

                            logger.info(f"✗ No cervical cells: type={analysis_type}, "
                                      f"title={analysis_info['title']}")

                    except Exception as e:
                        error = 'PROCESSING_ERROR'
                        error_message = f'Error processing image: {str(e)}'
                        logger.error(f"Exception during image analysis:\n{traceback.format_exc()}")

    # Get ASC-H note (if using standard predictor)
    try:
        from ml.inference.predictor import CervicalCellPredictor
        asc_h_note = CervicalCellPredictor.get_asc_h_note(CervicalCellPredictor)
    except:
        asc_h_note = None

    # Prepare class distribution template variable (if successful)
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
        'result': result,
        'error': error,
        'message': error_message,
        'image_url': image_url,
        'asc_h_note': asc_h_note,
        'class_distribution_list': class_distribution_list,
        'analysis_info': analysis_info,  # New: Enhanced analysis info
        'processing_time': processing_time
    }

    return render(request, 'analysis/index.html', context)


def get_analysis_info_template():
    """
    Returns HTML template snippet for displaying enhanced analysis info.

    Add this to your analysis/index.html template to show enhanced results.
    """
    return """
    {% if analysis_info %}
    <div class="alert alert-{{ analysis_info.color }} alert-dismissible fade show" role="alert">
        <div class="d-flex align-items-center">
            <div class="me-3">
                <i class="bi bi-{{ analysis_info.icon }} fs-1"></i>
            </div>
            <div>
                <h5 class="alert-heading mb-1">{{ analysis_info.title }}</h5>
                <p class="mb-0">{{ message }}</p>
                {% if analysis_info.details.is_microscopy %}
                <small class="text-muted">
                    <i class="bi bi-info-circle"></i>
                    Microscopy image detected, but no cervical cells found.
                </small>
                {% endif %}
            </div>
        </div>
        <button type="button" class="btn-close" data-bs-dismiss="alert" aria-label="Close"></button>
    </div>
    {% endif %}
    """


# API endpoint for AJAX analysis (alternative to form POST)
def analyze_api(request):
    """
    JSON API endpoint for image analysis.

    Returns:
        JsonResponse with analysis results including enhanced classification
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'Only POST allowed'}, status=405)

    if 'image' not in request.FILES:
        return JsonResponse({'error': 'No image uploaded'}, status=400)

    uploaded_file = request.FILES['image']

    # Validation
    if not uploaded_file.name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        return JsonResponse({'error': 'Invalid file type'}, status=400)

    max_size = 10 * 1024 * 1024  # 10MB
    if uploaded_file.size > max_size:
        return JsonResponse({'error': 'File too large'}, status=400)

    try:
        # Save file
        timestamp = int(time.time())
        filename = f"api_{timestamp}_{uploaded_file.name}"
        file_path = default_storage.save(f'temp/{filename}, uploaded_file)
        full_path = default_storage.path(file_path)

        # Analyze with enhanced predictor
        from ml.inference.enhanced_predictor import get_enhanced_predictor
        predictor = get_enhanced_predictor()

        start_time = time.time()
        result = predictor.analyze(full_path)
        processing_time = time.time() - start_time

        # Prepare response
        response = {
            'success': result.get('is_valid', False),
            'analysis_type': result.get('analysis_type', 'unknown'),
            'num_cells': result.get('num_cells', 0),
            'processing_time': f"{processing_time:.2f}s",
            'timestamp': timestamp
        }

        if result.get('is_valid') and result.get('num_cells', 0) > 0:
            # Successful analysis
            response.update({
                'cells': result.get('cells', [])[:50],  # Limit to 50 for API
                'class_distribution': result.get('class_distribution', {}),
                'primary_result': result.get('primary_result'),
                'message': 'Cervical cells detected successfully'
            })
        else:
            # No cells detected or invalid
            response.update({
                'error': result.get('error', 'NO_CERVICAL_CELLS_DETECTED'),
                'message': result.get('message', 'No cervical cells detected'),
                'image_classification': result.get('image_classification', {})
            })

        return JsonResponse(response)

    except Exception as e:
        logger.error(f"API analysis error: {traceback.format_exc()}")
        return JsonResponse({
            'error': 'PROCESSING_ERROR',
            'message': str(e)
        }, status=500)


def health_check_enhanced(request):
    """
    Enhanced health check that includes predictor type.
    """
    try:
        from ml.inference.enhanced_predictor import get_enhanced_predictor
        predictor = get_enhanced_predictor()

        return JsonResponse({
            'status': 'healthy',
            'predictor_type': 'enhanced',
            'model_loaded': predictor.base_predictor.model is not None,
            'device': str(predictor.base_predictor.device)
        })
    except Exception as e:
        return JsonResponse({
            'status': 'unhealthy',
            'error': str(e)
        }, status=503)
