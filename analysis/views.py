"""
Django views for CerviStage AI analysis app.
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


def index(request):
    """
    Main analysis view - handles image upload and AI analysis.
    """
    result = None
    error = None
    error_message = None
    image_url = None
    processing_time = None

    if request.method == 'POST':
        if 'cytology_image' in request.FILES:
            uploaded_file = request.FILES['cytology_image']

            # Log upload details
            logger.info(f"Image upload received: filename='{uploaded_file.name}', size={uploaded_file.size} bytes")

            # Validate file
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
                        logger.info(f"File exists: {os.path.exists(full_path)}, Size: {os.path.getsize(full_path) if os.path.exists(full_path) else 'N/A'} bytes")

                        # Run AI analysis
                        from ml.inference.predictor import get_predictor
                        predictor = get_predictor()

                        logger.info(f"Predictor retrieved: model_on_device={predictor.device}, model_loaded={predictor.model is not None}")

                        start_time = time.time()
                        analysis_result = predictor.analyze(full_path)
                        processing_time = time.time() - start_time

                        logger.info(f"Analysis result received")
                        logger.info(f"Processing time: {processing_time:.2f}s")

                        # Format results for template
                        if analysis_result.get('is_valid'):
                            num_cells = analysis_result.get('num_cells', 0)

                            # Check if no valid cells were detected - treat as invalid image
                            if num_cells == 0:
                                error = 'INVALID_IMAGE'
                                error_message = analysis_result.get('message', 'The uploaded image is not a valid cervical cytology image or no detectable cells were found.')
                                logger.warning(f"No cells detected - treating as invalid image")
                            else:
                                result = {
                                    'num_cells': num_cells,
                                    'cells': analysis_result.get('cells', []),
                                    'class_distribution': analysis_result.get('class_distribution', {}),
                                    'primary_result': analysis_result.get('primary_result'),
                                    'processing_time': f"{processing_time:.2f}",
                                    'warning': analysis_result.get('warning')
                                }
                                logger.info(f"Analysis successful: num_cells={result.get('num_cells', 0)}")
                        else:
                            error = analysis_result.get('error', 'ANALYSIS_ERROR')
                            error_message = analysis_result.get('message', 'Could not analyze the image.')
                            logger.error(f"Analysis failed: error={error}, message={error_message}")

                    except Exception as e:
                        error = 'PROCESSING_ERROR'
                        error_message = f'Error processing image: {str(e)}'
                        logger.error(f"Exception during image analysis:\n{traceback.format_exc()}")

    # Get ASC-H note
    from ml.inference.predictor import CervicalCellPredictor
    asc_h_note = CervicalCellPredictor.get_asc_h_note(CervicalCellPredictor)

    # Prepare class distribution for template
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
        'class_distribution_list': class_distribution_list
    }

    return render(request, 'analysis/index.html', context)


def health_check(request):
    """
    Health check endpoint for monitoring.
    """
    try:
        from ml.inference.predictor import get_predictor
        from ml.config import BEST_MODEL_PATH

        predictor = get_predictor()
        model_loaded = predictor.model is not None
        model_path = str(BEST_MODEL_PATH)

        return JsonResponse({
            'status': 'healthy',
            'model_loaded': model_loaded,
            'model_path': model_path,
            'model_exists': os.path.exists(model_path),
            'device': str(predictor.device)
        })
    except Exception as e:
        import traceback
        return JsonResponse({
            'status': 'unhealthy',
            'error': str(e),
            'traceback': traceback.format_exc()
        }, status=503)
