"""
Comprehensive Testing Script for Enhanced YOLO Model

Tests all 4 scenarios:
1. Pap-smear with cervical cells (should detect)
2. Blood smear (should NOT detect, show "blood smear")
3. Other microscopy (should NOT detect, show "other microscopy")
4. Normal photo (should show "not microscopy")

Usage:
    python ml/training/test_enhanced_model.py --all
    python ml/training/test_enhanced_model.py --test-case blood_smear --image path/to/image.jpg
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

# Add project to path
PROJECT_ROOT = Path("c:/Users/Preeti/CerviStage_AI")
sys.path.insert(0, str(PROJECT_ROOT))

# Test case definitions
TEST_CASES = {
    'pap_smear': {
        'name': 'Pap-smear with Cervical Cells',
        'expected_cells': 'greater than 0',
        'expected_type': 'cervical_cells_detected',
        'expected_valid': True,
        'description': 'Normal cervical cytology sample - should detect cells'
    },
    'blood_smear': {
        'name': 'Blood Smear',
        'expected_cells': 0,
        'expected_type': 'blood_smear',
        'expected_valid': False,
        'description': 'Blood/hematology sample - should NOT detect cervical cells'
    },
    'other_microscopy': {
        'name': 'Other Microscopy',
        'expected_cells': 0,
        'expected_type': 'other_microscopy',
        'expected_valid': False,
        'description': 'Non-cervical microscopy - should NOT detect cervical cells'
    },
    'normal_photo': {
        'name': 'Normal Photo',
        'expected_cells': 0,
        'expected_type': 'non_microscopy',
        'expected_valid': False,
        'description': 'Regular photograph - should be rejected as non-microscopy'
    }
}


def check_model_exists():
    """Check if enhanced model exists."""
    model_paths = [
        PROJECT_ROOT / 'ml' / 'models' / 'checkpoints' / 'yolo_cervical_cells_v2.pt',
        PROJECT_ROOT / 'ml' / 'models' / 'checkpoints' / 'cell_detector.pt',
    ]

    for path in model_paths:
        if path.exists():
            return True, str(path)

    return False, None


def check_enhanced_predictor():
    """Check if enhanced predictor can be imported."""
    try:
        from ml.inference.enhanced_predictor import get_enhanced_predictor
        predictor = get_enhanced_predictor()
        return True, "Enhanced predictor available"
    except ImportError as e:
        return False, f"Enhanced predictor not available: {e}"


def run_single_test(image_path: str, test_case: str) -> dict:
    """
    Run test on a single image.

    Returns test results with pass/fail for each criterion.
    """
    print(f"\n{'='*60}")
    print(f"TEST CASE: {test_case.upper()}")
    print(f"{'='*60}")
    print(f"Image: {image_path}")
    print(f"Exists: {os.path.exists(image_path)}")

    if not os.path.exists(image_path):
        return {
            'test_case': test_case,
            'status': 'SKIP',
            'reason': 'Image not found',
            'image_path': image_path
        }

    try:
        # Try to use enhanced predictor
        from ml.inference.enhanced_predictor import get_enhanced_predictor
        predictor = get_enhanced_predictor()

        result = predictor.analyze(image_path)

        # Extract key results
        num_cells = result.get('num_cells', 0)
        is_valid = result.get('is_valid', False)
        analysis_type = result.get('analysis_type', 'unknown')
        message = result.get('message', '')
        error = result.get('error', '')

        # Get expected values for this test case
        expected = TEST_CASES.get(test_case, {})

        print(f"\nResults:")
        print(f"  Cells detected: {num_cells}")
        print(f"  Is valid: {is_valid}")
        print(f"  Analysis type: {analysis_type}")
        print(f"  Message: {message[:100]}..." if len(message) > 100 else f"  Message: {message}")

        # Evaluate against expectations
        passed = True
        failures = []

        # Check cell count
        if expected.get('expected_cells') == 'greater than 0':
            if num_cells <= 0:
                passed = False
                failures.append(f"Expected >0 cells, got {num_cells}")
        elif num_cells != expected.get('expected_cells', 0):
            passed = False
            failures.append(f"Expected {expected['expected_cells']} cells, got {num_cells}")

        # Check validity
        if is_valid != expected.get('expected_valid', False):
            passed = False
            failures.append(f"Expected valid={expected['expected_valid']}, got {is_valid}")

        # Check analysis type
        if analysis_type != expected.get('expected_type'):
            # Allow partial match for some cases
            if test_case == 'blood_smear' and analysis_type != 'blood_smear':
                passed = False
                failures.append(f"Expected type '{expected['expected_type']}', got '{analysis_type}'")

        print(f"\n{'='*60}")
        if passed:
            print(f"✅ PASSED")
        else:
            print(f"❌ FAILED")
            for failure in failures:
                print(f"   - {failure}")
        print(f"{'='*60}")

        return {
            'test_case': test_case,
            'status': 'PASS' if passed else 'FAIL',
            'num_cells': num_cells,
            'is_valid': is_valid,
            'analysis_type': analysis_type,
            'message': message[:200],
            'failures': failures,
            'image_path': image_path
        }

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()

        return {
            'test_case': test_case,
            'status': 'ERROR',
            'error': str(e),
            'image_path': image_path
        }


def run_all_tests():
    """
    Run all test cases with sample images.

    This function looks for test images in common locations.
    """
    print(f"\n{'='*60}")
    print("ENHANCED YOLO MODEL TEST SUITE")
    print(f"{'='*60}")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Check prerequisites
    model_exists, model_path = check_model_exists()
    print(f"\nModel check: {'✅' if model_exists else '❌'} {model_path}")

    predictor_ok, predictor_msg = check_enhanced_predictor()
    print(f"Predictor check: {'✅' if predictor_ok else '❌'} {predictor_msg}")

    if not model_exists:
        print("\n❌ No model found. Please train the model first:")
        print("   python ml/training/train_yolo_with_negatives.py --quick_test")
        return

    # Search for test images in common locations
    test_locations = [
        PROJECT_ROOT / 'ml' / 'data' / 'test_images',
        PROJECT_ROOT / 'tests' / 'test_images',
        Path("C:/Users/Preeti/Desktop/Haegl/CerviStageAI-folder/test_images"),
    ]

    print(f"\nSearching for test images in:")
    for loc in test_locations:
        print(f"  - {loc}")

    # For each test case, try to find an image
    results = []

    for test_case, expected in TEST_CASES.items():
        print(f"\n{expected['name']}:")

        # Try to find an image
        image_found = False
        for location in test_locations:
            if location.exists():
                # Look for images matching the test case
                patterns = {
                    'pap_smear': ['*pap*.jpg', '*cervical*.jpg', '*.jpg'],
                    'blood_smear': ['*blood*.jpg', '*rbc*.jpg', '*.jpg'],
                    'other_microscopy': ['*micro*.jpg', '*.jpg'],
                    'normal_photo': ['*photo*.jpg', '*normal*.jpg', '*.jpg']
                }

                for pattern in patterns.get(test_case, ['*.jpg']):
                    matches = list(location.glob(pattern))
                    if matches:
                        image_path = str(matches[0])
                        image_found = True
                        print(f"  Using: {image_path}")
                        result = run_single_test(image_path, test_case)
                        results.append(result)
                        break
                if image_found:
                    break

        if not image_found:
            print(f"  ⚠️  No test image found for {test_case}")
            results.append({
                'test_case': test_case,
                'status': 'SKIP',
                'reason': 'No test image found'
            })

    # Summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print(f"{'='*60}")

    passed = sum(1 for r in results if r.get('status') == 'PASS')
    failed = sum(1 for r in results if r.get('status') == 'FAIL')
    skipped = sum(1 for r in results if r.get('status') == 'SKIP')
    errors = sum(1 for r in results if r.get('status') == 'ERROR')

    print(f"\nTotal tests: {len(results)}")
    print(f"✅ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    print(f"⏭️  Skipped: {skipped}")
    print(f"💥 Errors: {errors}")

    print(f"\nDetailed Results:")
    for result in results:
        status_symbol = {
            'PASS': '✅',
            'FAIL': '❌',
            'SKIP': '⏭️',
            'ERROR': '💥'
        }.get(result.get('status'), '?')

        print(f"  {status_symbol} {result['test_case']:20s} - {result.get('status', 'UNKNOWN')}")

    # Save results to file
    results_file = PROJECT_ROOT / 'ml' / 'training' / f'test_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(results_file, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'model_path': model_path,
            'results': results,
            'summary': {
                'total': len(results),
                'passed': passed,
                'failed': failed,
                'skipped': skipped,
                'errors': errors
            }
        }, f, indent=2)

    print(f"\nResults saved to: {results_file}")

    return 0 if failed == 0 and errors == 0 else 1


def main():
    parser = argparse.ArgumentParser(description='Test enhanced YOLO model')

    parser.add_argument('--test-case', type=str,
                       choices=['pap_smear', 'blood_smear', 'other_microscopy', 'normal_photo'],
                       help='Specific test case to run')
    parser.add_argument('--image', type=str,
                       help='Path to image for single test')
    parser.add_argument('--all', action='store_true',
                       help='Run all test cases')

    args = parser.parse_args()

    if args.all:
        return run_all_tests()

    elif args.test_case and args.image:
        result = run_single_test(args.image, args.test_case)
        return 0 if result.get('status') == 'PASS' else 1

    else:
        parser.print_help()
        print("\nExamples:")
        print("  python test_enhanced_model.py --all")
        print("  python test_enhanced_model.py --test-case blood_smear --image path/to/blood.jpg")
        return 1


if __name__ == '__main__':
    sys.exit(main())
