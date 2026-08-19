"""
Comprehensive Testing Script for All 7 Scenarios

Tests the enhanced YOLO model with proper validity gate:
1. Valid Pap-smear image
2. Normal/NILM Pap-smear image
3. Abnormal Pap-smear image (LSIL/HSIL/SCC)
4. Blood-smear image
5. Blood-cell image
6. Other non-Pap-smear microscopy image
7. Completely unrelated scanned/photo image

Expected results:
- Scenarios 1-3: Cervical cells detected → classification allowed
- Scenarios 4-7: 0 cervical cells → INVALID IMAGE
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

# Add project to path
PROJECT_ROOT = Path("c:/Users/Preeti/CerviStage_AI")
sys.path.insert(0, str(PROJECT_ROOT))


def check_model_trained() -> bool:
    """Check if enhanced model has been trained."""
    model_paths = [
        PROJECT_ROOT / 'ml' / 'models' / 'checkpoints' / 'yolo_cervical_cells_v2.pt',
        PROJECT_ROOT / 'ml' / 'models' / 'checkpoints' / 'cell_detector.pt',  # Original
    ]

    for path in model_paths:
        if path.exists():
            print(f"✅ Model found: {path}")
            return True

    print("❌ No trained model found")
    print("\nPlease train the model first:")
    print("  py ml/training/train_yolo_with_validation.py --quick_test")
    return False


def find_test_images() -> Dict[str, List[str]]:
    """
    Find test images for all 7 scenarios.

    Returns:
        Dictionary mapping scenario names to lists of image paths
    """
    print(f"\n{'='*60}")
    print("🔍 SEARCHING FOR TEST IMAGES")
    print(f"{'='*60}")

    test_images = {
        'pap_smear_valid': [],
        'pap_smear_normal': [],
        'pap_smear_abnormal': [],
        'blood_smear': [],
        'blood_cells': [],
        'other_microscopy': [],
        'unrelated_image': []
    }

    # Search locations
    search_paths = [
        PROJECT_ROOT / 'ml' / 'data' / 'cell_detection_yolo_negative' / 'images' / 'test',
        PROJECT_ROOT / 'Datasets' / 'invalid' / 'test',
        PROJECT_ROOT / 'Datasets' / 'BCCD',
        PROJECT_ROOT / 'ml' / 'data' / 'test_images',
    ]

    print(f"\nSearching in:")
    for path in search_paths:
        exists = "✅" if path.exists() else "❌"
        print(f"  {exists} {path}")

    # Scenario 1, 2, 3: Pap-smear images from negative dataset (pos_* prefixed)
    for search_path in search_paths[:1]:  # Only search in YOLO test set
        if search_path.exists():
            # Look for positive images (pos_* prefix)
            for img in search_path.glob('pos_*.jpg'):
                if 'NILM' in img.name or 'Negative' in img.name:
                    test_images['pap_smear_normal'].append(str(img))
                elif any(x in img.name for x in ['LSIL', 'ASC', 'HSIL', 'SCC', 'Carcinoma']):
                    test_images['pap_smear_abnormal'].append(str(img))
                else:
                    test_images['pap_smear_valid'].append(str(img))

            # Also add all pos images to pap_smear_valid if not already categorized
            for img in search_path.glob('pos_*.jpg'):
                if str(img) not in test_images['pap_smear_normal'] and str(img) not in test_images['pap_smear_abnormal']:
                    if str(img) not in test_images['pap_smear_valid']:
                        test_images['pap_smear_valid'].append(str(img))

    # Scenario 4, 5: Blood images from invalid dataset
    invalid_test = PROJECT_ROOT / 'Datasets' / 'invalid' / 'test'
    if invalid_test.exists():
        for img in invalid_test.glob('Blood*.jpeg'):
            test_images['blood_smear'].append(str(img))
            test_images['blood_cells'].append(str(img))

    # Scenario 6: Other microscopy (if available)
    # This would need manual addition as we don't have a specific dataset

    # Scenario 7: Unrelated images (if available)
    # This would need manual addition

    # Report findings
    print(f"\n{'='*60}")
    print("TEST IMAGES FOUND:")
    print(f"{'='*60}")

    scenario_descriptions = {
        'pap_smear_valid': '1. Valid Pap-smear image',
        'pap_smear_normal': '2. Normal/NILM Pap-smear image',
        'pap_smear_abnormal': '3. Abnormal Pap-smear image',
        'blood_smear': '4. Blood-smear image',
        'blood_cells': '5. Blood-cell image',
        'other_microscopy': '6. Other non-Pap microscopy',
        'unrelated_image': '7. Unrelated scanned/photo image'
    }

    for scenario, images in test_images.items():
        desc = scenario_descriptions.get(scenario, scenario)
        if images:
            print(f"✅ {desc}: {len(images)} images")
        else:
            print(f"❌ {desc}: No images found")

    return test_images


def test_single_image(image_path: str, scenario: str) -> Dict:
    """
    Test a single image with the enhanced predictor.

    Returns:
        Test results dictionary
    """
    try:
        from ml.inference.enhanced_predictor import get_enhanced_predictor

        predictor = get_enhanced_predictor()
        result = predictor.analyze(image_path)

        # Extract key metrics
        is_valid = result.get('is_valid', False)
        num_cells = result.get('num_cells', 0)
        error = result.get('error', 'None')

        # For valid results, get classification
        primary_result = None
        if is_valid and result.get('primary_result'):
            primary = result['primary_result']
            primary_result = {
                'class': primary.get('class'),
                'display': primary.get('class_display'),
                'percentage': primary.get('percentage', 0)
            }

        return {
            'scenario': scenario,
            'image_path': image_path,
            'image_name': os.path.basename(image_path),
            'is_valid': is_valid,
            'num_cells': num_cells,
            'error': error,
            'primary_result': primary_result,
            'success': True
        }

    except Exception as e:
        return {
            'scenario': scenario,
            'image_path': image_path,
            'image_name': os.path.basename(image_path),
            'is_valid': False,
            'num_cells': 0,
            'error': f'EXCEPTION: {str(e)}',
            'success': False
        }


def evaluate_results(all_results: List[Dict]) -> Dict:
    """
    Evaluate test results against expected outcomes.

    Returns:
        Evaluation metrics
    """
    print(f"\n{'='*70}")
    print("📊 EVALUATING RESULTS AGAINST EXPECTED OUTCOMES")
    print(f"{'='*70}")

    # Expected outcomes
    expected_valid = ['pap_smear_valid', 'pap_smear_normal', 'pap_smear_abnormal']
    expected_invalid = ['blood_smear', 'blood_cells', 'other_microscopy', 'unrelated_image']

    # Count results
    correct_valid = 0
    incorrect_valid = 0
    correct_invalid = 0
    incorrect_invalid = 0

    scenario_metrics = {}

    for result in all_results:
        scenario = result['scenario']
        is_valid = result['is_valid']
        num_cells = result['num_cells']

        if scenario not in scenario_metrics:
            scenario_metrics[scenario] = {
                'total': 0,
                'correct': 0,
                'incorrect': 0,
                'expected_valid': scenario in expected_valid,
                'results': []
            }

        scenario_metrics[scenario]['total'] += 1
        scenario_metrics[scenario]['results'].append(result)

        # Evaluate correctness
        if scenario in expected_valid:
            # Should be valid with cells detected
            if is_valid and num_cells > 0:
                correct_valid += 1
                scenario_metrics[scenario]['correct'] += 1
            else:
                incorrect_valid += 1
                scenario_metrics[scenario]['incorrect'] += 1
        else:
            # Should be invalid with 0 cells
            if not is_valid and num_cells == 0:
                correct_invalid += 1
                scenario_metrics[scenario]['correct'] += 1
            else:
                incorrect_invalid += 1
                scenario_metrics[scenario]['incorrect'] += 1

    # Print scenario-by-scenario results
    print(f"\n{'SCENARIO':<30} {'EXPECTED':<12} {'TOTAL':<8} {'CORRECT':<10} {'INCORRECT':<10}")
    print(f"{'-'*70}")

    for scenario, metrics in scenario_metrics.items():
        expected = "VALID" if metrics['expected_valid'] else "INVALID"
        print(f"{scenario:<30} {expected:<12} {metrics['total']:<8} {metrics['correct']:<10} {metrics['incorrect']:<10}")

    # Overall metrics
    total_tests = len(all_results)
    total_correct = correct_valid + correct_invalid
    total_incorrect = incorrect_valid + incorrect_invalid

    print(f"\n{'='*70}")
    print("OVERALL RESULTS:")
    print(f"{'='*70}")
    print(f"Total tests: {total_tests}")
    print(f"Correct: {total_correct} ({100*total_correct/total_tests if total_tests > 0 else 0:.1f}%)")
    print(f"Incorrect: {total_incorrect} ({100*total_incorrect/total_tests if total_tests > 0 else 0:.1f}%)")

    print(f"\n✅ Valid scenarios (Pap-smear):")
    print(f"   Correctly identified as VALID: {correct_valid}")
    print(f"   Incorrectly identified as INVALID: {incorrect_valid}")

    print(f"\n❌ Invalid scenarios (Blood/Other):")
    print(f"   Correctly identified as INVALID: {correct_invalid}")
    print(f"   Incorrectly identified as VALID: {incorrect_invalid}")

    # Key metric: Zero detections on invalid images
    invalid_results = [r for r in all_results if r['scenario'] in expected_invalid]
    zero_detection_count = sum(1 for r in invalid_results if r['num_cells'] == 0 and not r['is_valid'])

    print(f"\n🎯 KEY METRIC - INVALID IMAGES WITH ZERO DETECTIONS:")
    print(f"   {zero_detection_count}/{len(invalid_results)} ({100*zero_detection_count/len(invalid_results) if invalid_results else 0:.1f}%)")

    return {
        'total_tests': total_tests,
        'total_correct': total_correct,
        'total_incorrect': total_incorrect,
        'accuracy': 100*total_correct/total_tests if total_tests > 0 else 0,
        'correct_valid': correct_valid,
        'incorrect_valid': incorrect_valid,
        'correct_invalid': correct_invalid,
        'incorrect_invalid': incorrect_invalid,
        'zero_detection_rate_on_invalid': 100*zero_detection_count/len(invalid_results) if invalid_results else 0,
        'scenario_metrics': scenario_metrics
    }


def print_detailed_results(all_results: List[Dict]):
    """Print detailed results for each test."""
    print(f"\n{'='*70}")
    print("📋 DETAILED TEST RESULTS")
    print(f"{'='*70}")

    scenario_names = {
        'pap_smear_valid': '1. Valid Pap-smear',
        'pap_smear_normal': '2. Normal/NILM Pap-smear',
        'pap_smear_abnormal': '3. Abnormal Pap-smear',
        'blood_smear': '4. Blood-smear',
        'blood_cells': '5. Blood-cell',
        'other_microscopy': '6. Other microscopy',
        'unrelated_image': '7. Unrelated image'
    }

    for result in all_results:
        scenario = scenario_names.get(result['scenario'], result['scenario'])
        status = "✅ VALID" if result['is_valid'] else "❌ INVALID"
        cells = result['num_cells']
        error = result['error']

        print(f"\n{scenario}: {result['image_name'][:40]}")
        print(f"  Status: {status}")
        print(f"  Cells detected: {cells}")
        print(f"  Error: {error}")

        if result.get('primary_result'):
            primary = result['primary_result']
            print(f"  Primary: {primary['display']} ({primary['percentage']:.1f}%)")


def save_results(all_results: List[Dict], evaluation: Dict, output_path: Path):
    """Save test results to JSON file."""
    output = {
        'timestamp': datetime.now().isoformat(),
        'total_tests': len(all_results),
        'evaluation': evaluation,
        'results': all_results
    }

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n✅ Results saved to: {output_path}")


def main():
    """Main testing execution."""
    print("="*70)
    print("🧪 COMPREHENSIVE TESTING: ALL 7 SCENARIOS")
    print("="*70)
    print("\nThis will test the enhanced YOLO model with proper validity gate")
    print("against 7 different image scenarios.\n")

    # Check if model has been trained
    if not check_model_trained():
        return 1

    # Find test images
    test_images = find_test_images()

    # Check if we have enough test images
    total_found = sum(len(imgs) for imgs in test_images.values())
    if total_found == 0:
        print("\n❌ No test images found!")
        print("\nPlease add test images to one of these locations:")
        print("  - ml/data/test_images/")
        print("  - Datasets/invalid/test/")
        return 1

    print(f"\n✅ Found {total_found} test images total")

    # Run tests
    print(f"\n{'='*70}")
    print("🚀 RUNNING TESTS")
    print(f"{'='*70}\n")

    all_results = []

    for scenario, images in test_images.items():
        if not images:
            print(f"⏭️  Skipping {scenario} (no images)")
            continue

        print(f"\nTesting {scenario} ({len(images)} images)...")

        for i, image_path in enumerate(images[:3]):  # Limit to 3 per scenario
            print(f"  [{i+1}/{min(len(images), 3)}] {os.path.basename(image_path)}")
            result = test_single_image(image_path, scenario)
            all_results.append(result)

    # Evaluate results
    if all_results:
        evaluation = evaluate_results(all_results)

        # Print detailed results
        print_detailed_results(all_results)

        # Save results
        output_dir = PROJECT_ROOT / 'ml' / 'training' / 'test_results'
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / f"scenario_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        save_results(all_results, evaluation, output_file)

        # Final verdict
        print(f"\n{'='*70}")
        print("🏆 TESTING VERDICT:")
        print(f"{'='*70}")

        zero_rate = evaluation['zero_detection_rate_on_invalid']
        accuracy = evaluation['accuracy']

        if zero_rate >= 95 and accuracy >= 90:
            print("✅ EXCELLENT - Model performing as expected")
        elif zero_rate >= 80 and accuracy >= 80:
            print("⚠️  GOOD - Model performing reasonably well")
        else:
            print("❌ NEEDS IMPROVEMENT - Consider retraining with more negative samples")

        print(f"\nKey metrics:")
        print(f"  Overall accuracy: {accuracy:.1f}%")
        print(f"  Zero-detection on invalid: {zero_rate:.1f}%")

    return 0


if __name__ == '__main__':
    sys.exit(main())
