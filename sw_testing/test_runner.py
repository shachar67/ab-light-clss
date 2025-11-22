import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List
from .test_validator import TestValidator
from .test_executor import TestExecutor

def run_all_tests(test_results_dir: Path) -> Dict:
    validator = TestValidator(test_results_dir)
    executor = TestExecutor(test_results_dir)
    
    result = {
        'status': 'success',
        'issues': [],
        'errors': []
    }
    
    print("Step 1: Running dataset analysis...")
    try:
        executor.run_dataset_analysis()
        print("  ✓ Dataset analysis completed")
    except Exception as e:
        result['status'] = 'failure'
        result['errors'].append(f"Dataset analysis failed: {str(e)}")
        print(f"  ✗ Dataset analysis failed: {str(e)}")
        return result
    
    print("\nStep 2: Training model (1 epoch)...")
    try:
        executor.run_training()
        print("  ✓ Training completed")
    except Exception as e:
        result['status'] = 'failure'
        result['errors'].append(f"Training failed: {str(e)}")
        print(f"  ✗ Training failed: {str(e)}")
        return result
    
    print("\nStep 3: Running inference...")
    try:
        executor.run_inference()
        print("  ✓ Inference completed")
    except Exception as e:
        result['status'] = 'failure'
        result['errors'].append(f"Inference failed: {str(e)}")
        print(f"  ✗ Inference failed: {str(e)}")
        return result
    
    print("\nStep 4: Running evaluation...")
    try:
        executor.run_evaluation()
        print("  ✓ Evaluation completed")
    except Exception as e:
        result['status'] = 'failure'
        result['errors'].append(f"Evaluation failed: {str(e)}")
        print(f"  ✗ Evaluation failed: {str(e)}")
        return result
    
    print("\nStep 5: Validating output files...")
    validation_result = validator.validate_all_files()
    
    if validation_result['missing_files']:
        result['status'] = 'failure'
        for file_path in validation_result['missing_files']:
            result['issues'].append(f"Missing file: {file_path}")
    
    if validation_result['wrong_location_files']:
        if result['status'] == 'success':
            result['status'] = 'partial'
        for file_path, expected_path in validation_result['wrong_location_files']:
            result['issues'].append(f"Wrong location: {file_path} (expected: {expected_path})")
    
    if validation_result['all_correct']:
        print("  ✓ All files validated successfully")
    else:
        print("  ✗ File validation issues found")
        if validation_result['missing_files']:
            print(f"    Missing: {len(validation_result['missing_files'])} files")
        if validation_result['wrong_location_files']:
            print(f"    Wrong location: {len(validation_result['wrong_location_files'])} files")
    
    return result

