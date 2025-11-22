import os
import sys
import subprocess
from pathlib import Path
from sw_testing.test_runner import run_all_tests

def main():
    print("="*80)
    print("COMPREHENSIVE SYSTEM TEST SUITE")
    print("="*80)
    print()
    
    test_results_dir = Path('test_results')
    test_results_dir.mkdir(exist_ok=True)
    
    result = run_all_tests(test_results_dir)
    
    print()
    print("="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    if result['status'] == 'success':
        print("✅ SUCCESS: All tests passed. All files created in correct locations.")
        return 0
    elif result['status'] == 'partial':
        print("⚠️  PARTIAL: Some files created, but locations may be incorrect.")
        print("\nIssues found:")
        for issue in result.get('issues', []):
            print(f"  - {issue}")
        return 1
    else:
        print("❌ FAILURE: Tests failed. Missing files or crashes occurred.")
        print("\nIssues found:")
        for issue in result.get('issues', []):
            print(f"  - {issue}")
        if result.get('errors'):
            print("\nErrors:")
            for error in result['errors']:
                print(f"  - {error}")
        return 2

if __name__ == '__main__':
    sys.exit(main())

