#!/usr/bin/env python3
"""
Final Performance and Accuracy Test
==================================

Tests the smart model-based extractor with various real-world user inputs
"""

import sys
import os
import time

# Add the bert_chatbot directory to the path
sys.path.insert(0, os.path.dirname(__file__))

try:
    from extractors import EntityExtractors
    from config import *
    
    def test_smart_model_integration():
        """Test the integrated smart model extractor"""
        extractor = EntityExtractors()
        
        # Real-world test cases from various user input styles
        test_cases = [
            {
                "input": "i needs 50 contracts for arizona and 50 for colorado, for gneder willgo with 100 for male, 100 for fepoc standard self+family, for member age i need 100 for over65",
                "expected_fields": ["states", "gender", "enrollment", "member_age"]
            },
            {
                "input": "distribute 25 arizona, 25 colorado, 25 california, 25 texas, all 100 male, fepoc standard self family 100, over 65 years 100",
                "expected_fields": ["states", "gender", "enrollment", "member_age"]
            },
            {
                "input": "I need 50 contracts for Arizona state and 50 for Colorado state, gender should be 100 male, enrollment type FEPOC standard self plus family for 100 records, member age over 65 for 100 contracts",
                "expected_fields": ["states", "gender", "enrollment", "member_age"]
            },
            {
                "input": "50 for AZ, 50 for CO, 100 male, 100 fepoc self family, 100 over65",
                "expected_fields": ["states", "gender", "enrollment", "member_age"]
            }
        ]
        
        print("Smart Model Integration Test:")
        print("=" * 70)
        
        total_tests = len(test_cases)
        successful_tests = 0
        total_time = 0
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\nTest {i}: {test_case['input'][:60]}...")
            
            start_time = time.time()
            result = extractor.extract_complex_distributions(test_case['input'])
            end_time = time.time()
            
            elapsed = end_time - start_time
            total_time += elapsed
            
            print(f"⏱️  Time: {elapsed:.3f}s")
            print(f"📊 Result: {result}")
            
            # Check if all expected fields were extracted
            found_fields = list(result.keys())
            missing_fields = [f for f in test_case['expected_fields'] if f not in found_fields]
            
            if not missing_fields:
                print("✅ SUCCESS: All expected fields extracted!")
                successful_tests += 1
            else:
                print(f"⚠️  PARTIAL: Missing {missing_fields}")
        
        # Summary
        print("\n" + "=" * 70)
        print("SUMMARY:")
        print(f"✅ Successful tests: {successful_tests}/{total_tests}")
        print(f"⏱️  Average time: {total_time/total_tests:.3f}s")
        print(f"🚀 Success rate: {(successful_tests/total_tests)*100:.1f}%")
        
        if successful_tests == total_tests:
            print("\n🎉 PERFECT! All tests passed!")
        elif successful_tests >= total_tests * 0.8:
            print("\n✅ GOOD! Most tests passed!")
        else:
            print("\n⚠️  NEEDS IMPROVEMENT")
    
    def test_edge_cases():
        """Test edge cases and unusual inputs"""
        extractor = EntityExtractors()
        
        edge_cases = [
            "arizona 50 colorado 50 male 100 fepoc 100 over65 100",  # No connecting words
            "50-50 split between AZ and CO, 100 males, fepoc self+family, over 65",  # Different format
            "I want: AZ=50, CO=50, Male=100, FEPOC Standard Self+Family=100, Over65=100",  # Key-value format
        ]
        
        print("\nEdge Cases Test:")
        print("=" * 50)
        
        for i, test_input in enumerate(edge_cases, 1):
            print(f"\nEdge Case {i}: {test_input}")
            result = extractor.extract_complex_distributions(test_input)
            print(f"Result: {result}")
            
            if result and len(result) >= 3:
                print("✅ Handled successfully!")
            else:
                print("⚠️  Needs improvement")
    
    if __name__ == "__main__":
        test_smart_model_integration()
        test_edge_cases()
        
        print("\n🏁 Testing completed!")

except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure you're running this from the correct directory with venv activated")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()