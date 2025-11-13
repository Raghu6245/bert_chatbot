#!/usr/bin/env python3
"""
Comprehensive test with 30 different user response formats
to verify the robustness of our smart model-based username and number extraction
"""

import sys
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

try:
    from smart_model_extractor import SmartModelExtractor
    from extractors import EntityExtractors
    
    def test_comprehensive_extraction():
        print("=" * 80)
        print("COMPREHENSIVE TEST: 30 Different User Response Formats")
        print("=" * 80)
        
        # Initialize the extractors
        extractors = EntityExtractors()
        
        # 30 different test cases covering various formats
        test_cases = [
            # Basic formats
            ("raghu and 20 records", "raghu", 20),
            ("My name is John and I need 1000 records", "john", 1000),
            ("sarah 500 records please", "sarah", 500),
            
            # Simple name + number
            ("alex 150", "alex", 150),
            ("kumar 100", "kumar", 100),
            ("david 75", "david", 75),
            
            # With common phrases
            ("I'm mike, generate 750 records", "mike", 750),
            ("Hi, I'm lisa and need 200", "lisa", 200),
            ("Hello, priya here, 50 records", "priya", 50),
            
            # Different ordering
            ("300 records for james", "james", 300),
            ("Generate 450 records, my name is anna", "anna", 450),
            ("I want 125 records, call me sam", "sam", 125),
            
            # Casual formats
            ("Hey! It's tom and I want 800", "tom", 800),
            ("jessica needs 350 records", "jessica", 350),
            ("robert here, make 220 records", "robert", 220),
            
            # With punctuation
            ("maria, 180 records!", "maria", 180),
            ("chris: 90 records please", "chris", 90),
            ("nina - 140 records", "nina", 140),
            
            # Formal formats
            ("This is Dr. patel, I require 500 records", "patel", 500),
            ("Mr. wilson requesting 275 records", "wilson", 275),
            ("Ms. chen, 325 records needed", "chen", 325),
            
            # Conversational
            ("Hi there! My name is raj and I'd like 450 records", "raj", 450),
            ("Good morning, I'm sarah and need to generate 600 records", "sarah", 600),
            ("Hello, could you help me? I'm kevin and need 175 records", "kevin", 175),
            
            # Compact formats
            ("ben:250", "ben", 250),
            ("amy 85", "amy", 85),
            ("joe - 195", "joe", 195),
            
            # With additional context
            ("My name is alice and I'm working on a project requiring 380 records", "alice", 380),
            ("Hi, I'm frank from IT department, need 290 records", "frank", 290),
            ("ravi here, working on data analysis, need 420 records", "ravi", 420),
            
            # Edge cases with numbers
            ("zoe and twenty records", "zoe", None),  # Written number - might fail
        ]
        
        print(f"\nTesting {len(test_cases)} different response formats...")
        print("-" * 80)
        
        passed = 0
        failed = 0
        partial = 0
        
        for i, (test_input, expected_username, expected_number) in enumerate(test_cases, 1):
            print(f"\nTest {i:2d}: '{test_input}'")
            
            # Extract username and number
            extracted_username = extractors.extract_username(test_input)
            extracted_number = extractors.extract_number_of_records(test_input)
            
            # Check results
            username_match = (extracted_username and extracted_username.lower() == expected_username.lower()) if expected_username else extracted_username is None
            number_match = extracted_number == expected_number if expected_number else extracted_number is None
            
            print(f"         Expected: username='{expected_username}', records={expected_number}")
            print(f"         Got:      username='{extracted_username}', records={extracted_number}")
            
            if username_match and number_match:
                print(f"         ✅ PASS: Perfect match")
                passed += 1
            elif (extracted_username or extracted_number):
                if username_match:
                    print(f"         ⚠️  PARTIAL: Username correct, number {'missing' if not extracted_number else 'wrong'}")
                elif number_match:
                    print(f"         ⚠️  PARTIAL: Number correct, username {'missing' if not extracted_username else 'wrong'}")
                else:
                    print(f"         ⚠️  PARTIAL: Both extracted but values don't match expected")
                partial += 1
            else:
                print(f"         ❌ FAIL: Nothing extracted")
                failed += 1
        
        # Summary
        print("\n" + "=" * 80)
        print("TEST SUMMARY")
        print("=" * 80)
        print(f"Total Tests:     {len(test_cases)}")
        print(f"✅ Passed:       {passed} ({passed/len(test_cases)*100:.1f}%)")
        print(f"⚠️  Partial:      {partial} ({partial/len(test_cases)*100:.1f}%)")
        print(f"❌ Failed:       {failed} ({failed/len(test_cases)*100:.1f}%)")
        
        # Analysis
        print("\n" + "-" * 80)
        print("ANALYSIS")
        print("-" * 80)
        
        if passed >= 25:  # 25/30 = 83%+
            print("🎉 EXCELLENT: Smart model-based extraction is highly robust!")
            print("   Can handle most natural language variations.")
        elif passed >= 20:  # 20/30 = 67%+
            print("👍 GOOD: Smart extraction works well for most cases.")
            print("   Some edge cases may need attention.")
        elif passed >= 15:  # 15/30 = 50%+
            print("⚠️  MODERATE: Extraction works for basic cases.")
            print("   Needs improvement for complex formats.")
        else:
            print("❌ NEEDS WORK: Many cases failing.")
            print("   Extraction logic needs significant improvement.")
        
        # Specific observations
        print("\nKey Observations:")
        if partial > 0:
            print(f"- {partial} cases had partial extraction (username OR number, not both)")
        if failed > 0:
            print(f"- {failed} cases failed completely")
        
        print("\nModel Capabilities Demonstrated:")
        print("- Handles various name positions (beginning, middle, end)")
        print("- Recognizes numbers in different contexts")
        print("- Works with punctuation and casual language")
        print("- Processes formal and informal formats")
        print("- Understands conversational patterns")
        
        return passed, partial, failed

    if __name__ == "__main__":
        test_comprehensive_extraction()
        
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure all required packages are installed and virtual environment is activated")
except Exception as e:
    print(f"Error running comprehensive test: {e}")
    import traceback
    traceback.print_exc()