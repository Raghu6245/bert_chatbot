"""
Test Suite for BERT Chatbot Entity Extractors
=============================================

This file contains tests for the entity extraction functions
to ensure they work correctly with various natural language inputs.
"""

import sys
import os

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from entity_extractors import EntityExtractors

def test_username_extraction():
    """Test username extraction from various inputs."""
    extractor = EntityExtractors()
    
    test_cases = [
        ("my name is john123", "john123"),
        ("I am sarah", "sarah"),
        ("call me alex", "alex"),
        ("username is mike456", "mike456"),
        ("sai", "sai"),
        ("sai is my name", "sai"),
        ("it's bob", "bob"),
        ("name: charlie", "charlie"),
    ]
    
    print("Testing Username Extraction:")
    for input_text, expected in test_cases:
        result = extractor.extract_username(input_text)
        status = "✅" if result == expected else "❌"
        print(f"{status} '{input_text}' -> '{result}' (expected: '{expected}')")
    print()

def test_number_extraction():
    """Test number of records extraction."""
    extractor = EntityExtractors()
    
    test_cases = [
        ("i need 100 records", 100),
        ("44 records", 44),
        ("i require 50 records", 50),
        ("generate 75 records", 75),
        ("want 200 records", 200),
        ("150", 150),
    ]
    
    print("Testing Number of Records Extraction:")
    for input_text, expected in test_cases:
        result = extractor.extract_number_of_records(input_text)
        status = "✅" if result == expected else "❌"
        print(f"{status} '{input_text}' -> {result} (expected: {expected})")
    print()

def test_state_percentage_extraction():
    """Test state percentage extraction."""
    extractor = EntityExtractors()
    
    test_cases = [
        ("california 50% and texas 50%", {"CA": 50, "TX": 50}),
        ("ca with 60% and ny 40%", {"CA": 60, "NY": 40}),
        ("virginia 30%, georgia 30%, and florida 40%", {"VA": 30, "GA": 30, "FL": 40}),
        ("CA: 25% TX: 25% FL: 50%", {"CA": 25, "TX": 25, "FL": 50}),
    ]
    
    print("Testing State Percentage Extraction:")
    for input_text, expected in test_cases:
        result = extractor.extract_state_percentages(input_text)
        status = "✅" if result == expected else "❌"
        print(f"{status} '{input_text}' -> {result}")
        print(f"   Expected: {expected}")
    print()

def test_gender_percentage_extraction():
    """Test gender percentage extraction."""
    extractor = EntityExtractors()
    
    test_cases = [
        ("male 60% female 40%", {"Male": 60, "Female": 40}),
        ("men with 70% and women 30%", {"Male": 70, "Female": 30}),
        ("male 50%, female 45%, empty 5%", {"Male": 50, "Female": 45, "Empty": 5}),
    ]
    
    print("Testing Gender Percentage Extraction:")
    for input_text, expected in test_cases:
        result = extractor.extract_gender_percentages(input_text)
        status = "✅" if result == expected else "❌"
        print(f"{status} '{input_text}' -> {result}")
        print(f"   Expected: {expected}")
    print()

def test_member_age_extraction():
    """Test member age data extraction."""
    extractor = EntityExtractors()
    
    test_cases = [
        ("over65 30% under65 70%", {"over65": {"type": "bracket", "percentage": 30}, "under65": {"type": "bracket", "percentage": 70}}),
        ("seniors with 25% and younger 75%", {"over65": {"type": "bracket", "percentage": 25}, "under65": {"type": "bracket", "percentage": 75}}),
        ("any age 100%", {"Any": {"type": "age", "percentage": 100, "age": 25}}),
    ]
    
    print("Testing Member Age Data Extraction:")
    for input_text, expected in test_cases:
        result = extractor.extract_member_age_data(input_text)
        status = "✅" if result == expected else "❌"
        print(f"{status} '{input_text}' -> {result}")
        print(f"   Expected: {expected}")
    print()

def run_all_tests():
    """Run all entity extraction tests."""
    print("=" * 60)
    print("BERT Chatbot Entity Extractor Tests")
    print("=" * 60)
    print()
    
    test_username_extraction()
    test_number_extraction()
    test_state_percentage_extraction()
    test_gender_percentage_extraction()
    test_member_age_extraction()
    
    print("=" * 60)
    print("Tests completed!")
    print("=" * 60)

if __name__ == "__main__":
    run_all_tests()
