#!/usr/bin/env python3
"""
Analyze current NLP model usage in the extractors
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def analyze_nlp_usage():
    """Analyze how NLP models are currently being used."""
    print("🔍 CURRENT NLP MODEL USAGE ANALYSIS")
    print("=" * 60)
    
    usage_map = {
        "extract_username": {
            "spacy": "✅ Level 1: Extract PERSON entities from spaCy",
            "bert_ner": "✅ Level 2: Extract PERSON entities from BERT NER", 
            "regex": "✅ Level 3: Fallback to regex patterns",
            "verdict": "GOOD - Uses NLP models before regex"
        },
        "extract_number_of_records": {
            "spacy": "✅ Level 1: Extract numbers using spaCy",
            "bert_ner": "❌ Not used",
            "regex": "✅ Level 2: Fallback to regex patterns", 
            "verdict": "GOOD - Uses spaCy before regex"
        },
        "extract_environment": {
            "spacy": "❌ Not used",
            "bert_ner": "❌ Not used",
            "regex": "✅ Only regex patterns",
            "verdict": "BASIC - Pure regex"
        },
        "extract_usertype": {
            "spacy": "❌ Not used", 
            "bert_ner": "❌ Not used",
            "regex": "✅ Only regex patterns",
            "verdict": "BASIC - Pure regex"
        },
        "extract_complex_distributions": {
            "spacy": "❌ Not used",
            "bert_ner": "❌ Not used", 
            "regex": "✅ Only regex patterns",
            "verdict": "BASIC - Pure regex (MAIN EXTRACTION METHOD)"
        },
        "extract_field_updates": {
            "spacy": "❌ Not used",
            "bert_ner": "❌ Not used",
            "regex": "✅ Only regex patterns", 
            "verdict": "BASIC - Pure regex (FIELD UPDATES)"
        },
        "_extract_states_from_complex_text": {
            "spacy": "❌ Not used",
            "bert_ner": "❌ Not used",
            "regex": "✅ Only regex patterns",
            "verdict": "BASIC - Pure regex"
        },
        "_extract_gender_from_complex_text": {
            "spacy": "❌ Not used",
            "bert_ner": "❌ Not used", 
            "regex": "✅ Only regex patterns",
            "verdict": "BASIC - Pure regex"
        },
        "extract_enrollment_data": {
            "spacy": "❌ Not used",
            "bert_ner": "❌ Not used",
            "sentence_transformers": "✅ Uses semantic similarity!",
            "regex": "✅ Combined with fuzzy matching",
            "verdict": "GOOD - Uses Sentence Transformers for semantic matching"
        }
    }
    
    print("\n📊 METHOD-BY-METHOD ANALYSIS:")
    print("-" * 60)
    
    advanced_count = 0
    basic_count = 0
    
    for method, details in usage_map.items():
        print(f"\n🔧 {method}:")
        print(f"   spaCy: {details['spacy']}")
        print(f"   BERT NER: {details['bert_ner']}")
        if 'sentence_transformers' in details:
            print(f"   Sentence Transformers: {details['sentence_transformers']}")
        print(f"   Regex: {details['regex']}")
        print(f"   📋 Verdict: {details['verdict']}")
        
        if "GOOD" in details['verdict']:
            advanced_count += 1
        else:
            basic_count += 1
    
    print("\n" + "=" * 60)
    print("🎯 SUMMARY:")
    print(f"   Advanced NLP Methods: {advanced_count}")
    print(f"   Basic Regex Methods: {basic_count}")
    
    print(f"\n🔍 KEY FINDINGS:")
    print("   ✅ GOOD: Username extraction uses spaCy + BERT NER")
    print("   ✅ GOOD: Number extraction uses spaCy")
    print("   ✅ GOOD: Enrollment uses Sentence Transformers")
    print("   ❌ MISSED: Field updates (your main issue) is pure regex")
    print("   ❌ MISSED: Complex distributions is pure regex")
    print("   ❌ MISSED: States/gender extraction is pure regex")
    
    print(f"\n💡 OPPORTUNITY:")
    print("   🎯 The MAIN extraction methods are not using your advanced models!")
    print("   🎯 Field updates (where you had issues) is pure regex")
    print("   🎯 Complex distributions (main parser) is pure regex")

def show_enhancement_potential():
    """Show what could be enhanced."""
    print("\n" + "=" * 60)
    print("🚀 ENHANCEMENT POTENTIAL")
    print("=" * 60)
    
    enhancements = [
        {
            "method": "extract_field_updates",
            "current": "Pure regex pattern matching",
            "enhanced": "spaCy verb/intent detection + BERT NER + Sentence similarity",
            "benefit": "Better natural language understanding for field changes"
        },
        {
            "method": "_extract_states_from_complex_text", 
            "current": "Regex patterns for states and numbers",
            "enhanced": "spaCy location entity extraction + smart parsing",
            "benefit": "Better handling of location variations"
        },
        {
            "method": "_extract_gender_from_complex_text",
            "current": "Regex patterns for gender terms", 
            "enhanced": "BERT NER + semantic similarity for gender terms",
            "benefit": "Handle more gender expression variations"
        },
        {
            "method": "extract_complex_distributions",
            "current": "Calls individual regex-based methods",
            "enhanced": "Orchestrate NLP-enhanced methods",
            "benefit": "Overall more robust parsing"
        }
    ]
    
    for i, enhancement in enumerate(enhancements, 1):
        print(f"\n{i}. 🔧 {enhancement['method']}:")
        print(f"   Current: {enhancement['current']}")
        print(f"   Enhanced: {enhancement['enhanced']}")
        print(f"   Benefit: {enhancement['benefit']}")

if __name__ == "__main__":
    analyze_nlp_usage()
    show_enhancement_potential()