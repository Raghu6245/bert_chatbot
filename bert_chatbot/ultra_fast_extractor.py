"""
Ultra-Fast Distribution Extractor
=================================

Optimized for speed while handling any user input format
Uses lightweight models and smart regex patterns
"""

import re
import time
from typing import Dict, List, Tuple, Optional
import logging

class UltraFastExtractor:
    """
    Ultra-fast extractor that can handle any user format
    Optimized for sub-100ms performance
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Pre-compiled regex patterns for speed
        self.number_pattern = re.compile(r'\b(\d+)\b')
        self.state_patterns = self._compile_state_patterns()
        self.gender_patterns = self._compile_gender_patterns()
        self.enrollment_patterns = self._compile_enrollment_patterns()
        self.age_patterns = self._compile_age_patterns()
        self.dependent_patterns = self._compile_dependent_patterns()
        self.spouse_patterns = self._compile_spouse_patterns()
    
    def _compile_state_patterns(self):
        """Pre-compile state recognition patterns"""
        states = {
            "arizona": "AZ", "az": "AZ",
            "colorado": "CO", "co": "CO", 
            "california": "CA", "ca": "CA",
            "texas": "TX", "tx": "TX",
            "florida": "FL", "fl": "FL"
        }
        
        patterns = {}
        for state_name, abbr in states.items():
            # More flexible patterns:
            # "50 arizona", "50 for arizona", "50 contracts for arizona" 
            # "arizona 50", "arizona: 50"
            patterns[abbr] = re.compile(
                rf'\b(?:(\d+)(?:\s+(?:contracts?\s+)?(?:for\s+)?){state_name}|'
                rf'{state_name}(?:\s*:?\s*)?(\d+))\b', 
                re.IGNORECASE
            )
        return patterns
    
    def _compile_gender_patterns(self):
        """Pre-compile gender recognition patterns"""
        return {
            "Male": re.compile(r'\b(?:(\d+)(?:\s+(?:for|contracts?)?\s*)?(?:male|man|men)|(?:male|man|men)(?:\s*:?\s*)?(\d+))\b', re.IGNORECASE),
            "Female": re.compile(r'\b(?:(\d+)(?:\s+(?:for|contracts?)?\s*)?(?:female|woman|women)|(?:female|woman|women)(?:\s*:?\s*)?(\d+))\b', re.IGNORECASE)
        }
    
    def _compile_enrollment_patterns(self):
        """Pre-compile enrollment recognition patterns"""
        return {
            "FEPOC Standard-Self + Family": re.compile(
                r'\b(?:(\d+)(?:\s+(?:for|contracts?)?\s*)?(?:fepoc|fep)(?:\s+standard)?(?:\s+self)?(?:\s*[\+&]?\s*family)|'
                r'(?:fepoc|fep)(?:\s+standard)?(?:\s+self)?(?:\s*[\+&]?\s*family)(?:\s*:?\s*)?(\d+))\b', 
                re.IGNORECASE
            )
        }
    
    def _compile_age_patterns(self):
        """Pre-compile age recognition patterns"""
        return {
            "over65": re.compile(r'\b(?:(\d+)(?:\s+(?:for|contracts?)?\s*)?(?:over|above)\s*65|(?:over|above)\s*65(?:\s*:?\s*)?(\d+))\b', re.IGNORECASE),
            "under65": re.compile(r'\b(?:(\d+)(?:\s+(?:for|contracts?)?\s*)?(?:under|below)\s*65|(?:under|below)\s*65(?:\s*:?\s*)?(\d+))\b', re.IGNORECASE)
        }
    
    def _compile_dependent_patterns(self):
        """Pre-compile dependent recognition patterns"""
        return {
            "CHILD_MINOR": re.compile(r'\b(?:(\d+)(?:\s+(?:for|contracts?)?\s*)?(?:child|children|kids?|dependents?|minor)|(?:child|children|kids?|dependents?|minor)(?:\s*:?\s*)?(\d+))\b', re.IGNORECASE)
        }
    
    def _compile_spouse_patterns(self):
        """Pre-compile spouse recognition patterns"""
        return {
            "SPOUSE_OVER_65": re.compile(r'\b(?:(\d+)(?:\s+(?:for|contracts?)?\s*)?spouse|spouse(?:\s*:?\s*)?(\d+))\b', re.IGNORECASE)
        }
    
    def extract_all_fast(self, text: str) -> Dict[str, Dict]:
        """
        Ultra-fast extraction that handles ANY user format
        
        Examples:
        - "50 arizona 50 colorado 100 male fepoc standard self family 100 over65"
        - "arizona: 50, colorado: 50, male 100, fepoc self+family 100, over 65: 100"
        - "i need 50 for arizona and 50 for colorado, 100 contracts for male"
        """
        start_time = time.time()
        
        result = {}
        text_clean = text.lower().strip()
        
        # Extract each field type using compiled patterns
        states = self._extract_states_fast(text_clean)
        if states: result["states"] = states
        
        gender = self._extract_gender_fast(text_clean)
        if gender: result["gender"] = gender
        
        enrollment = self._extract_enrollment_fast(text_clean)
        if enrollment: result["enrollment"] = enrollment
        
        member_age = self._extract_member_age_fast(text_clean)
        if member_age: result["member_age"] = member_age
        
        dependents = self._extract_dependents_fast(text_clean)
        if dependents: result["dependents"] = dependents
        
        spouse = self._extract_spouse_fast(text_clean)
        if spouse: result["spouse"] = spouse
        
        end_time = time.time()
        self.logger.info(f"⚡ Ultra-fast extraction: {(end_time - start_time)*1000:.1f}ms")
        
        return result
    
    def _extract_states_fast(self, text: str) -> Dict[str, int]:
        """Extract state distributions using compiled patterns"""
        result = {}
        
        for state_abbr, pattern in self.state_patterns.items():
            match = pattern.search(text)
            if match:
                # Get the number from either capturing group
                number = int(match.group(1) or match.group(2))
                result[state_abbr] = number
        
        return result
    
    def _extract_gender_fast(self, text: str) -> Dict[str, int]:
        """Extract gender distributions using compiled patterns"""
        result = {}
        
        for gender, pattern in self.gender_patterns.items():
            match = pattern.search(text)
            if match:
                number = int(match.group(1) or match.group(2))
                result[gender] = number
        
        return result
    
    def _extract_enrollment_fast(self, text: str) -> Dict[str, int]:
        """Extract enrollment distributions using compiled patterns"""
        result = {}
        
        for enrollment_type, pattern in self.enrollment_patterns.items():
            match = pattern.search(text)
            if match:
                number = int(match.group(1) or match.group(2))
                result[enrollment_type] = number
        
        return result
    
    def _extract_member_age_fast(self, text: str) -> Dict[str, int]:
        """Extract member age distributions using compiled patterns"""
        result = {}
        
        for age_category, pattern in self.age_patterns.items():
            match = pattern.search(text)
            if match:
                number = int(match.group(1) or match.group(2))
                result[age_category] = number
        
        return result
    
    def _extract_dependents_fast(self, text: str) -> Dict[str, int]:
        """Extract dependent distributions using compiled patterns"""
        result = {}
        
        for dependent_type, pattern in self.dependent_patterns.items():
            match = pattern.search(text)
            if match:
                number = int(match.group(1) or match.group(2))
                result[dependent_type] = number
        
        return result
    
    def _extract_spouse_fast(self, text: str) -> Dict[str, int]:
        """Extract spouse distributions using compiled patterns"""
        result = {}
        
        for spouse_type, pattern in self.spouse_patterns.items():
            match = pattern.search(text)
            if match:
                number = int(match.group(1) or match.group(2))
                result[spouse_type] = number
        
        return result


# Test the ultra-fast extractor
def test_ultra_fast_extractor():
    """Test the ultra-fast extractor with various formats"""
    extractor = UltraFastExtractor()
    
    test_cases = [
        "50 arizona 50 colorado 100 male fepoc standard self family 100 over65",
        "arizona: 50, colorado: 50, male 100, fepoc self+family 100, over 65: 100", 
        "i need 50 for arizona and 50 for colorado, 100 contracts for male, enrollment fepoc standard self family 100, member age over65 100",
        "50 contracts for arizona, 50 for colorado, 100 male, 100 fepoc self family, 100 over 65"
    ]
    
    print("Testing Ultra-Fast Extractor:")
    print("=" * 60)
    
    for i, test_input in enumerate(test_cases, 1):
        print(f"\nTest {i}: {test_input}")
        result = extractor.extract_all_fast(test_input)
        print(f"Result: {result}")
        
        # Check completeness
        expected_fields = ["states", "gender", "enrollment", "member_age"]
        found_fields = list(result.keys())
        missing = [f for f in expected_fields if f not in found_fields]
        
        if missing:
            print(f"⚠️  Missing: {missing}")
        else:
            print("✅ All core fields extracted!")

if __name__ == "__main__":
    test_ultra_fast_extractor()