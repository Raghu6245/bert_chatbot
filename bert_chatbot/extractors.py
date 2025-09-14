"""
Unified Entity Extractors for BERT Chatbot
==========================================

This module consolidates all entity extraction functionality,
combining the best of both basic and advanced extractors.
"""

import re
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import logging

from config import *
from utils import (
    clean_username, extract_percentages, extract_numbers, 
    extract_dates, normalize_text, validate_percentage_dict,
    get_state_abbreviation, merge_dicts, extract_key_value_pairs
)


class EntityExtractors:
    """
    Unified entity extraction class that combines regex patterns
    with NLP model capabilities when available.
    """
    
    def __init__(self, chatbot_instance=None):
        self.chatbot = chatbot_instance
        self.logger = logging.getLogger(__name__)
        
    def extract_username(self, text: str) -> Optional[str]:
        """Extract username using hierarchical approach: NLP -> Regex."""
        try:
            # Level 1: Try spaCy preprocessing if available
            if self.chatbot and hasattr(self.chatbot, 'nlp'):
                spacy_result = self.chatbot.preprocess_with_spacy(text)
                for person in spacy_result.get("persons", []):
                    clean_name = clean_username(person)
                    if clean_name:
                        return clean_name
            
            # Level 2: Try BERT NER if available
            if self.chatbot and hasattr(self.chatbot, 'ner_model'):
                ner_entities = self.chatbot.extract_entities_with_ner(text)
                for person in ner_entities.get("PERSON", []):
                    clean_name = clean_username(person)
                    if clean_name:
                        return clean_name
            
            # Level 3: Regex patterns fallback
            patterns = [
                r"(?:name is|i'm|i am|call me)\s+(\w+)",
                r"my name is\s+(\w+)",
                r"(?:hi|hello),?\s+i'?m\s+(\w+)",
                r"(\w+)\s+here",
                r"this is\s+(\w+)"
            ]
            
            text_lower = normalize_text(text)
            for pattern in patterns:
                match = re.search(pattern, text_lower)
                if match:
                    clean_name = clean_username(match.group(1))
                    if clean_name:
                        return clean_name
            
            return None
        except Exception as e:
            self.logger.error(f"Error extracting username: {e}")
            return None
    
    def extract_number_of_records(self, text: str) -> Optional[int]:
        """Extract number of records using enhanced pattern matching."""
        try:
            # Level 1: spaCy number extraction if available
            if self.chatbot and hasattr(self.chatbot, 'nlp'):
                spacy_result = self.chatbot.preprocess_with_spacy(text)
                numbers = spacy_result.get("numbers", [])
                if numbers:
                    # Return the first reasonable number (> 0, < 1M)
                    for num in numbers:
                        if 1 <= num <= 1000000:
                            return num
            
            # Level 2: Enhanced regex patterns
            patterns = [
                r"(?:generate|create|make|need)\s+(\d+)",
                r"(\d+)\s+records?",
                r"records?\s*:?\s*(\d+)",
                r"count\s*:?\s*(\d+)",
                r"total\s*:?\s*(\d+)"
            ]
            
            text_lower = normalize_text(text)
            for pattern in patterns:
                match = re.search(pattern, text_lower)
                if match:
                    try:
                        num = int(match.group(1))
                        if 1 <= num <= 1000000:
                            return num
                    except ValueError:
                        continue
            
            # Level 3: Extract any reasonable number
            numbers = extract_numbers(text)
            for num in numbers:
                if 1 <= num <= 1000000:
                    return num
            
            return None
        except Exception as e:
            self.logger.error(f"Error extracting number of records: {e}")
            return None
    
    def extract_state_percentages(self, text: str) -> Dict[str, int]:
        """Extract state percentage distributions."""
        try:
            result = {}
            text_lower = normalize_text(text)
            
            # Level 1: Try semantic similarity if available
            if self.chatbot and hasattr(self.chatbot, 'sentence_model'):
                # Use advanced extraction from chatbot
                pass
            
            # Level 2: Enhanced pattern matching
            # Multiple patterns to handle different formats
            patterns = [
                r'([a-zA-Z\s]+?)\s+(\d+)%',  # "texas 25%"
                r'(\w+)\s*:\s*(\d+)%',       # "texas: 25%"
                r'(\w+)\s+(\d+)%',           # "texas 25%"
                r'([a-zA-Z\s]+?)\s*(\d+)\s*%',  # with spaces
            ]
            
            for pattern in patterns:
                matches = re.findall(pattern, text_lower)
                
                for state_name, percentage in matches:
                    state_name = state_name.strip().rstrip(',').rstrip()
                    state_abbr = get_state_abbreviation(state_name, STATE_MAPPINGS)
                    
                    if state_abbr:
                        try:
                            result[state_abbr] = int(percentage)
                        except ValueError:
                            continue
            
            # Also try splitting by common delimiters
            if not result:
                # Split by comma and parse each part
                parts = re.split(r'[,;]', text_lower)
                for part in parts:
                    part = part.strip()
                    # Look for "state percentage%" pattern in each part
                    match = re.search(r'([a-zA-Z\s]+?)\s*(\d+)%?', part)
                    if match:
                        state_name = match.group(1).strip()
                        try:
                            percentage = int(match.group(2))
                            state_abbr = get_state_abbreviation(state_name, STATE_MAPPINGS)
                            if state_abbr:
                                result[state_abbr] = percentage
                        except ValueError:
                            continue
            
            return validate_percentage_dict(result)
        except Exception as e:
            self.logger.error(f"Error extracting state percentages: {e}")
            return {}
    
    def extract_gender_percentages(self, text: str) -> Dict[str, int]:
        """Extract gender percentage distributions."""
        try:
            result = {}
            text_lower = normalize_text(text)
            
            # Gender patterns
            gender_patterns = {
                'male': r'(?:male|men|man)\s*:?\s*(\d+)%?',
                'female': r'(?:female|women|woman)\s*:?\s*(\d+)%?'
            }
            
            for gender, pattern in gender_patterns.items():
                match = re.search(pattern, text_lower)
                if match:
                    try:
                        result[gender.capitalize()] = int(match.group(1))
                    except ValueError:
                        continue
            
            # If only one gender specified, assume the other is the remainder
            if len(result) == 1:
                gender, percentage = list(result.items())[0]
                other_gender = "Female" if gender == "Male" else "Male"
                if percentage < 100:
                    result[other_gender] = 100 - percentage
            
            return validate_percentage_dict(result)
        except Exception as e:
            self.logger.error(f"Error extracting gender percentages: {e}")
            return {"Male": 50, "Female": 50}  # Default
    
    def extract_enrollment_data(self, text: str) -> Dict[str, int]:
        """Extract enrollment type distributions."""
        try:
            result = {}
            text_lower = normalize_text(text)
            
            # Create mapping for common variations
            enrollment_variations = {
                # FEPOC variations
                "fepoc standard family": "FEPOC Standard-Self + Family",
                "fepoc standard self family": "FEPOC Standard-Self + Family", 
                "fepoc standard self + family": "FEPOC Standard-Self + Family",
                "fepoc standard": "FEPOC Standard-Self Only",
                "fepoc standard self only": "FEPOC Standard-Self Only",
                "fepoc standard only": "FEPOC Standard-Self Only",
                "fepoc basic family": "FEPOC Basic-Self + Family",
                "fepoc basic self family": "FEPOC Basic-Self + Family",
                "fepoc basic self + family": "FEPOC Basic-Self + Family", 
                "fepoc basic": "FEPOC Basic-Self Only",
                "fepoc basic self only": "FEPOC Basic-Self Only",
                "fepoc basic only": "FEPOC Basic-Self Only",
                "basic self only": "FEPOC Basic-Self Only",
                "basic only": "FEPOC Basic-Self Only",
                "standard family": "FEPOC Standard-Self + Family",
                "standard only": "FEPOC Standard-Self Only",
                # FEHB variations
                "fehb blue cross basic": "FEHB Blue Cross Basic",
                "fehb blue cross standard": "FEHB Blue Cross Standard",
                "fehb high": "FEHB High Option",
                "fehb high option": "FEHB High Option",
                "fehb standard": "FEHB Standard Option",
                "fehb standard option": "FEHB Standard Option",
                # GEHA variations
                "geha high": "GEHA High",
                "geha standard": "GEHA Standard",
                # Kaiser variations
                "kaiser high": "Kaiser High",
                "kaiser standard": "Kaiser Standard",
            }
            
            # Level 1: Try semantic similarity matching if available
            if self.chatbot and hasattr(self.chatbot, 'sentence_model'):
                similarities = {}
                for enrollment_type in ALL_ENROLLMENT_TYPES:
                    similarity = self.chatbot.calculate_semantic_similarity(text, enrollment_type)
                    similarities[enrollment_type] = similarity
                
                # Find best matches above threshold
                for enrollment_type, similarity in similarities.items():
                    if similarity > 0.6:  # Good match threshold
                        # Extract percentage for this type
                        percentage_match = re.search(rf'{re.escape(enrollment_type.lower())}.*?(\d+)%', text_lower)
                        if percentage_match:
                            result[enrollment_type] = int(percentage_match.group(1))
            
            # Level 2: Check for common variations with percentages
            parts = re.split(r'[,;]', text_lower)
            for part in parts:
                part = part.strip()
                # Look for percentage in this part
                percentage_match = re.search(r'(\d+)%?', part)
                if percentage_match:
                    percentage = int(percentage_match.group(1))
                    
                    # Check if any variation matches this part
                    for variation, enrollment_type in enrollment_variations.items():
                        if variation in part:
                            result[enrollment_type] = percentage
                            break
            
            # Level 3: Enhanced regex patterns for exact matches
            if not result:
                for enrollment_type in ALL_ENROLLMENT_TYPES:
                    enrollment_lower = enrollment_type.lower()
                    
                    patterns = [
                        rf'{re.escape(enrollment_lower)}[\s\-\:]*(\d+)%',
                        rf'{re.escape(enrollment_lower)}\s+(\d+)%?',
                        rf'(\d+)%?\s+{re.escape(enrollment_lower)}'
                    ]
                    
                    for pattern in patterns:
                        match = re.search(pattern, text_lower)
                        if match:
                            try:
                                percentage = int(match.group(1))
                                if 0 <= percentage <= 100:
                                    result[enrollment_type] = percentage
                                    break
                            except ValueError:
                                continue
            
            return validate_percentage_dict(result)
        except Exception as e:
            self.logger.error(f"Error extracting enrollment data: {e}")
            return {}
    
    def extract_effective_date(self, text: str) -> Optional[str]:
        """Extract effective date from text."""
        try:
            dates = extract_dates(text)
            if dates:
                return dates[0]  # Return first valid date
            
            # Try natural language date extraction if spaCy available
            if self.chatbot and hasattr(self.chatbot, 'nlp'):
                spacy_result = self.chatbot.preprocess_with_spacy(text)
                dates = spacy_result.get("dates", [])
                if dates:
                    return dates[0]
            
            return None
        except Exception as e:
            self.logger.error(f"Error extracting effective date: {e}")
            return None
    
    def extract_member_age_data(self, text: str) -> Dict[str, Dict[str, int]]:
        """Extract member age distributions."""
        try:
            result = {}
            text_lower = normalize_text(text)
            
            # Age category patterns
            age_patterns = {
                'over_65': r'(?:over|above)\s*65\s*:?\s*(\d+)%?',
                'under_65': r'(?:under|below)\s*65\s*:?\s*(\d+)%?',
                'over_26': r'(?:over|above)\s*26\s*:?\s*(\d+)%?',
                'under_26': r'(?:under|below)\s*26\s*:?\s*(\d+)%?'
            }
            
            for category, pattern in age_patterns.items():
                match = re.search(pattern, text_lower)
                if match:
                    try:
                        percentage = int(match.group(1))
                        # Map to expected format
                        if category.startswith('over_65'):
                            result['OVER65'] = {'percentage': percentage}
                        elif category.startswith('under_65'):
                            result['UNDER65'] = {'percentage': percentage}
                        elif category.startswith('over_26'):
                            result['OVER26'] = {'percentage': percentage}
                        elif category.startswith('under_26'):
                            result['UNDER26'] = {'percentage': percentage}
                    except ValueError:
                        continue
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting member age data: {e}")
            return {}
    
    def extract_child_type_data(self, text: str) -> Dict[str, int]:
        """Extract child type distributions."""
        try:
            result = {}
            text_lower = normalize_text(text)
            
            for natural_lang, child_type in CHILD_TYPE_MAPPINGS.items():
                pattern = rf'{re.escape(natural_lang)}\s*:?\s*(\d+)%?'
                match = re.search(pattern, text_lower)
                if match:
                    try:
                        result[child_type] = int(match.group(1))
                    except ValueError:
                        continue
            
            return validate_percentage_dict(result)
        except Exception as e:
            self.logger.error(f"Error extracting child type data: {e}")
            return {}
    
    def extract_spouse_age_data(self, text: str) -> Dict[str, int]:
        """Extract spouse age distributions."""
        try:
            result = {}
            text_lower = normalize_text(text)
            
            for natural_lang, spouse_type in SPOUSE_AGE_MAPPINGS.items():
                pattern = rf'{re.escape(natural_lang)}\s*:?\s*(\d+)%?'
                match = re.search(pattern, text_lower)
                if match:
                    try:
                        result[spouse_type] = int(match.group(1))
                    except ValueError:
                        continue
            
            return validate_percentage_dict(result)
        except Exception as e:
            self.logger.error(f"Error extracting spouse age data: {e}")
            return {}
    
    def extract_optional_entries(self, text: str) -> Dict[str, str]:
        """Extract optional entry preferences."""
        try:
            result = {}
            text_lower = normalize_text(text)
            
            # Common optional fields
            optional_fields = ['email', 'phone', 'address', 'ssn', 'id']
            
            for field in optional_fields:
                # Look for "field yes/no" patterns
                yes_pattern = rf'{field}\s*:?\s*(?:yes|y|true|include|add)'
                no_pattern = rf'{field}\s*:?\s*(?:no|n|false|exclude|skip)'
                
                if re.search(yes_pattern, text_lower):
                    result[field] = "Y"
                elif re.search(no_pattern, text_lower):
                    result[field] = "N"
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting optional entries: {e}")
            return {}
    
    def extract_country_data(self, text: str) -> Dict[str, str]:
        """Extract country preferences."""
        try:
            result = {}
            text_lower = normalize_text(text)
            
            # Check country mappings
            for natural_name, country_code in COUNTRY_MAPPINGS.items():
                yes_pattern = rf'{re.escape(natural_name)}\s*:?\s*(?:yes|y|true|include)'
                no_pattern = rf'{re.escape(natural_name)}\s*:?\s*(?:no|n|false|exclude)'
                
                if re.search(yes_pattern, text_lower):
                    result[country_code] = "Y"
                elif re.search(no_pattern, text_lower):
                    result[country_code] = "N"
                elif natural_name in text_lower:
                    result[country_code] = "Y"  # Default to yes if mentioned
            
            # Check direct country codes
            for country_code in COUNTRY_OPTIONS:
                if country_code.lower() in text_lower:
                    result[country_code] = "Y"
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting country data: {e}")
            return {}
    
    def extract_city_zip_data(self, text: str) -> Dict[str, str]:
        """Extract city and zip code information."""
        try:
            result = {}
            
            # Extract zip codes (5 digit patterns)
            zip_pattern = r'\b(\d{5})\b'
            zip_matches = re.findall(zip_pattern, text)
            if zip_matches:
                result['zip'] = zip_matches[0]
            
            # Extract city names (capitalize words before zip codes or states)
            city_pattern = r'([A-Za-z\s]+?)\s+(?:\d{5}|[A-Z]{2})'
            city_matches = re.findall(city_pattern, text)
            if city_matches:
                result['city'] = city_matches[0].strip().title()
            
            # Extract state from context
            state_abbr = get_state_abbreviation(text, STATE_MAPPINGS)
            if state_abbr:
                result['state'] = state_abbr
            else:
                result['state'] = 'US'  # Default
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting city/zip data: {e}")
            return {}
