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
    get_state_abbreviation
)


class EntityExtractors:
    """
    Unified entity extraction class that combines regex patterns
    with NLP model capabilities when available.
    """
    
    def __init__(self, chatbot_instance=None):
        self.chatbot = chatbot_instance
        self.logger = logging.getLogger(__name__)
        
        # Initialize smart model-based extractor
        try:
            from smart_model_extractor import SmartModelExtractor
            self.smart_extractor = SmartModelExtractor()
            self.logger.info("✅ Smart model extractor initialized")
        except Exception as e:
            self.logger.warning(f"Smart extractor not available: {e}")
            self.smart_extractor = None
        
        # Semantic field mappings for field name recognition
        self.field_semantic_map = {
            "states": ["states", "state", "location", "locations", "geography", "geographic", "region", "regions"],
            "gender": ["gender", "genders", "sex", "male", "female", "men", "women"],
            "enrollment": ["enrollment", "enrollments", "plan", "plans", "insurance", "coverage"],
            "member_age": ["age", "ages", "member age", "member ages", "demographics"],
            "dependents": ["dependents", "dependent", "children", "child", "kids", "family"],
            "spouse": ["spouse", "spouses", "partner", "partners", "married"]
        }
        
    def _nlp_detect_intent_verbs(self, text: str) -> List[str]:
        """Use spaCy to detect action verbs indicating intent to change/update."""
        try:
            if not self.chatbot or not hasattr(self.chatbot, 'nlp') or not self.chatbot.nlp:
                return []
            
            doc = self.chatbot.nlp(text)
            intent_verbs = []
            
            # Look for action verbs that indicate changes
            action_verbs = {"change", "update", "modify", "set", "adjust", "alter", "edit"}
            
            for token in doc:
                if token.pos_ == "VERB" and token.lemma_.lower() in action_verbs:
                    intent_verbs.append(token.lemma_.lower())
            
            return intent_verbs
        except Exception as e:
            self.logger.error(f"Error in NLP intent detection: {e}")
            return []
    
    def _nlp_extract_entities_by_type(self, text: str, entity_types: List[str]) -> Dict[str, List[str]]:
        """Use lightweight entity extraction for better performance."""
        try:
            entities = {ent_type: [] for ent_type in entity_types}
            
            # Only use spaCy if available and lightweight
            if self.chatbot and hasattr(self.chatbot, 'nlp') and self.chatbot.nlp:
                try:
                    doc = self.chatbot.nlp(text)
                    for ent in doc.ents:
                        if ent.label_ in ["GPE", "LOC"] and "LOCATION" in entity_types:
                            entities["LOCATION"].append(ent.text)
                        elif ent.label_ in ["PERSON"] and "PERSON" in entity_types:
                            entities["PERSON"].append(ent.text)
                        elif ent.label_ in ["CARDINAL", "QUANTITY"] and "NUMBER" in entity_types:
                            entities["NUMBER"].append(ent.text)
                except Exception:
                    # Skip NLP if it's too slow or fails
                    pass
            
            # Simple regex fallback for numbers
            if "NUMBER" in entity_types:
                import re
                numbers = re.findall(r'\b\d+\b', text)
                entities["NUMBER"].extend(numbers)
            
            # Remove duplicates and clean
            for ent_type in entities:
                entities[ent_type] = list(set([ent.strip() for ent in entities[ent_type] if ent.strip()]))
            
            return entities
        except Exception as e:
            self.logger.error(f"Error in NLP entity extraction: {e}")
            return {ent_type: [] for ent_type in entity_types}
    
    def _semantic_field_matching(self, text: str) -> List[str]:
        """Use optimized keyword matching to identify field names mentioned in text."""
        try:
            # Skip heavy NLP processing for performance, use direct keyword matching
            return self._keyword_field_matching(text)
        except Exception as e:
            self.logger.error(f"Error in semantic field matching: {e}")
            return self._keyword_field_matching(text)
    
    def _keyword_field_matching(self, text: str) -> List[str]:
        """Enhanced keyword-based field matching."""
        try:
            detected_fields = []
            text_lower = text.lower()
            
            # Enhanced field semantic map with more variations
            enhanced_field_map = {
                "states": ["states", "state", "location", "locations", "geography", "geographic", "region", "regions", "arizona", "colorado", "texas", "california"],
                "gender": ["gender", "genders", "sex", "male", "female", "men", "women", "man", "woman"],
                "enrollment": ["enrollment", "enrollments", "plan", "plans", "insurance", "coverage", "fepoc", "fep", "standard", "self family", "self+family"],
                "member_age": ["age", "ages", "member age", "member ages", "memberage", "member_age", "demographics", "over65", "under65", "over 65", "under 65"],
                "dependents": ["dependents", "dependent", "children", "child", "kids", "family", "minor", "childminor", "child minor"],
                "spouse": ["spouse", "spouses", "partner", "partners", "married", "wife", "husband"]
            }
            
            for field_name, variations in enhanced_field_map.items():
                for variation in variations:
                    if variation in text_lower:
                        if field_name not in detected_fields:
                            detected_fields.append(field_name)
                        break
            
            return detected_fields
        except Exception as e:
            self.logger.error(f"Error in keyword field matching: {e}")
            return []
    
    def _nlp_enhanced_number_extraction(self, text: str, context_hints: List[str] = None) -> List[Dict[str, Any]]:
        """Simplified number extraction with basic context."""
        try:
            import re
            numbers_with_context = []
            
            # Simple regex to find numbers with basic context
            pattern = r'(\d+)\s*(?:contracts?|records?)?'
            matches = re.finditer(pattern, text.lower())
            
            for match in matches:
                value = int(match.group(1))
                start_pos = max(0, match.start() - 50)
                end_pos = min(len(text), match.end() + 50)
                context = text[start_pos:end_pos].lower()
                
                number_info = {
                    "value": value,
                    "context": context.split(),
                    "position": match.start(),
                    "dependencies": []
                }
                numbers_with_context.append(number_info)
            
            return numbers_with_context
        except Exception as e:
            self.logger.error(f"Error in number extraction: {e}")
            return []
        
    def extract_username(self, text: str) -> Optional[str]:
        """Extract username using purely model-based approach."""
        try:
            # Use smart model-based extractor if available
            if self.smart_extractor:
                username = self.smart_extractor.extract_username_smart(text)
                if username:
                    clean_name = clean_username(username)
                    if clean_name:
                        self.logger.info(f"✅ Smart extractor found username: {clean_name}")
                        return clean_name
            
            # Fallback: Try spaCy preprocessing if available
            if self.chatbot and hasattr(self.chatbot, 'nlp'):
                spacy_result = self.chatbot.preprocess_with_spacy(text)
                for person in spacy_result.get("persons", []):
                    clean_name = clean_username(person)
                    if clean_name:
                        self.logger.info(f"✅ spaCy fallback found username: {clean_name}")
                        return clean_name
            
            # Final fallback: Try BERT NER if available
            if self.chatbot and hasattr(self.chatbot, 'ner_model'):
                ner_entities = self.chatbot.extract_entities_with_ner(text)
                for person in ner_entities.get("PERSON", []):
                    clean_name = clean_username(person)
                    if clean_name:
                        self.logger.info(f"✅ BERT NER fallback found username: {clean_name}")
                        return clean_name
            
            self.logger.warning(f"❌ No username found in: {text}")
            return None
        except Exception as e:
            self.logger.error(f"Error extracting username: {e}")
            return None
    
    def extract_username_with_validation(self, text: str) -> dict:
        """
        Extract username with dynamic validation to catch suspicious extractions.
        
        Returns: {
            "username": str or None,
            "needs_input": bool,
            "needs_confirmation": bool, 
            "validation_result": dict,
            "suggested_response": str
        }
        """
        try:
            # First, use QA model to detect the original name format the user provided
            qa_fallback_username = None
            qa_score = 0
            
            if self.smart_extractor and hasattr(self.smart_extractor, 'qa_pipeline') and self.smart_extractor.qa_pipeline:
                try:
                    # Ask what name the user mentioned
                    qa_result = self.smart_extractor.qa_pipeline(
                        question="What is the full name the person mentioned?",
                        context=text
                    )
                    
                    if qa_result['score'] > 0.3:  # Reasonable confidence
                        original_name = qa_result['answer'].strip()
                        qa_score = qa_result['score']
                        self.logger.info(f"QA detected original name: '{original_name}' (score: {qa_score:.3f})")
                        
                        # Check if the original name has format violations
                        if ' ' in original_name:
                            from utils import clean_username
                            cleaned_suggestion = clean_username(original_name)
                            if cleaned_suggestion:
                                return {
                                    "username": None,
                                    "needs_input": True,
                                    "needs_confirmation": False,
                                    "validation_result": None,
                                    "suggested_response": f"Username cannot contain spaces. Only letters and numbers are allowed. Please enter your name again (e.g., '{cleaned_suggestion}' would work)."
                                }
                        
                        # Check for special characters (excluding spaces which we already checked)
                        import re
                        if re.search(r'[^a-zA-Z0-9\s]', original_name):
                            from utils import clean_username
                            cleaned_suggestion = clean_username(original_name)
                            if cleaned_suggestion:
                                return {
                                    "username": None,
                                    "needs_input": True,
                                    "needs_confirmation": False,
                                    "validation_result": None,
                                    "suggested_response": f"Username cannot contain special characters. Only letters and numbers are allowed. Please enter your name again (e.g., '{cleaned_suggestion}' would work)."
                                }
                        
                        # If QA detected a valid alphanumeric name, set it as fallback
                        if original_name.isalnum() and len(original_name) > 1:
                            qa_fallback_username = original_name.lower()
                                
                except Exception as e:
                    self.logger.debug(f"QA format detection failed: {e}")
            
            # Proceed with normal extraction
            username = self.extract_username(text)
            
            # If normal extraction failed but QA found a valid username, use it
            if not username and qa_fallback_username:
                username = qa_fallback_username
                self.logger.info(f"✅ Using QA fallback username: {username}")
            
            # If normal extraction found something different than QA, and QA has high confidence, prefer QA
            if (username and qa_fallback_username and 
                username != qa_fallback_username and 
                qa_score > 0.8):
                self.logger.info(f"✅ Preferring high-confidence QA result '{qa_fallback_username}' over '{username}'")
                username = qa_fallback_username
            
            if not username:
                return {
                    "username": None,
                    "needs_input": True,
                    "needs_confirmation": False,
                    "validation_result": None,
                    "suggested_response": "Could you please tell me your name? (Use only letters and numbers, no spaces or special characters)"
                }
            
            # Apply dynamic validation using smart extractor
            if self.smart_extractor and hasattr(self.smart_extractor, 'validate_username_extraction_dynamic'):
                validation = self.smart_extractor.validate_username_extraction_dynamic(text, username)
                
                if validation["is_valid"]:
                    return {
                        "username": username,
                        "needs_input": False,
                        "needs_confirmation": False,
                        "validation_result": validation,
                        "suggested_response": f"Nice to meet you, {username}!"
                    }
                else:
                    # Determine response based on validation
                    if validation["suggested_action"] == "ask_for_name":
                        return {
                            "username": None,
                            "needs_input": True,
                            "needs_confirmation": False,
                            "validation_result": validation,
                            "suggested_response": "I couldn't clearly identify your name. Could you please tell me your name? (Use only letters and numbers, no spaces or special characters)"
                        }
                    else:  # ask_confirmation
                        # Try to suggest the correct name if we can detect it
                        suggested_name = self._extract_likely_correct_name(text, username)
                        if suggested_name and suggested_name != username:
                            return {
                                "username": None,
                                "needs_input": False,
                                "needs_confirmation": True,
                                "validation_result": validation,
                                "suggested_response": f"I think your name is '{suggested_name}' - is that correct?",
                                "suggested_name": suggested_name,
                                "extracted_name": username
                            }
                        else:
                            return {
                                "username": None,
                                "needs_input": False,
                                "needs_confirmation": True,
                                "validation_result": validation,
                                "suggested_response": f"Did you say your name is '{username}'?",
                                "suggested_name": username,
                                "extracted_name": username
                            }
            else:
                # Fallback: validation not available, proceed normally
                return {
                    "username": username,
                    "needs_input": False,
                    "needs_confirmation": False,
                    "validation_result": None,
                    "suggested_response": f"Nice to meet you, {username}!"
                }
                
        except Exception as e:
            self.logger.error(f"Error in extract_username_with_validation: {e}")
            # Safe fallback: ask for name input
            return {
                "username": None,
                "needs_input": True,
                "needs_confirmation": False,
                "validation_result": None,
                "suggested_response": "Could you please tell me your name? (Use only letters and numbers, no spaces or special characters)"
            }

    def validate_username_input(self, username_input: str) -> dict:
        """
        Validate direct username input for format compliance.
        
        Returns: {
            "valid": bool,
            "username": str or None,
            "needs_correction": bool,
            "feedback_message": str
        }
        """
        try:
            from utils import validate_username_format
            
            if not username_input or not username_input.strip():
                return {
                    "valid": False,
                    "username": None,
                    "needs_correction": True,
                    "feedback_message": "Username cannot be empty. Please provide your name using only letters and numbers, no spaces or special characters."
                }
            
            # Validate format
            format_validation = validate_username_format(username_input)
            
            if format_validation["needs_correction"]:
                return {
                    "valid": False,
                    "username": None,
                    "needs_correction": True,
                    "feedback_message": format_validation["feedback_message"]
                }
            else:
                return {
                    "valid": True,
                    "username": format_validation["cleaned"],
                    "needs_correction": False,
                    "feedback_message": f"Perfect! Username '{format_validation['cleaned']}' is valid."
                }
                
        except Exception as e:
            self.logger.error(f"Error in validate_username_input: {e}")
            return {
                "valid": False,
                "username": None,
                "needs_correction": True,
                "feedback_message": "Error validating username. Please try again with only letters and numbers."
            }

    def extract_environment_with_validation(self, text: str) -> dict:
        """
        Smart environment extraction with intelligent validation and confirmation.
        
        Returns: {
            "environment": str or None,
            "needs_input": bool,
            "needs_confirmation": bool,
            "validation_result": dict,
            "suggested_response": str
        }
        """
        try:
            # Use smart model-based extraction
            environment = self.smart_extractor.extract_environment_smart(text)
            
            # Also check if user accidentally provided usertype instead
            usertype = self.smart_extractor.extract_usertype_smart(text)
            
            if environment:
                # Validate against known environments
                valid_environments = ["V2", "F2", "G2"]
                if environment in valid_environments:
                    return {
                        "environment": environment,
                        "needs_input": False,
                        "needs_confirmation": False,
                        "validation_result": {"is_valid": True, "confidence": 0.9},
                        "suggested_response": f"Got it! Environment: {environment}"
                    }
                else:
                    # Environment detected but not valid
                    return {
                        "environment": None,
                        "needs_input": False,
                        "needs_confirmation": True,
                        "validation_result": {"is_valid": False, "confidence": 0.6},
                        "suggested_response": f"I detected '{environment}' as environment, but available options are: {', '.join(valid_environments)}. Which environment would you like?"
                    }
            elif usertype and usertype in ["Fepoc", "Non-Fepoc"]:
                # User provided usertype when asked for environment
                return {
                    "environment": None,
                    "needs_input": True,
                    "needs_confirmation": False,
                    "validation_result": {"is_valid": False, "confidence": 0.4},
                    "suggested_response": f"I see you mentioned '{usertype}' which is a user type. I need the **environment** (V2, F2, or G2). Which environment would you like?"
                }
            else:
                # No environment detected
                return {
                    "environment": None,
                    "needs_input": True,
                    "needs_confirmation": False,
                    "validation_result": {"is_valid": False, "confidence": 0.0},
                    "suggested_response": "I need the environment type. Available options are: V2, F2, G2. Which one would you like?"
                }
                
        except Exception as e:
            self.logger.error(f"Error in extract_environment_with_validation: {e}")
            return {
                "environment": None,
                "needs_input": True,
                "needs_confirmation": False,
                "validation_result": {"is_valid": False, "confidence": 0.0},
                "suggested_response": "Could you specify the environment? Available options are: V2, F2, G2."
            }

    def extract_usertype_with_validation(self, text: str) -> dict:
        """
        Smart usertype extraction with intelligent validation and confirmation.
        
        Returns: {
            "usertype": str or None,
            "needs_input": bool,
            "needs_confirmation": bool,
            "validation_result": dict,
            "suggested_response": str
        }
        """
        try:
            # Use smart model-based extraction
            usertype = self.smart_extractor.extract_usertype_smart(text)
            
            # Also check if user accidentally provided environment instead
            environment = self.smart_extractor.extract_environment_smart(text)
            
            if usertype:
                # Validate against known usertypes
                valid_usertypes = ["Fepoc", "Non-Fepoc"]
                if usertype in valid_usertypes:
                    return {
                        "usertype": usertype,
                        "needs_input": False,
                        "needs_confirmation": False,
                        "validation_result": {"is_valid": True, "confidence": 0.9},
                        "suggested_response": f"Got it! User Type: {usertype}"
                    }
                else:
                    # Usertype detected but not valid
                    return {
                        "usertype": None,
                        "needs_input": False,
                        "needs_confirmation": True,
                        "validation_result": {"is_valid": False, "confidence": 0.6},
                        "suggested_response": f"I detected '{usertype}' as user type, but available options are: {', '.join(valid_usertypes)}. Which user type would you like?"
                    }
            elif environment and environment in ["V2", "F2", "G2"]:
                # User provided environment when asked for usertype
                return {
                    "usertype": None,
                    "needs_input": True,
                    "needs_confirmation": False,
                    "validation_result": {"is_valid": False, "confidence": 0.4},
                    "suggested_response": f"I see you mentioned '{environment}' which is an environment. I need the **user type** (Fepoc or Non-Fepoc). Which user type would you like?"
                }
            else:
                # No usertype detected
                return {
                    "usertype": None,
                    "needs_input": True,
                    "needs_confirmation": False,
                    "validation_result": {"is_valid": False, "confidence": 0.0},
                    "suggested_response": "I need the user type. Available options are: Fepoc, Non-Fepoc. Which one would you like?"
                }
                
        except Exception as e:
            self.logger.error(f"Error in extract_usertype_with_validation: {e}")
            return {
                "usertype": None,
                "needs_input": True,
                "needs_confirmation": False,
                "validation_result": {"is_valid": False, "confidence": 0.0},
                "suggested_response": "Could you specify the user type? Available options are: Fepoc, Non-Fepoc."
            }

    # ========== STEP 3 MODEL-BASED VALIDATION METHODS (Following Step 2 Pattern) ==========
    
    def extract_states_with_validation(self, text: str, total_records: int = 100) -> dict:
        """
        Smart states extraction with intelligent validation and confirmation.
        Following Step 2's successful pattern for pure model-based extraction.
        
        Returns: {
            "states": dict or None,
            "needs_input": bool,
            "needs_confirmation": bool,
            "validation_result": dict,
            "suggested_response": str
        }
        """
        try:
            # Use smart model-based extraction
            states = self.smart_extractor.extract_states_smart(text) if self.smart_extractor else None
            
            if states and isinstance(states, dict):
                # Validate totals
                state_total = sum(states.values())
                if state_total == total_records:
                    return {
                        "states": states,
                        "needs_input": False,
                        "needs_confirmation": False,
                        "validation_result": {"is_valid": True, "confidence": 0.9},
                        "suggested_response": f"Got it! States: {states}"
                    }
                else:
                    # States detected but wrong totals
                    return {
                        "states": None,
                        "needs_input": False,
                        "needs_confirmation": True,
                        "validation_result": {"is_valid": False, "confidence": 0.6},
                        "suggested_response": f"I found states totaling {state_total}, but need {total_records}. Please provide state distributions that add up to {total_records}."
                    }
            else:
                # No states detected
                return {
                    "states": None,
                    "needs_input": True,
                    "needs_confirmation": False,
                    "validation_result": {"is_valid": False, "confidence": 0.0},
                    "suggested_response": f"I need state distributions that add up to {total_records}."
                }
                
        except Exception as e:
            self.logger.error(f"Error in extract_states_with_validation: {e}")
            return {
                "states": None,
                "needs_input": True,
                "needs_confirmation": False,
                "validation_result": {"is_valid": False, "confidence": 0.0},
                "suggested_response": f"Could you specify state distributions that add up to {total_records}?"
            }

    def extract_gender_with_validation(self, text: str, total_records: int = 100) -> dict:
        """
        Smart gender extraction with intelligent validation and confirmation.
        Following Step 2's successful pattern for pure model-based extraction.
        """
        try:
            # Use smart model-based extraction
            gender = self.smart_extractor.extract_gender_smart(text) if self.smart_extractor else None
            
            if gender and isinstance(gender, dict):
                # Validate totals
                gender_total = sum(gender.values())
                if gender_total == total_records:
                    return {
                        "gender": gender,
                        "needs_input": False,
                        "needs_confirmation": False,
                        "validation_result": {"is_valid": True, "confidence": 0.9},
                        "suggested_response": f"Got it! Gender: {gender}"
                    }
                else:
                    # Gender detected but wrong totals
                    return {
                        "gender": None,
                        "needs_input": False,
                        "needs_confirmation": True,
                        "validation_result": {"is_valid": False, "confidence": 0.6},
                        "suggested_response": f"I found gender totaling {gender_total}, but need {total_records}. Please provide gender distributions that add up to {total_records}."
                    }
            else:
                # No gender detected
                return {
                    "gender": None,
                    "needs_input": True,
                    "needs_confirmation": False,
                    "validation_result": {"is_valid": False, "confidence": 0.0},
                    "suggested_response": f"I need gender distributions that add up to {total_records}."
                }
                
        except Exception as e:
            self.logger.error(f"Error in extract_gender_with_validation: {e}")
            return {
                "gender": None,
                "needs_input": True,
                "needs_confirmation": False,
                "validation_result": {"is_valid": False, "confidence": 0.0},
                "suggested_response": f"Could you specify gender distributions that add up to {total_records}?"
            }

    def extract_enrollment_with_validation(self, text: str, total_records: int = 100) -> dict:
        """
        Smart enrollment extraction with intelligent validation and confirmation.
        Following Step 2's successful pattern for pure model-based extraction.
        """
        try:
            # Use smart model-based extraction
            enrollment = self.smart_extractor.extract_enrollment_smart(text) if self.smart_extractor else None
            
            if enrollment and isinstance(enrollment, dict):
                # Validate totals
                enrollment_total = sum(enrollment.values())
                if enrollment_total == total_records:
                    return {
                        "enrollment": enrollment,
                        "needs_input": False,
                        "needs_confirmation": False,
                        "validation_result": {"is_valid": True, "confidence": 0.9},
                        "suggested_response": f"Got it! Enrollment: {enrollment}"
                    }
                else:
                    # Enrollment detected but wrong totals
                    return {
                        "enrollment": None,
                        "needs_input": False,
                        "needs_confirmation": True,
                        "validation_result": {"is_valid": False, "confidence": 0.6},
                        "suggested_response": f"I found enrollment totaling {enrollment_total}, but need {total_records}. Please provide enrollment distributions that add up to {total_records}."
                    }
            else:
                # No enrollment detected
                return {
                    "enrollment": None,
                    "needs_input": True,
                    "needs_confirmation": False,
                    "validation_result": {"is_valid": False, "confidence": 0.0},
                    "suggested_response": f"I need enrollment distributions that add up to {total_records}."
                }
                
        except Exception as e:
            self.logger.error(f"Error in extract_enrollment_with_validation: {e}")
            return {
                "enrollment": None,
                "needs_input": True,
                "needs_confirmation": False,
                "validation_result": {"is_valid": False, "confidence": 0.0},
                "suggested_response": f"Could you specify enrollment distributions that add up to {total_records}?"
            }

    def extract_member_age_with_validation(self, text: str, total_records: int = 100) -> dict:
        """
        Smart member age extraction with intelligent validation and confirmation.
        Following Step 2's successful pattern for pure model-based extraction.
        """
        try:
            # Use smart model-based extraction
            member_age = self.smart_extractor.extract_member_age_smart(text) if self.smart_extractor else None
            
            if member_age and isinstance(member_age, dict):
                # Validate totals
                age_total = sum(member_age.values())
                if age_total == total_records:
                    return {
                        "member_age": member_age,
                        "needs_input": False,
                        "needs_confirmation": False,
                        "validation_result": {"is_valid": True, "confidence": 0.9},
                        "suggested_response": f"Got it! Member age: {member_age}"
                    }
                else:
                    # Member age detected but wrong totals
                    return {
                        "member_age": None,
                        "needs_input": False,
                        "needs_confirmation": True,
                        "validation_result": {"is_valid": False, "confidence": 0.6},
                        "suggested_response": f"I found member age totaling {age_total}, but need {total_records}. Please provide age distributions that add up to {total_records}."
                    }
            else:
                # No member age detected
                return {
                    "member_age": None,
                    "needs_input": True,
                    "needs_confirmation": False,
                    "validation_result": {"is_valid": False, "confidence": 0.0},
                    "suggested_response": f"I need member age distributions that add up to {total_records}."
                }
                
        except Exception as e:
            self.logger.error(f"Error in extract_member_age_with_validation: {e}")
            return {
                "member_age": None,
                "needs_input": True,
                "needs_confirmation": False,
                "validation_result": {"is_valid": False, "confidence": 0.0},
                "suggested_response": f"Could you specify member age distributions that add up to {total_records}?"
            }
    
    def _extract_likely_correct_name(self, text: str, extracted_name: str) -> Optional[str]:
        """Try to find the likely correct name when extraction seems wrong"""
        try:
            # Use QA model if available
            if self.smart_extractor and hasattr(self.smart_extractor, 'qa_pipeline') and self.smart_extractor.qa_pipeline:
                try:
                    result = self.smart_extractor.qa_pipeline(
                        question="What is the person's name in this text?",
                        context=text
                    )
                    if result["score"] > 0.6:  # High confidence
                        suggested = result["answer"].strip().lower()
                        if suggested != extracted_name.lower() and suggested.isalpha():
                            return suggested.capitalize()
                except Exception:
                    pass
            
            # Look for explicit name patterns
            import re
            patterns = [
                r"my name is (\w+)",
                r"i'm (\w+)",
                r"call me (\w+)",
                r"name's (\w+)"
            ]
            
            for pattern in patterns:
                match = re.search(pattern, text.lower())
                if match:
                    suggested = match.group(1)
                    if suggested != extracted_name.lower() and suggested.isalpha():
                        return suggested.capitalize()
            
            return None
            
        except Exception as e:
            self.logger.debug(f"Error finding correct name: {e}")
            return None

    def extract_number_of_records(self, text: str) -> Optional[int]:
        """Extract number of records using purely model-based approach."""
        try:
            # Use smart model-based extractor if available
            if self.smart_extractor:
                num_records = self.smart_extractor.extract_number_records_smart(text)
                if num_records:
                    self.logger.info(f"✅ Smart extractor found number: {num_records}")
                    return num_records
            
            # Fallback: spaCy number extraction if available
            if self.chatbot and hasattr(self.chatbot, 'nlp'):
                spacy_result = self.chatbot.preprocess_with_spacy(text)
                numbers = spacy_result.get("numbers", [])
                if numbers:
                    # Return the first reasonable number (> 0, < 1M)
                    for num in numbers:
                        if 1 <= num <= 1000000:
                            self.logger.info(f"✅ spaCy fallback found number: {num}")
                            return num
            
            # Final fallback: Extract any reasonable number
            numbers = extract_numbers(text)
            for num in numbers:
                if 1 <= num <= 1000000:
                    self.logger.info(f"✅ Basic extraction found number: {num}")
                    return num
            
            self.logger.warning(f"❌ No valid number found in: {text}")
            return None
        except Exception as e:
            self.logger.error(f"Error extracting number of records: {e}")
            return None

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
    
    def extract_environment(self, text: str) -> Optional[str]:
        """Extract environment from text (V2, F2, G2)."""
        try:
            text_lower = normalize_text(text)
            
            # Direct pattern matching
            env_patterns = [
                r'\b(v2|f2|g2)\b',
                r'environment\s*:?\s*(v2|f2|g2)',
                r'env\s*:?\s*(v2|f2|g2)'
            ]
            
            for pattern in env_patterns:
                match = re.search(pattern, text_lower)
                if match:
                    return match.group(1).upper()
            
            return None
        except Exception as e:
            self.logger.error(f"Error extracting environment: {e}")
            return None
    
    def extract_usertype(self, text: str) -> Optional[str]:
        """Extract user type from text (Fepoc, Non-Fepoc)."""
        try:
            text_lower = normalize_text(text)
            
            # Pattern matching for user types - check "non" patterns first
            if re.search(r'\b(?:non-fepoc|non fepoc|nonfepoc|non.*fepoc)\b', text_lower):
                return "Non-Fepoc"
            elif re.search(r'\b(?:fepoc|fep)\b', text_lower):
                return "Fepoc"
            
            return None
        except Exception as e:
            self.logger.error(f"Error extracting user type: {e}")
            return None
    
    def extract_complex_distributions(self, text: str) -> Dict[str, Dict]:
        """Smart model-based extraction for complex natural language distributions.
        
        Uses BERT QA models, spaCy NLP, and semantic understanding to extract 
        distributions from any natural language format.
        """
        try:
            # Only use smart model-based extraction (no regex fallbacks)
            if self.smart_extractor:
                result = self.smart_extractor.extract_smart(text)
                if result:
                    self.logger.info("✅ Using smart model extraction")
                    # Post-processing and validation
                    result = self._validate_and_clean_distributions(result, text)
                    return result
            
            # If smart extractor not available, return empty
            self.logger.warning("❌ Smart extractor not available")
            return {}
            
        except Exception as e:
            self.logger.error(f"Error extracting complex distributions: {e}")
            return {}
    
    def _extract_distributions_with_nlp(self, original_text: str, normalized_text: str) -> Dict[str, Dict]:
        """Use NLP models to extract distributions with semantic understanding."""
        try:
            result = {}
            
            # Step 1: Detect mentioned fields using semantic similarity
            detected_fields = self._semantic_field_matching(original_text)
            
            # Step 2: Extract entities and context
            entities = self._nlp_extract_entities_by_type(original_text, ["LOCATION", "PERSON", "NUMBER"])
            numbers_with_context = self._nlp_enhanced_number_extraction(original_text)
            
            # Step 3: Process each detected field with NLP context
            for field in detected_fields:
                field_data = None
                
                if field == "states":
                    field_data = self._nlp_extract_states_enhanced(original_text)
                elif field == "gender":
                    field_data = self._nlp_extract_gender_enhanced(original_text)
                elif field == "enrollment":
                    field_data = self._extract_enrollment_with_nlp_context(original_text, entities, numbers_with_context)
                elif field == "member_age":
                    field_data = self._extract_member_age_with_nlp_context(original_text, numbers_with_context)
                elif field == "dependents":
                    field_data = self._extract_dependents_with_nlp_context(original_text, numbers_with_context)
                elif field == "spouse":
                    field_data = self._extract_spouse_with_nlp_context(original_text, numbers_with_context)
                
                if field_data:
                    result[field] = field_data
            
            # Step 4: If no fields detected semantically, try broad entity analysis
            if not result:
                result = self._extract_distributions_from_entities(original_text, entities, numbers_with_context)
            
            return result
        except Exception as e:
            self.logger.error(f"Error in NLP distributions extraction: {e}")
            return {}
    
    def _extract_enrollment_with_nlp_context(self, text: str, entities: Dict, numbers_with_context: List) -> Dict[str, int]:
        """Extract enrollment with NLP context assistance."""
        try:
            # Use the existing enrollment extraction which already has NLP features
            return self.extract_enrollment_data(text)
        except Exception as e:
            self.logger.error(f"Error extracting enrollment with NLP context: {e}")
            return {}
    
    def _extract_member_age_with_nlp_context(self, text: str, numbers_with_context: List) -> Dict[str, int]:
        """Extract member age with direct extraction as primary method."""
        try:
            # Always use the direct member age extraction method first
            result = self._extract_member_age_from_complex_text(text)
            
            # If direct extraction found results, return them
            if result:
                return result
            
            # Fallback: Look for age-related terms in number contexts  
            age_indicators = ["over", "under", "above", "below", "older", "younger", "age", "years"]
            
            for num_info in numbers_with_context:
                context = " ".join(num_info["context"] + num_info.get("dependencies", []))
                
                # Check if this number is associated with age terms
                has_age_context = any(indicator in context for indicator in age_indicators)
                
                if has_age_context and 18 <= num_info["value"] <= 100:  # Reasonable age range
                    # Determine if it's over or under
                    if any(term in context for term in ["over", "above", "older"]):
                        result[f"over{num_info['value']}"] = num_info["value"]
                    elif any(term in context for term in ["under", "below", "younger"]):
                        result[f"under{num_info['value']}"] = num_info["value"]
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting member age with NLP context: {e}")
            return {}
    
    def _extract_dependents_with_nlp_context(self, text: str, numbers_with_context: List) -> Dict[str, int]:
        """Extract dependents with NLP context analysis."""
        try:
            result = {}
            
            # Look for dependent-related terms
            dependent_indicators = ["child", "children", "kids", "dependent", "dependents", "family"]
            
            for num_info in numbers_with_context:
                context = " ".join(num_info["context"] + num_info.get("dependencies", []))
                
                # Check if this number is associated with dependent terms
                has_dependent_context = any(indicator in context for indicator in dependent_indicators)
                
                if has_dependent_context and 1 <= num_info["value"] <= 100:
                    # Try to determine the type of dependent
                    if any(term in context for term in ["child", "children", "kids"]):
                        # Could enhance this further to detect age ranges
                        result["CHILD_UNDER13"] = num_info["value"]  # Default assumption
                    elif "dependent" in context:
                        result["DEPENDENT"] = num_info["value"]
            
            # Fallback to existing method
            if not result:
                result = self._extract_dependents_from_complex_text(text)
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting dependents with NLP context: {e}")
            return {}
    
    def _extract_spouse_with_nlp_context(self, text: str, numbers_with_context: List) -> Dict[str, int]:
        """Extract spouse with NLP context analysis."""
        try:
            result = {}
            
            # Look for spouse-related terms
            spouse_indicators = ["spouse", "spouses", "partner", "partners", "married", "wife", "husband"]
            
            for num_info in numbers_with_context:
                context = " ".join(num_info["context"] + num_info.get("dependencies", []))
                
                # Check if this number is associated with spouse terms
                has_spouse_context = any(indicator in context for indicator in spouse_indicators)
                
                if has_spouse_context and 1 <= num_info["value"] <= 100:
                    # Try to determine age category
                    if any(term in context for term in ["over", "above"]):
                        result["SPOUSE_OVER65"] = num_info["value"]
                    elif any(term in context for term in ["under", "below"]):
                        result["SPOUSE_UNDER65"] = num_info["value"]
                    else:
                        result["SPOUSE_OVER65"] = num_info["value"]  # Default assumption
            
            # Fallback to existing method
            if not result:
                result = self._extract_spouse_from_complex_text(text)
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting spouse with NLP context: {e}")
            return {}
    
    def _extract_distributions_from_entities(self, text: str, entities: Dict, numbers_with_context: List) -> Dict[str, Dict]:
        """Extract distributions by analyzing entities when no fields are detected."""
        try:
            result = {}
            
            # If we have locations, assume states distribution
            if entities.get("LOCATION"):
                states_data = self._nlp_extract_states_enhanced(text)
                if states_data:
                    result["states"] = states_data
            
            # Look for gender terms in the text
            gender_terms = ["male", "female", "men", "women", "man", "woman"]
            if any(term in text.lower() for term in gender_terms):
                gender_data = self._nlp_extract_gender_enhanced(text)
                if gender_data:
                    result["gender"] = gender_data
            
            # Look for enrollment terms
            enrollment_terms = ["fepoc", "fehb", "geha", "kaiser", "standard", "basic", "enrollment", "plan"]
            if any(term in text.lower() for term in enrollment_terms):
                enrollment_data = self.extract_enrollment_data(text)
                if enrollment_data:
                    result["enrollment"] = enrollment_data
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting distributions from entities: {e}")
            return {}
    
    def _extract_distributions_with_regex(self, text_lower: str, existing_result: Dict) -> Dict[str, Dict]:
        """Extract distributions using enhanced regex for fields not found by NLP."""
        try:
            result = {}
            
            # Only extract fields that weren't found by NLP
            if "states" not in existing_result:
                states = self._extract_states_from_complex_text(text_lower)
                if states:
                    result["states"] = states
            
            if "gender" not in existing_result:
                gender = self._extract_gender_from_complex_text(text_lower)
                if gender:
                    result["gender"] = gender
            
            if "enrollment" not in existing_result:
                enrollment = self._extract_enrollment_from_complex_text(text_lower)
                if enrollment:
                    result["enrollment"] = enrollment
            
            if "member_age" not in existing_result:
                member_age = self._extract_member_age_from_complex_text(text_lower)
                if member_age:
                    result["member_age"] = member_age
            
            if "dependents" not in existing_result:
                dependents = self._extract_dependents_from_complex_text(text_lower)
                if dependents:
                    result["dependents"] = dependents
            
            if "spouse" not in existing_result:
                spouse = self._extract_spouse_from_complex_text(text_lower)
                if spouse:
                    result["spouse"] = spouse
            
            return result
        except Exception as e:
            self.logger.error(f"Error in regex distributions extraction: {e}")
            return {}
    
    def _validate_and_clean_distributions(self, result: Dict, original_text: str) -> Dict[str, Dict]:
        """Validate and clean the extracted distributions."""
        try:
            cleaned_result = {}
            
            for field, data in result.items():
                if isinstance(data, dict) and data:
                    # Remove any obviously invalid entries
                    cleaned_data = {}
                    for key, value in data.items():
                        if isinstance(value, int) and value > 0:
                            cleaned_data[key] = value
                    
                    if cleaned_data:
                        cleaned_result[field] = cleaned_data
            
            return cleaned_result
        except Exception as e:
            self.logger.error(f"Error validating distributions: {e}")
            return result
            if spouse:
                result["spouse"] = spouse
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting complex distributions: {e}")
            return {}
    
    def _extract_states_from_complex_text(self, text: str) -> Dict[str, int]:
        """Enhanced state extraction using hierarchical approach."""
        try:
            # Level 1: Enhanced regex patterns (primary method)
            regex_result = self._extract_states_with_regex(text)
            if regex_result:
                return regex_result
            
            # Level 2: NLP-based extraction (fallback)
            return self._nlp_extract_states_enhanced(text)
        except Exception as e:
            self.logger.error(f"Error extracting states from complex text: {e}")
            return {}
    
    def _nlp_extract_states_enhanced(self, text: str) -> Dict[str, int]:
        """Use NLP models for enhanced state extraction."""
        try:
            result = {}
            
            # Extract location entities and numbers with context
            entities = self._nlp_extract_entities_by_type(text, ["LOCATION"])
            numbers_with_context = self._nlp_enhanced_number_extraction(text)
            
            # Process location entities
            locations = entities.get("LOCATION", [])
            used_numbers = set()  # Track which numbers have been assigned
            
            # Sort locations by their position in text to process them in order
            location_positions = []
            for location in locations:
                try:
                    text_words = text.lower().split()
                    location_words = location.lower().split()
                    for i, word in enumerate(text_words):
                        if word in location_words:
                            location_positions.append((i, location))
                            break
                except:
                    location_positions.append((float('inf'), location))
            
            # Sort by position
            location_positions.sort(key=lambda x: x[0])
            
            for _, location in location_positions:
                # Get state abbreviation
                state_abbr = get_state_abbreviation(location, STATE_MAPPINGS)
                if state_abbr:
                    # Find associated number using context and proximity (excluding used numbers)
                    available_numbers = [n for n in numbers_with_context if n["value"] not in used_numbers]
                    best_number = self._find_number_for_location(location, available_numbers, text)
                    if best_number is not None:
                        result[state_abbr] = best_number
                        used_numbers.add(best_number)
            
            # If NLP found partial results, try to enhance with dependency parsing
            if result and len(result) < 2:  # Likely missing some states
                additional_states = self._extract_additional_states_with_deps(text, result)
                result.update(additional_states)
            
            return result
        except Exception as e:
            self.logger.error(f"Error in NLP states extraction: {e}")
            return {}
    
    def _find_number_for_location(self, location: str, numbers_with_context: List, text: str) -> Optional[int]:
        """Find the most relevant number for a given location using context analysis."""
        try:
            location_lower = location.lower()
            best_number = None
            best_score = 0
            
            for num_info in numbers_with_context:
                # Skip unreasonable numbers
                if not (1 <= num_info["value"] <= 1000):
                    continue
                
                score = 0
                context = " ".join(num_info["context"] + num_info.get("dependencies", []))
                
                # Direct mention in context
                if location_lower in context:
                    score += 10
                
                # Partial word matches
                for word in location_lower.split():
                    if word in context:
                        score += 5
                
                # Proximity score (closer is better)
                text_words = text.lower().split()
                try:
                    location_pos = text_words.index(location_lower)
                    number_pos = text_words.index(str(num_info["value"]))
                    distance = abs(location_pos - number_pos)
                    if distance <= 5:  # Within 5 words
                        score += (6 - distance)
                except ValueError:
                    pass
                
                # Update best if this is better
                if score > best_score:
                    best_score = score
                    best_number = num_info["value"]
            
            return best_number if best_score > 0 else None
        except Exception as e:
            self.logger.error(f"Error finding number for location {location}: {e}")
            return None
    
    def _extract_additional_states_with_deps(self, text: str, existing_states: Dict) -> Dict[str, int]:
        """Use dependency parsing to find additional state-number relationships."""
        try:
            result = {}
            
            if not self.chatbot or not hasattr(self.chatbot, 'nlp') or not self.chatbot.nlp:
                return result
            
            doc = self.chatbot.nlp(text)
            
            # Look for compound state mentions and coordinated structures
            for token in doc:
                if token.text.lower() in [state.lower() for state in STATE_MAPPINGS.keys()]:
                    state_abbr = get_state_abbreviation(token.text, STATE_MAPPINGS)
                    if state_abbr and state_abbr not in existing_states:
                        # Look for numbers in coordination or nearby
                        for child in token.children:
                            if child.like_num and child.text.isdigit():
                                num = int(child.text)
                                if 1 <= num <= 1000:
                                    result[state_abbr] = num
                                    break
                        
                        # Look at coordinated elements
                        for sibling in token.head.children:
                            if sibling != token and sibling.like_num and sibling.text.isdigit():
                                num = int(sibling.text)
                                if 1 <= num <= 1000:
                                    result[state_abbr] = num
                                    break
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting additional states with dependencies: {e}")
            return {}
    
    def _extract_states_with_regex(self, text: str) -> Dict[str, int]:
        """Enhanced regex patterns for state extraction (primary method)."""
        try:
            result = {}
            text_lower = text.lower()
            
            # Enhanced patterns for state extraction with better context
            patterns = [
                # SPECIAL: Pattern for "for state1 number1 and state2 number2" - handles multiple states in one match
                r'for\s+([a-zA-Z\s]+?)\s+(\d+)\s+and\s+([a-zA-Z\s]+?)\s+(\d+)',
                # Pattern for "new york 40 and nevada 60" - multi-word states + numbers
                r'(?:^|,|\band\s+|across\s+)([a-zA-Z\s]{2,20}?)\s+(\d+)(?:\s*(?:and|,|$))',
                # Pattern for "50 contracts for virginia and 50 for missouri"
                r'(\d+)\s*(?:contract|contracts|records?)\s*(?:for|in)\s+([a-zA-Z\s]+?)(?:\s+and|\s*,|\s*$)',
                # Pattern for "50 for virginia and 50 for missouri"  
                r'(\d+)\s*(?:for|in)\s+([a-zA-Z\s]+?)(?:\s+and|\s*,|\s*$)',
                # Pattern for "virginia 50 and missouri 50"
                r'(?:^|,|\band\s+)([a-zA-Z\s]+?)\s+(\d+)(?:\s*contracts?|\s*records?)?(?=\s*(?:and|,|$))',
                # Pattern for "50 virginia and 50 missouri"
                r'(\d+)\s+([a-zA-Z\s]+?)(?:\s*contracts?|\s*records?)?(?=\s*(?:and|,|$))'
            ]
            
            for pattern in patterns:
                matches = re.findall(pattern, text_lower, re.IGNORECASE)
                for match in matches:
                    try:
                        # Handle special 4-group pattern (for state1 num1 and state2 num2)
                        if len(match) == 4:
                            state1, num1, state2, num2 = match
                            # Process first state-number pair
                            state1 = state1.strip()
                            state1 = re.sub(r'\b(and|or|the|for|in|of|across|distribute)\b', '', state1, flags=re.IGNORECASE).strip()
                            if state1 and int(num1) <= 200:
                                state_abbr1 = get_state_abbreviation(state1, STATE_MAPPINGS)
                                if state_abbr1:
                                    result[state_abbr1] = int(num1)
                            
                            # Process second state-number pair
                            state2 = state2.strip()
                            state2 = re.sub(r'\b(and|or|the|for|in|of|across|distribute)\b', '', state2, flags=re.IGNORECASE).strip()
                            if state2 and int(num2) <= 200:
                                state_abbr2 = get_state_abbreviation(state2, STATE_MAPPINGS)
                                if state_abbr2:
                                    result[state_abbr2] = int(num2)
                        # Handle regular 2-group patterns
                        elif len(match) == 2:
                            if match[0].isdigit():  # Number first, then state
                                count, state_name = int(match[0]), match[1].strip()
                            else:  # State first, then number
                                state_name, count = match[0].strip(), int(match[1])
                            
                            # Clean up state name - remove common words but preserve multi-word states
                            state_name = re.sub(r'\b(and|or|the|for|in|of|across|distribute|states|state)\b', '', state_name, flags=re.IGNORECASE).strip()
                            
                            # Skip if this looks like it might be age or other numeric data
                            if count > 200 or 'over' in state_name.lower() or 'under' in state_name.lower():
                                continue
                            
                            # Skip empty state names or very short ones (except known abbreviations)
                            if not state_name or (len(state_name) < 2 and state_name.upper() not in STATE_MAPPINGS):
                                continue
                                
                            state_abbr = get_state_abbreviation(state_name, STATE_MAPPINGS)
                            if state_abbr:
                                result[state_abbr] = count
                        else:
                            continue
                    except (ValueError, IndexError):
                        continue
            
            return result
        except Exception as e:
            self.logger.error(f"Error in regex states extraction: {e}")
            return {}
    
    def _extract_gender_from_complex_text(self, text: str) -> Dict[str, int]:
        """Enhanced gender extraction using NLP models before regex fallback."""
        try:
            # Level 1: NLP-based extraction
            nlp_result = self._nlp_extract_gender_enhanced(text)
            if nlp_result:
                return nlp_result
            
            # Level 2: Enhanced regex patterns (fallback)
            return self._extract_gender_with_regex(text)
        except Exception as e:
            self.logger.error(f"Error extracting gender from complex text: {e}")
            return {}
    
    def _nlp_extract_gender_enhanced(self, text: str) -> Dict[str, int]:
        """Use NLP models for enhanced gender extraction."""
        try:
            result = {}
            
            # Extract numbers with context for gender analysis
            numbers_with_context = self._nlp_enhanced_number_extraction(text)
            
            # Use semantic similarity for gender term detection
            gender_terms = self._extract_gender_terms_with_similarity(text)
            
            # Process each number and find its gender context
            for num_info in numbers_with_context:
                # Skip unreasonable numbers
                if not (1 <= num_info["value"] <= 1000):
                    continue
                
                context = " ".join(num_info["context"] + num_info.get("dependencies", []))
                
                # Analyze context for gender indicators
                gender = self._analyze_context_for_gender(context, gender_terms, text)
                if gender and gender not in result:
                    result[gender] = num_info["value"]
            
            # Use dependency parsing for better gender-number relationships
            if len(result) < 2:  # Try to find both male and female
                additional_gender = self._extract_gender_with_dependencies(text, result)
                result.update(additional_gender)
            
            return result
        except Exception as e:
            self.logger.error(f"Error in NLP gender extraction: {e}")
            return {}
    
    def _extract_gender_terms_with_similarity(self, text: str) -> Dict[str, List[str]]:
        """Extract gender-related terms using semantic similarity."""
        try:
            if not self.chatbot or not hasattr(self.chatbot, 'sentence_model') or not self.chatbot.sentence_model:
                return {"male": ["male", "men", "man"], "female": ["female", "women", "woman"]}
            
            gender_base_terms = {
                "male": ["male", "men", "man", "masculine", "gentleman", "guys"],
                "female": ["female", "women", "woman", "feminine", "lady", "ladies", "gals"]
            }
            
            detected_terms = {"male": [], "female": []}
            text_words = text.lower().split()
            
            for gender, base_terms in gender_base_terms.items():
                for word in text_words:
                    for base_term in base_terms:
                        similarity = self.chatbot.calculate_semantic_similarity(word, base_term)
                        if similarity > 0.7:  # High similarity threshold
                            if word not in detected_terms[gender]:
                                detected_terms[gender].append(word)
            
            # Add base terms as fallback
            for gender, base_terms in gender_base_terms.items():
                detected_terms[gender].extend(base_terms)
            
            return detected_terms
        except Exception as e:
            self.logger.error(f"Error extracting gender terms with similarity: {e}")
            return {"male": ["male", "men", "man"], "female": ["female", "women", "woman"]}
    
    def _analyze_context_for_gender(self, context: str, gender_terms: Dict[str, List[str]], full_text: str) -> Optional[str]:
        """Analyze context to determine gender using enhanced logic."""
        try:
            context_lower = context.lower()
            
            # Check for male indicators with priority scoring
            male_score = 0
            female_score = 0
            
            for term in gender_terms.get("male", []):
                if term in context_lower:
                    male_score += 2 if term in ["male", "men"] else 1
            
            for term in gender_terms.get("female", []):
                if term in context_lower:
                    female_score += 2 if term in ["female", "women"] else 1
            
            # Return the gender with higher score, or None if tied/no score
            if male_score > female_score:
                return "Male"
            elif female_score > male_score:
                return "Female"
            
            return None
        except Exception as e:
            self.logger.error(f"Error analyzing context for gender: {e}")
            return None
    
    def _extract_gender_with_dependencies(self, text: str, existing_gender: Dict) -> Dict[str, int]:
        """Use dependency parsing to find additional gender-number relationships."""
        try:
            result = {}
            
            if not self.chatbot or not hasattr(self.chatbot, 'nlp') or not self.chatbot.nlp:
                return result
            
            doc = self.chatbot.nlp(text)
            
            # Look for gender terms and their numerical relationships
            gender_keywords = {
                "male": ["male", "men", "man", "masculine"],
                "female": ["female", "women", "woman", "feminine"]
            }
            
            for token in doc:
                token_lower = token.text.lower()
                
                # Check if this token is a gender term
                detected_gender = None
                for gender, keywords in gender_keywords.items():
                    if token_lower in keywords:
                        detected_gender = gender.title()
                        break
                
                if detected_gender and detected_gender not in existing_gender:
                    # Look for numbers in dependency relations
                    for child in token.children:
                        if child.like_num and child.text.isdigit():
                            num = int(child.text)
                            if 1 <= num <= 1000:
                                result[detected_gender] = num
                                break
                    
                    # Look at parent and sibling relationships
                    if detected_gender not in result:
                        for sibling in token.head.children:
                            if sibling != token and sibling.like_num and sibling.text.isdigit():
                                num = int(sibling.text)
                                if 1 <= num <= 1000:
                                    result[detected_gender] = num
                                    break
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting gender with dependencies: {e}")
            return {}
    
    def _extract_gender_with_regex(self, text: str) -> Dict[str, int]:
        """Enhanced regex patterns for gender extraction (fallback method)."""
        try:
            result = {}
            
            # Enhanced gender patterns with better context
            patterns = [
                r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?(?:male|men|man)(?:s?)(?:\s+and|\s*,|\s*$)',
                r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?(?:female|women|woman)(?:s?)(?:\s+and|\s*,|\s*$)',
                r'(?:male|men|man)(?:s?)\s*(\d+)(?:\s*contracts?)?',
                r'(?:female|women|woman)(?:s?)\s*(\d+)(?:\s*contracts?)?'
            ]
            
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    try:
                        count = int(match) if isinstance(match, str) else int(match[0])
                        
                        # Skip if this looks like age data
                        if count > 200:
                            continue
                            
                        if any(keyword in pattern.lower() for keyword in ['male', 'men', 'man']):
                            if 'female' not in pattern.lower():  # Avoid matching "female"
                                result['Male'] = count
                        if any(keyword in pattern.lower() for keyword in ['female', 'women', 'woman']):
                            result['Female'] = count
                    except (ValueError, IndexError):
                        continue
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting gender with regex: {e}")
            return {}
    
    def _extract_enrollment_from_complex_text(self, text: str) -> Dict[str, int]:
        """Extract enrollment distributions from complex text."""
        try:
            result = {}
            
            # Look for enrollment keywords with counts
            enrollment_keywords = {
                'fep standard self family': 'FEPOC Standard-Self + Family',
                'fep standard family': 'FEPOC Standard-Self + Family',
                'standard self family': 'FEPOC Standard-Self + Family',
                'standard family': 'FEPOC Standard-Self + Family',
                'fep standard': 'FEPOC Standard-Self Only',
                'standard only': 'FEPOC Standard-Self Only',
                'basic family': 'FEPOC Basic-Self + Family',
                'basic only': 'FEPOC Basic-Self Only',
            }
            
            for keyword, enrollment_type in enrollment_keywords.items():
                pattern = rf'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?{re.escape(keyword)}'
                match = re.search(pattern, text)
                if match:
                    result[enrollment_type] = int(match.group(1))
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting enrollment from complex text: {e}")
            return {}
    
    def _extract_member_age_from_complex_text(self, text: str) -> Dict[str, int]:
        """Extract member age distributions from complex text."""
        try:
            result = {}
            text_lower = text.lower()
            
            # Simple and direct patterns that match user's input style
            # Pattern: "for member age i need 100 contracts for over65"
            # Pattern: "member age 100 for over65"
            # Pattern: "100 for over65"
            patterns = [
                # Direct member age mentions with explicit structure
                r'(?:for\s+)?member\s*age.*?(\d+)\s*(?:contracts?\s*)?(?:for\s*)?over\s*65',
                r'(?:for\s+)?member\s*age.*?(\d+)\s*(?:contracts?\s*)?(?:for\s*)?under\s*65',
                r'(?:for\s+)?member\s*age.*?(\d+)\s*(?:contracts?\s*)?(?:for\s*)?over\s*26',
                r'(?:for\s+)?member\s*age.*?(\d+)\s*(?:contracts?\s*)?(?:for\s*)?under\s*26',
                
                # Reverse pattern: "100 for over65" when member age is mentioned in context
                r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?over\s*65',
                r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?under\s*65',
                r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?over\s*26',
                r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?under\s*26'
            ]
            
            # Check if member age is mentioned in the text
            has_member_age_context = 'member age' in text_lower or 'memberage' in text_lower or 'member_age' in text_lower
            
            for i, pattern in enumerate(patterns):
                # For patterns 4+ (general age patterns), only match if member age is mentioned OR no child/spouse context
                if i >= 4:
                    has_conflicting_context = any(word in text_lower for word in ['child', 'spouse', 'dependent', 'family'])
                    if not has_member_age_context and has_conflicting_context:
                        continue
                
                match = re.search(pattern, text_lower)
                if match:
                    count = int(match.group(1))
                    
                    # Determine age category based on pattern
                    if 'over' in pattern and '65' in pattern:
                        result['over65'] = count
                    elif 'under' in pattern and '65' in pattern:
                        result['under65'] = count
                    elif 'over' in pattern and '26' in pattern:
                        result['over26'] = count
                    elif 'under' in pattern and '26' in pattern:
                        result['under26'] = count
                    
                    # Break after first successful match to avoid duplicates
                    break
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting member age from complex text: {e}")
            return {}
    
    def _extract_dependents_from_complex_text(self, text: str) -> Dict[str, int]:
        """Extract dependent distributions from complex text."""
        try:
            result = {}
            
            # Dependent patterns with better specificity
            patterns = [
                # Pattern for "for dependents 100 contracts for child under13"
                r'(?:dependents.*?)(\d+)\s*(?:contracts?\s*)?(?:for\s*)?child(?:ren)?\s*under\s*13',
                r'(?:dependents.*?)(\d+)\s*(?:contracts?\s*)?(?:for\s*)?child(?:ren)?\s*over\s*13',
                # Original patterns
                r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?child(?:ren)?\s*under\s*13',
                r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?child(?:ren)?\s*over\s*13',
                r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?(?:minor|kids?)',
                r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?(?:newborn|baby|infant)',
                r'child(?:ren)?\s*under\s*13\s*(\d+)',
                r'child(?:ren)?\s*over\s*13\s*(\d+)'
            ]
            
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    count = int(match.group(1))
                    if 'under' in pattern and '13' in pattern:
                        result['CHILD_MINOR'] = count
                    elif 'over' in pattern and '13' in pattern:
                        result['CHILD_OVER_13'] = count
                    elif 'minor' in pattern or 'kid' in pattern:
                        result['CHILD_MINOR'] = count
                    elif 'newborn' in pattern or 'baby' in pattern or 'infant' in pattern:
                        result['CHILD_NEWBORN'] = count
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting dependents from complex text: {e}")
            return {}
    
    def _extract_spouse_from_complex_text(self, text: str) -> Dict[str, int]:
        """Extract spouse distributions from complex text."""
        try:
            result = {}
            
            # Spouse patterns with better specificity - order matters!
            # Check specific age patterns first, then general patterns
            specific_patterns = [
                (r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?spouse\s*under\s*65', 'SPOUSE_UNDER65'),
                (r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?spouse\s*over\s*65', 'SPOUSE_OVER65'),
                (r'spouse\s*under\s*65\s*(\d+)', 'SPOUSE_UNDER65'),
                (r'spouse\s*over\s*65\s*(\d+)', 'SPOUSE_OVER65'),
            ]
            
            # First, extract specific age-based spouse patterns
            for pattern, spouse_type in specific_patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    count = int(match.group(1))
                    result[spouse_type] = count
                    # Remove the matched part to avoid double counting
                    text = re.sub(pattern, '', text, flags=re.IGNORECASE)
            
            # Only if no specific age patterns were found, look for general spouse patterns
            if not result:
                general_patterns = [
                    r'(\d+)\s*(?:contracts?\s*)?(?:for\s*)?spouse(?:s?)(?!\s*(?:under|over))',
                    r'spouse(?:s?)(?!\s*(?:under|over))\s*(\d+)'
                ]
                
                for pattern in general_patterns:
                    match = re.search(pattern, text, re.IGNORECASE)
                    if match:
                        count = int(match.group(1))
                        # Default to SPOUSE_UNDER65 only if no age specified
                        result['SPOUSE_UNDER65'] = count
                        break  # Only take the first match to avoid duplicates
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting spouse from complex text: {e}")
            return {}
    
    def extract_field_updates(self, text: str) -> Dict[str, Any]:
        """Enhanced field update extraction using NLP models before regex fallback."""
        try:
            result = {}
            text_lower = normalize_text(text)
            
            # Level 1: NLP-based intent and field detection
            nlp_result = self._extract_field_updates_with_nlp(text, text_lower)
            if nlp_result:
                result.update(nlp_result)
            
            # Level 2: Enhanced regex patterns (fallback)
            if not result:
                regex_result = self._extract_field_updates_with_regex(text_lower)
                if regex_result:
                    result.update(regex_result)
            
            return result
        except Exception as e:
            self.logger.error(f"Error extracting field updates: {e}")
            return {}
    
    def _extract_field_updates_with_nlp(self, original_text: str, normalized_text: str) -> Dict[str, Any]:
        """Use NLP models for field update extraction."""
        try:
            result = {}
            
            # Step 1: Detect intent verbs
            intent_verbs = self._nlp_detect_intent_verbs(original_text)
            if not intent_verbs:
                # Check for implicit intent patterns
                implicit_patterns = ["i would like", "i want", "i need", "can you", "please"]
                if not any(pattern in normalized_text for pattern in implicit_patterns):
                    return {}
            
            # Step 2: Semantic field detection
            detected_fields = self._semantic_field_matching(original_text)
            
            # Step 3: Enhanced entity extraction
            entities = self._nlp_extract_entities_by_type(original_text, ["LOCATION", "NUMBER"])
            numbers_with_context = self._nlp_enhanced_number_extraction(original_text)
            
            # Step 4: Process detected fields with NLP context
            for field in detected_fields:
                if field == "states":
                    states_data = self._nlp_extract_states_data(original_text, entities, numbers_with_context)
                    if states_data:
                        result["states"] = states_data
                
                elif field == "gender":
                    gender_data = self._nlp_extract_gender_data(original_text, numbers_with_context)
                    if gender_data:
                        result["gender"] = gender_data
                
                elif field in ["enrollment", "member_age", "dependents", "spouse"]:
                    # For now, use existing extraction methods but could be enhanced
                    field_data = self._extract_field_with_nlp_context(field, original_text, numbers_with_context)
                    if field_data:
                        result[field] = field_data
            
            return result
        except Exception as e:
            self.logger.error(f"Error in NLP field updates extraction: {e}")
            return {}
    
    def _nlp_extract_states_data(self, text: str, entities: Dict, numbers_with_context: List) -> Dict[str, int]:
        """Extract states data using NLP entities and context."""
        try:
            result = {}
            
            # Use location entities from NLP
            locations = entities.get("LOCATION", [])
            
            # Match locations with numbers based on proximity and context
            text_words = text.lower().split()
            
            for location in locations:
                # Find state abbreviation
                state_abbr = get_state_abbreviation(location, STATE_MAPPINGS)
                if state_abbr and state_abbr not in result:
                    # Find the closest number to this location
                    best_number = None
                    best_distance = float('inf')
                    
                    try:
                        # Find location position in text
                        location_words = location.lower().split()
                        location_positions = []
                        for loc_word in location_words:
                            if loc_word in text_words:
                                location_positions.append(text_words.index(loc_word))
                        
                        if location_positions:
                            avg_loc_pos = sum(location_positions) / len(location_positions)
                            
                            # Find closest number
                            for num_info in numbers_with_context:
                                if 1 <= num_info["value"] <= 1000:  # Reasonable range
                                    try:
                                        num_pos = text_words.index(str(num_info["value"]))
                                        distance = abs(avg_loc_pos - num_pos)
                                        
                                        # Prefer numbers within 5 words
                                        if distance <= 5 and distance < best_distance:
                                            best_distance = distance
                                            best_number = num_info["value"]
                                    except ValueError:
                                        continue
                    except (ValueError, IndexError):
                        pass
                    
                    if best_number:
                        result[state_abbr] = best_number
            
            # If NLP didn't find anything, fall back to enhanced regex
            if not result:
                result = self._extract_states_from_complex_text(text)
            
            return result
        except Exception as e:
            self.logger.error(f"Error in NLP states extraction: {e}")
            return {}
    
    def _nlp_extract_gender_data(self, text: str, numbers_with_context: List) -> Dict[str, int]:
        """Extract gender data using NLP context."""
        try:
            result = {}
            text_words = text.lower().split()
            
            # Define gender terms and their positions
            male_terms = ["male", "men", "man", "masculine"]
            female_terms = ["female", "women", "woman", "feminine"]
            
            # Find gender term positions
            gender_positions = {}
            for i, word in enumerate(text_words):
                if word in male_terms:
                    gender_positions["Male"] = i
                elif word in female_terms:
                    gender_positions["Female"] = i
            
            # Match numbers to closest gender terms
            for gender, position in gender_positions.items():
                best_number = None
                best_distance = float('inf')
                
                for num_info in numbers_with_context:
                    if 1 <= num_info["value"] <= 1000:
                        try:
                            num_pos = text_words.index(str(num_info["value"]))
                            distance = abs(position - num_pos)
                            
                            # Prefer numbers within 3 words of gender term
                            if distance <= 3 and distance < best_distance:
                                best_distance = distance
                                best_number = num_info["value"]
                        except ValueError:
                            continue
                
                if best_number:
                    result[gender] = best_number
            
            # Fallback to existing method
            if not result:
                result = self._extract_gender_from_complex_text(text)
            
            return result
        except Exception as e:
            self.logger.error(f"Error in NLP gender extraction: {e}")
            return {}
    
    def _extract_field_with_nlp_context(self, field: str, text: str, numbers_with_context: List) -> Dict[str, Any]:
        """Extract other field data with NLP context assistance."""
        try:
            # For now, delegate to existing methods but with potential NLP preprocessing
            if field == "enrollment":
                return self._extract_enrollment_from_complex_text(text)
            elif field == "member_age":
                return self._extract_member_age_from_complex_text(text)
            elif field == "dependents":
                return self._extract_dependents_from_complex_text(text)
            elif field == "spouse":
                return self._extract_spouse_from_complex_text(text)
            
            return {}
        except Exception as e:
            self.logger.error(f"Error in NLP field extraction for {field}: {e}")
            return {}
    
    def _extract_field_updates_with_regex(self, text_lower: str) -> Dict[str, Any]:
        """Enhanced regex patterns for field updates (fallback method)."""
        try:
            result = {}
            
            # Enhanced update patterns to handle more natural language
            update_patterns = [
                # Standard patterns
                r'change\s+(\w+)\s+to\s+(.+)',
                r'update\s+(\w+)\s+to\s+(.+)',
                r'modify\s+(\w+)\s+to\s+(.+)',
                r'set\s+(\w+)\s+to\s+(.+)',
                # Natural language patterns
                r'(?:i\s+)?(?:would\s+like\s+to\s+)?change\s+(\w+)\s+(.+)',
                r'(?:i\s+)?(?:want\s+to\s+)?update\s+(\w+)\s+(.+)',
                # Direct field specification (e.g., "states virginia 50 and missouri 50")
                r'^(states|gender|enrollment|member_age|dependents|spouse)\s+([a-zA-Z\s\d,]+)$',
                # "for [field] ..." patterns
                r'for\s+(\w+)\s+.*?([a-zA-Z\s\d,]+?)(?:\s*$)',
            ]
            
            for pattern in update_patterns:
                match = re.search(pattern, text_lower)
                if match:
                    field_name = match.group(1)
                    new_value = match.group(2).strip()
                    
                    # Skip if new_value is too short or meaningless
                    if len(new_value) < 2 or new_value in ['i need to change', 'to change']:
                        continue
                    
                    # Parse the new value based on field type
                    if field_name in ['states', 'gender']:
                        # Parse as distribution
                        if field_name == 'states':
                            parsed_value = self._extract_states_from_complex_text(new_value)
                        else:
                            parsed_value = self._extract_gender_from_complex_text(new_value)
                        
                        if parsed_value:
                            result[field_name] = parsed_value
                    else:
                        result[field_name] = new_value
                    
                    # If we found a valid extraction, break to avoid conflicts
                    if result:
                        break
            
            return result
        except Exception as e:
            self.logger.error(f"Error in regex field updates extraction: {e}")
            return {}
    
  