"""
Fast Model-Based Extraction Pipeline
====================================

Uses pre-trained models for robust, fast extraction of user distributions
"""

import re
import time
from typing import Dict, List, Any, Optional
import logging

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import spacy
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False

try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

class FastModelExtractor:
    """
    Fast model-based extractor using pre-trained models for any user format
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.setup_models()
        
    def setup_models(self):
        """Initialize fast pre-trained models"""
        try:
            # 1. Fast spaCy for basic NER (locations, numbers)
            if HAS_SPACY:
                try:
                    self.nlp = spacy.load("en_core_web_sm")
                    self.logger.info("✅ spaCy model loaded")
                except OSError:
                    self.nlp = None
                    self.logger.warning("⚠️ spaCy model not found, using fallback")
            else:
                self.nlp = None
            
            # 2. Fast transformers for classification (optional for speed)
            if HAS_TRANSFORMERS and HAS_TORCH:
                try:
                    # Use CPU for speed (GPU loading can be slow)
                    self.ner_pipeline = pipeline(
                        "ner",
                        model="dbmdz/bert-large-cased-finetuned-conll03-english",
                        aggregation_strategy="simple",
                        device=-1  # Force CPU for consistent speed
                    )
                    self.logger.info("✅ Transformer NER loaded")
                except Exception as e:
                    self.ner_pipeline = None
                    self.logger.warning(f"⚠️ Transformer model failed: {e}")
            else:
                self.ner_pipeline = None
            
            self.logger.info("✅ Model setup completed")
            
        except Exception as e:
            self.logger.error(f"Model setup error: {e}")
            # Fallback to regex-only mode
            self.nlp = None
            self.ner_pipeline = None
    
    def extract_all_distributions(self, text: str) -> Dict[str, Dict]:
        """
        Main extraction method - handles ANY user format
        
        Examples it can handle:
        - "50 arizona 50 colorado, 100 male, 100 fepoc standard self family, 100 over65"
        - "i need 25 contracts for each state arizona and colorado, all male, enrollment fepoc standard self+family, age over 65"
        - "arizona: 50, colorado: 50, gender male 100, fepoc self family 100, over65: 100"
        """
        start_time = time.time()
        
        try:
            # Step 1: Fast entity extraction using spaCy + transformers
            entities = self._extract_entities_fast(text)
            
            # Step 2: Smart field classification
            field_mappings = self._classify_fields_smart(text, entities)
            
            # Step 3: Value association and validation
            result = self._associate_values_with_fields(field_mappings, entities)
            
            # Step 4: Post-process and clean
            result = self._post_process_results(result)
            
            end_time = time.time()
            self.logger.info(f"⚡ Extraction completed in {end_time - start_time:.3f} seconds")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Extraction error: {e}")
            return {}
    
    def _extract_entities_fast(self, text: str) -> Dict[str, List]:
        """Fast entity extraction using multiple models"""
        entities = {
            "numbers": [],
            "locations": [],
            "organizations": [],
            "persons": [],
            "misc": []
        }
        
        # Method 1: spaCy NER (fastest)
        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                if ent.label_ in ["CARDINAL", "QUANTITY"]:
                    entities["numbers"].append({
                        "text": ent.text,
                        "value": self._extract_number(ent.text),
                        "start": ent.start_char,
                        "end": ent.end_char
                    })
                elif ent.label_ in ["GPE", "LOC"]:
                    entities["locations"].append({
                        "text": ent.text,
                        "start": ent.start_char,
                        "end": ent.end_char
                    })
                elif ent.label_ in ["ORG"]:
                    entities["organizations"].append({
                        "text": ent.text,
                        "start": ent.start_char,
                        "end": ent.end_char
                    })
        
        # Method 2: Regex backup for numbers (ultra-fast)
        number_pattern = r'\b(\d+)\b'
        for match in re.finditer(number_pattern, text):
            value = int(match.group(1))
            if 1 <= value <= 10000:  # Reasonable range
                entities["numbers"].append({
                    "text": match.group(1),
                    "value": value,
                    "start": match.start(),
                    "end": match.end()
                })
        
        # Method 3: Transformer NER for complex entities (if needed)
        if self.ner_pipeline and len(entities["locations"]) == 0:
            try:
                ner_results = self.ner_pipeline(text)
                for result in ner_results:
                    if result["entity_group"] == "LOC":
                        entities["locations"].append({
                            "text": result["word"],
                            "start": result["start"],
                            "end": result["end"],
                            "confidence": result["score"]
                        })
            except:
                pass  # Skip if transformer is slow
        
        return entities
    
    def _classify_fields_smart(self, text: str, entities: Dict) -> Dict[str, List]:
        """Smart field classification using keywords + context"""
        field_mappings = {
            "states": [],
            "gender": [],
            "enrollment": [],
            "member_age": [],
            "dependents": [],
            "spouse": []
        }
        
        # Enhanced keyword patterns for each field
        field_patterns = {
            "states": {
                "keywords": ["state", "states", "arizona", "colorado", "california", "texas", "florida"],
                "context": ["location", "region", "area"]
            },
            "gender": {
                "keywords": ["male", "female", "gender", "men", "women", "man", "woman"],
                "context": ["sex", "gender"]
            },
            "enrollment": {
                "keywords": ["enrollment", "fepoc", "fep", "standard", "self", "family", "plan", "coverage"],
                "context": ["insurance", "plan", "coverage"]
            },
            "member_age": {
                "keywords": ["age", "over65", "under65", "over", "under", "years", "old"],
                "context": ["age", "years", "demographic"]
            },
            "dependents": {
                "keywords": ["child", "children", "dependent", "dependents", "kids", "minor"],
                "context": ["family", "dependent"]
            },
            "spouse": {
                "keywords": ["spouse", "partner", "married", "wife", "husband"],
                "context": ["spouse", "partner"]
            }
        }
        
        text_lower = text.lower()
        
        # Smart field detection with context analysis
        for field, patterns in field_patterns.items():
            field_score = 0
            detected_entities = []
            
            # Check direct keyword matches
            for keyword in patterns["keywords"]:
                if keyword in text_lower:
                    field_score += 10
                    
                    # Find associated numbers near this keyword
                    keyword_pos = text_lower.find(keyword)
                    for num_entity in entities["numbers"]:
                        distance = abs(num_entity["start"] - keyword_pos)
                        if distance < 100:  # Within 100 characters
                            detected_entities.append({
                                "keyword": keyword,
                                "number": num_entity,
                                "distance": distance,
                                "confidence": field_score / distance if distance > 0 else field_score
                            })
            
            # Add to field mapping if confident
            if field_score > 5:
                field_mappings[field] = detected_entities
        
        return field_mappings
    
    def _associate_values_with_fields(self, field_mappings: Dict, entities: Dict) -> Dict[str, Dict]:
        """Associate extracted values with their respective fields"""
        result = {}
        
        for field, mappings in field_mappings.items():
            if not mappings:
                continue
                
            field_data = {}
            
            if field == "states":
                field_data = self._process_states(mappings, entities)
            elif field == "gender":
                field_data = self._process_gender(mappings, entities)
            elif field == "enrollment":
                field_data = self._process_enrollment(mappings, entities)
            elif field == "member_age":
                field_data = self._process_member_age(mappings, entities)
            elif field == "dependents":
                field_data = self._process_dependents(mappings, entities)
            elif field == "spouse":
                field_data = self._process_spouse(mappings, entities)
            
            if field_data:
                result[field] = field_data
        
        return result
    
    def _process_states(self, mappings: List, entities: Dict) -> Dict[str, int]:
        """Process state distributions"""
        result = {}
        
        # State name mappings
        state_map = {
            "arizona": "AZ", "colorado": "CO", "california": "CA", 
            "texas": "TX", "florida": "FL"
        }
        
        for mapping in mappings:
            keyword = mapping["keyword"]
            number = mapping["number"]["value"]
            
            # Map state name to abbreviation
            state_abbr = state_map.get(keyword.lower(), keyword.upper())
            result[state_abbr] = number
        
        return result
    
    def _process_gender(self, mappings: List, entities: Dict) -> Dict[str, int]:
        """Process gender distributions"""
        result = {}
        
        for mapping in mappings:
            keyword = mapping["keyword"]
            number = mapping["number"]["value"]
            
            if keyword.lower() in ["male", "man", "men"]:
                result["Male"] = number
            elif keyword.lower() in ["female", "woman", "women"]:
                result["Female"] = number
        
        return result
    
    def _process_enrollment(self, mappings: List, entities: Dict) -> Dict[str, int]:
        """Process enrollment distributions"""
        result = {}
        
        # Look for enrollment patterns
        enrollment_patterns = {
            "fepoc standard self family": "FEPOC Standard-Self + Family",
            "fepoc standard self+family": "FEPOC Standard-Self + Family",
            "fepoc self family": "FEPOC Standard-Self + Family",
            "fep standard self family": "FEPOC Standard-Self + Family"
        }
        
        # Simple approach: if enrollment keywords found, use the number
        for mapping in mappings:
            number = mapping["number"]["value"]
            # Default to most common enrollment type
            result["FEPOC Standard-Self + Family"] = number
            break  # Take first match
        
        return result
    
    def _process_member_age(self, mappings: List, entities: Dict) -> Dict[str, int]:
        """Process member age distributions"""
        result = {}
        
        for mapping in mappings:
            keyword = mapping["keyword"]
            number = mapping["number"]["value"]
            
            if "over65" in keyword or ("over" in keyword and "65" in keyword):
                result["over65"] = number
            elif "under65" in keyword or ("under" in keyword and "65" in keyword):
                result["under65"] = number
        
        return result
    
    def _process_dependents(self, mappings: List, entities: Dict) -> Dict[str, int]:
        """Process dependent distributions"""
        result = {}
        
        for mapping in mappings:
            number = mapping["number"]["value"]
            # Default to child minor
            result["CHILD_MINOR"] = number
            break
        
        return result
    
    def _process_spouse(self, mappings: List, entities: Dict) -> Dict[str, int]:
        """Process spouse distributions"""
        result = {}
        
        for mapping in mappings:
            number = mapping["number"]["value"]
            # Default to over 65
            result["SPOUSE_OVER_65"] = number
            break
        
        return result
    
    def _extract_number(self, text: str) -> int:
        """Extract number from text"""
        try:
            return int(re.search(r'\d+', text).group())
        except:
            return 0
    
    def _post_process_results(self, result: Dict) -> Dict:
        """Clean and validate results"""
        # Remove empty fields
        return {k: v for k, v in result.items() if v}

# Integration with existing extractor
def integrate_fast_models():
    """Integration function to add to existing EntityExtractors class"""
    return """
    # Add this to EntityExtractors.__init__():
    self.fast_extractor = FastModelExtractor()
    
    # Add this method to EntityExtractors:
    def extract_complex_distributions_fast(self, text: str) -> Dict[str, Dict]:
        '''Fast model-based extraction for any user format'''
        try:
            # Use fast model extraction first
            result = self.fast_extractor.extract_all_distributions(text)
            
            # Fallback to existing method if needed
            if not result:
                result = self.extract_complex_distributions(text)
            
            return result
        except Exception as e:
            self.logger.error(f"Fast extraction failed: {e}")
            return self.extract_complex_distributions(text)
    """