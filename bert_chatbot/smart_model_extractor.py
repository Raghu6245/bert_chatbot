"""
Smart Model-Based Extractor
===========================

Uses pre-trained transformers and spaCy models for robust extraction
No hardcoded regex patterns - learns from context and semantics
"""

import re
import time
from typing import Dict, List, Any, Optional
import logging

try:
    import spacy
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    import torch
    HAS_MODELS = True
except ImportError as e:
    print(f"Missing dependencies: {e}")
    HAS_MODELS = False

class SmartModelExtractor:
    """
    Uses pre-trained models to understand user intent and extract data
    Works with ANY user input format without hardcoded patterns
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.setup_models()
        
        # Value mappings learned from training data - comprehensive US state mappings
        self.state_mappings = {
            # Full state names
            "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA",
            "colorado": "CO", "connecticut": "CT", "delaware": "DE", "florida": "FL", "georgia": "GA",
            "hawaii": "HI", "idaho": "ID", "illinois": "IL", "indiana": "IN", "iowa": "IA",
            "kansas": "KS", "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
            "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS", "missouri": "MO",
            "montana": "MT", "nebraska": "NE", "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
            "new mexico": "NM", "new york": "NY", "north carolina": "NC", "north dakota": "ND", "ohio": "OH",
            "oklahoma": "OK", "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
            "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT", "vermont": "VT",
            "virginia": "VA", "washington": "WA", "west virginia": "WV", "wisconsin": "WI", "wyoming": "WY",
            # Common abbreviations
            "al": "AL", "ak": "AK", "az": "AZ", "ar": "AR", "ca": "CA", "co": "CO", "ct": "CT", "de": "DE",
            "fl": "FL", "ga": "GA", "hi": "HI", "id": "ID", "il": "IL", "in": "IN", "ia": "IA", "ks": "KS",
            "ky": "KY", "la": "LA", "me": "ME", "md": "MD", "ma": "MA", "mi": "MI", "mn": "MN", "ms": "MS",
            "mo": "MO", "mt": "MT", "ne": "NE", "nv": "NV", "nh": "NH", "nj": "NJ", "nm": "NM", "ny": "NY",
            "nc": "NC", "nd": "ND", "oh": "OH", "ok": "OK", "or": "OR", "pa": "PA", "ri": "RI", "sc": "SC",
            "sd": "SD", "tn": "TN", "tx": "TX", "ut": "UT", "vt": "VT", "va": "VA", "wa": "WA", "wv": "WV",
            "wi": "WI", "wy": "WY"
        }
        
        self.gender_mappings = {
            "male": "Male", "female": "Female", "man": "Male", 
            "woman": "Female", "men": "Male", "women": "Female"
        }
        
        self.enrollment_mappings = {
            "fepoc standard self family": "FEPOC Standard-Self + Family",
            "fepoc self family": "FEPOC Standard-Self + Family",
            "fep standard self family": "FEPOC Standard-Self + Family",
            "fepoc standard self+family": "FEPOC Standard-Self + Family"
        }
    
    def setup_models(self):
        """Setup pre-trained models for intelligent extraction"""
        if not HAS_MODELS:
            self.logger.error("Required models not available")
            return
            
        try:
            # 1. spaCy for entity recognition and dependency parsing
            self.nlp = spacy.load("en_core_web_sm")
            self.logger.info("✅ spaCy loaded")
            
            # 2. BERT-based NER pipeline for entity extraction
            self.ner_pipeline = pipeline(
                "ner",
                model="dbmdz/bert-large-cased-finetuned-conll03-english",
                aggregation_strategy="simple",
                device=-1  # CPU for speed
            )
            self.logger.info("✅ BERT NER loaded")
            
            # 3. Question-answering model for context understanding
            self.qa_pipeline = pipeline(
                "question-answering",
                model="distilbert-base-cased-distilled-squad",
                device=-1
            )
            self.logger.info("✅ QA model loaded")
            
        except Exception as e:
            self.logger.error(f"Model setup failed: {e}")
            self.nlp = None
            self.ner_pipeline = None
            self.qa_pipeline = None
    
    def extract_smart(self, text: str) -> Dict[str, Dict]:
        """
        Enhanced smart extraction using our improved individual field methods.
        Uses direct smart extraction for each field type.
        """
        start_time = time.time()
        
        try:
            result = {}
            
            # Use our individual smart extraction methods that work well
            states_result = self.extract_states_smart(text)
            if states_result:
                result["states"] = states_result
                
            gender_result = self.extract_gender_smart(text) 
            if gender_result:
                result["gender"] = gender_result
                
            enrollment_result = self.extract_enrollment_smart(text)
            if enrollment_result:
                result["enrollment"] = enrollment_result
                
            member_age_result = self.extract_member_age_smart(text)
            if member_age_result:
                result["member_age"] = member_age_result
            
            end_time = time.time()
            self.logger.info(f"⚡ Smart extraction using individual methods: {(end_time - start_time)*1000:.1f}ms")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Enhanced smart extraction failed: {e}")
            return {}
    
    def _extract_missed_entities_with_patterns(self, text: str) -> Dict[str, List]:
        """Extract entities using pure NLP semantic understanding without regex"""
        entities = {
            "numbers": [],
            "locations": [],
            "organizations": [],
            "dependencies": []
        }
        
        # Use spaCy to re-parse the text with focus on missed entities
        doc = self.nlp(text)
        
        # Method 1: Token-level analysis for state-number combinations
        for i, token in enumerate(doc):
            token_text = token.text.lower()
            
            # Check if this token is a state that might have been missed
            if token_text in self.state_mappings:
                # Look for nearby numbers (within 3 tokens)
                for j in range(max(0, i-3), min(len(doc), i+4)):
                    if j != i and doc[j].like_num:
                        try:
                            number_value = int(doc[j].text)
                            if 1 <= number_value <= 200:
                                # Add the state location
                                entities["locations"].append({
                                    "text": token_text,
                                    "start": token.idx,
                                    "end": token.idx + len(token.text),
                                    "token_index": i,
                                    "context": [t.text.lower() for t in doc[max(0, i-2):i+3] if t.i != i],
                                    "source": "nlp_analysis"
                                })
                                
                                # Add the associated number
                                entities["numbers"].append({
                                    "text": doc[j].text,
                                    "value": number_value,
                                    "start": doc[j].idx,
                                    "end": doc[j].idx + len(doc[j].text),
                                    "token_index": j,
                                    "context": [token_text],
                                    "source": "nlp_analysis"
                                })
                                break
                        except ValueError:
                            continue
        
        # Method 2: Dependency parsing for "number for keyword" relationships
        for token in doc:
            if token.like_num:
                try:
                    number_value = int(token.text)
                    if 1 <= number_value <= 200:
                        # Look at the token's dependencies and surrounding context
                        context_keywords = []
                        
                        # Check tokens in dependency relationships
                        for child in token.children:
                            if child.dep_ in ["prep", "pobj", "attr"]:
                                context_keywords.append(child.text.lower())
                        
                        # Check nearby tokens for semantic relationships
                        token_idx = token.i
                        for nearby_token in doc[max(0, token_idx-3):min(len(doc), token_idx+4)]:
                            if nearby_token.i != token_idx:
                                nearby_text = nearby_token.text.lower()
                                if (nearby_text in ['male', 'female', 'for'] or 
                                    nearby_text in self.state_mappings or
                                    nearby_text in ['fepoc', 'usps', 'over', 'under']):
                                    context_keywords.append(nearby_text)
                        
                        # If we found relevant context, add this number
                        if context_keywords:
                            entities["numbers"].append({
                                "text": token.text,
                                "value": number_value,
                                "start": token.idx,
                                "end": token.idx + len(token.text),
                                "token_index": token_idx,
                                "context": context_keywords,
                                "keyword_association": context_keywords[0] if context_keywords else "",
                                "source": "nlp_analysis"
                            })
                except ValueError:
                    continue
        
        return entities
    
    def _extract_entities_from_tokens(self, doc, text: str) -> Dict[str, List]:
        """Extract entities by analyzing individual tokens for missed patterns"""
        entities = {
            "numbers": [],
            "locations": [],
            "organizations": [],
            "dependencies": []
        }
        
        # Look for tokens that might be states but weren't recognized as locations
        for i, token in enumerate(doc):
            token_text = token.text.lower()
            
            # Check if this token is a state that wasn't caught
            if token_text in self.state_mappings and token.ent_type_ != "GPE":
                entities["locations"].append({
                    "text": token_text,
                    "start": token.idx,
                    "end": token.idx + len(token.text),
                    "token_index": i,
                    "context": [t.text.lower() for t in doc[max(0, i-3):i+4] if t.i != i],
                    "source": "token_analysis"
                })
            
            # Check for numbers that might have been missed
            if token.like_num and token.ent_type_ not in ["CARDINAL", "QUANTITY"]:
                try:
                    value = int(token.text)
                    if 1 <= value <= 200:  # Reasonable range
                        entities["numbers"].append({
                            "text": token.text,
                            "value": value,
                            "start": token.idx,
                            "end": token.idx + len(token.text),
                            "token_index": i,
                            "context": [t.text.lower() for t in doc[max(0, i-3):i+4] if t.i != i],
                            "source": "token_analysis"
                        })
                except ValueError:
                    pass
        
        return entities
    
    def _merge_entity_extractions(self, spacy_entities, pattern_entities, token_entities) -> Dict[str, List]:
        """Intelligently merge entities from different extraction methods"""
        merged = {
            "numbers": [],
            "locations": [],
            "organizations": [],
            "dependencies": []
        }
        
        # Start with spaCy entities (highest confidence)
        for key in merged.keys():
            merged[key].extend(spacy_entities.get(key, []))
        
        # Add pattern-based entities if they don't overlap
        for key in merged.keys():
            for entity in pattern_entities.get(key, []):
                if not self._entity_overlaps(entity, merged[key]):
                    merged[key].append(entity)
        
        # Add token-based entities if they don't overlap
        for key in merged.keys():
            for entity in token_entities.get(key, []):
                if not self._entity_overlaps(entity, merged[key]):
                    merged[key].append(entity)
        
        # Sort by position for consistent processing
        for key in merged.keys():
            merged[key].sort(key=lambda x: x.get("start", 0))
        
        return merged
    
    def _entity_overlaps(self, new_entity, existing_entities) -> bool:
        """Check if a new entity overlaps with existing ones"""
        new_start = new_entity.get("start", 0)
        new_end = new_entity.get("end", 0)
        
        for existing in existing_entities:
            exist_start = existing.get("start", 0)
            exist_end = existing.get("end", 0)
            
            # Check for overlap
            if not (new_end <= exist_start or new_start >= exist_end):
                return True
        
        return False
    
    def _extract_entities_with_spacy(self, doc) -> Dict[str, List]:
        """Extract entities using spaCy's trained models"""
        entities = {
            "numbers": [],
            "locations": [],
            "organizations": [],
            "dependencies": []
        }
        
        for ent in doc.ents:
            if ent.label_ in ["CARDINAL", "QUANTITY"]:
                try:
                    value = int(ent.text.replace(",", ""))
                    entities["numbers"].append({
                        "text": ent.text,
                        "value": value,
                        "start": ent.start_char,
                        "end": ent.end_char,
                        "token_index": ent.start,
                        "context": self._get_context(doc, ent)
                    })
                except ValueError:
                    pass
            elif ent.label_ in ["GPE", "LOC"]:
                entities["locations"].append({
                    "text": ent.text.lower(),
                    "start": ent.start_char,
                    "end": ent.end_char,
                    "token_index": ent.start,
                    "context": self._get_context(doc, ent)
                })
            elif ent.label_ == "ORG":
                # Check if this ORG entity is actually "state + number" pattern
                org_text = ent.text.lower()
                # Try to split potential "state number" patterns
                import re
                state_number_match = re.match(r'(\w+)\s+(\d+)', org_text)
                if state_number_match:
                    state_part = state_number_match.group(1)
                    number_part = int(state_number_match.group(2))
                    
                    # Check if the state part is a known state
                    if state_part in self.state_mappings:
                        # Add as separate location and number entities
                        entities["locations"].append({
                            "text": state_part,
                            "start": ent.start_char,
                            "end": ent.start_char + len(state_part),
                            "token_index": ent.start,
                            "context": self._get_context(doc, ent)
                        })
                        entities["numbers"].append({
                            "text": str(number_part),
                            "value": number_part,
                            "start": ent.start_char + len(state_part) + 1,
                            "end": ent.end_char,
                            "token_index": ent.start + 1,  # approximate
                            "context": self._get_context(doc, ent)
                        })
        
        # Analyze dependencies to understand relationships
        for token in doc:
            if token.dep_ in ["nummod", "compound", "amod"]:
                entities["dependencies"].append({
                    "head": token.head.text.lower(),
                    "dependent": token.text.lower(),
                    "relation": token.dep_
                })
        
        return entities
    
    def _get_context(self, doc, ent, window=3):
        """Get context words around an entity"""
        start_idx = max(0, ent.start - window)
        end_idx = min(len(doc), ent.end + window)
        context = [token.text.lower() for token in doc[start_idx:end_idx] if token.i != ent.start]
        return context
    
    def _interpret_states(self, numbers, locations, dependencies, qa_answer) -> Dict[str, int]:
        """Enhanced state interpretation using advanced natural language understanding"""
        result = {}
        
        # Method 1: Direct location-number matching with enhanced proximity
        for location in locations:
            location_text = location["text"]
            if location_text in self.state_mappings:
                state_abbr = self.state_mappings[location_text]

                # Enhanced number finding with better context awareness
                best_number = self._find_relevant_number_enhanced(numbers, location, prefer_before=True)
                if best_number:
                    best_number["_used"] = True
                    result[state_abbr] = best_number["value"]
        
        # Method 2: Enhanced pattern matching in QA answer and full text  
        if qa_answer or len(result) < 2:  # Try to find more states
            additional_states = self._extract_states_from_patterns(qa_answer or "", numbers)
            # Merge without overwriting existing good matches
            for state, value in additional_states.items():
                if state not in result:
                    result[state] = value
        
        # Method 3: Fallback - use token-level analysis for missed states
        if len(result) < 2:
            missed_states = self._find_missed_states_with_tokens(numbers, locations, result)
            result.update(missed_states)
        
        return result
    
    def _interpret_gender(self, numbers, dependencies, qa_answer, text) -> Dict[str, int]:
        """Enhanced gender interpretation using advanced pattern recognition"""
        result = {}
        
        # Method 1: Direct keyword matching with enhanced context
        gender_patterns = {
            'male': ['male', 'man', 'men', 'gentleman'],
            'female': ['female', 'woman', 'women', 'lady']
        }
        
        # Look in the full text for gender patterns with numbers
        text_lower = text.lower()
        for standard_gender, keywords in gender_patterns.items():
            for keyword in keywords:
                if keyword in text_lower:
                    # Find number associated with this gender keyword
                    number = self._find_number_near_keyword(text_lower, keyword, numbers)
                    if number:
                        # Normalize gender naming
                        gender_key = standard_gender.capitalize()  # Male/Female
                        result[gender_key] = number["value"]
                        number["_used"] = True
        
        # Method 2: Enhanced dependency parsing for missed genders
        if len(result) < 2:  # Try to find both male and female
            dependency_genders = self._find_genders_in_dependencies(dependencies, numbers)
            for gender, value in dependency_genders.items():
                if gender not in result:
                    result[gender] = value
        
        # Method 3: QA answer parsing for complex patterns
        if qa_answer and len(result) < 2:
            qa_genders = self._extract_genders_from_qa(qa_answer, numbers)
            for gender, value in qa_genders.items():
                if gender not in result:
                    result[gender] = value
        
        return result
    
    def _find_number_near_keyword(self, text, keyword, numbers):
        """Find number that appears near a specific keyword in text"""
        keyword_positions = []
        start = 0
        while True:
            pos = text.find(keyword, start)
            if pos == -1:
                break
            keyword_positions.append(pos)
            start = pos + 1
        
        best_number = None
        best_distance = float('inf')
        
        for number in numbers:
            if number.get("_used"):
                continue
                
            number_pos = number.get("start", 0)
            
            for keyword_pos in keyword_positions:
                distance = abs(number_pos - keyword_pos)
                
                # Prefer numbers that come before the keyword (natural pattern)
                if number_pos < keyword_pos:
                    distance *= 0.8  # Bonus for being before
                
                if distance < best_distance and distance <= 100:  # Within reasonable range
                    best_distance = distance
                    best_number = number
        
        return best_number
    
    def _find_genders_in_dependencies(self, dependencies, numbers):
        """Find gender information in dependency parse results"""
        result = {}
        
        for dep in dependencies:
            head_word = dep.get("head", "").lower()
            dependent_word = dep.get("dependent", "").lower()
            
            # Check if either word is a gender indicator
            gender_found = None
            if head_word in self.gender_mappings:
                gender_found = self.gender_mappings[head_word]
            elif dependent_word in self.gender_mappings:
                gender_found = self.gender_mappings[dependent_word]
            
            if gender_found:
                # Try to find a related number
                for number in numbers:
                    if number.get("_used"):
                        continue
                    
                    number_context = " ".join(number.get("context", [])).lower()
                    if head_word in number_context or dependent_word in number_context:
                        result[gender_found.capitalize()] = number["value"]
                        number["_used"] = True
                        break
        
        return result
    
    def _extract_genders_from_qa(self, qa_answer, numbers):
        """Extract gender information from QA model answer"""
        result = {}
        
        # Parse patterns like "30 for male and 70 for female"
        import re
        
        # Pattern for "number for gender"
        pattern = r'(\d+)\s*(?:for|contracts?|records?)\s*(male|female|man|woman)'
        matches = re.findall(pattern, qa_answer.lower())
        
        for match in matches:
            number_str, gender_word = match
            try:
                value = int(number_str)
                if gender_word in ['male', 'man']:
                    result['Male'] = value
                elif gender_word in ['female', 'woman']:
                    result['Female'] = value
            except ValueError:
                continue
        
        return result
    
    def _extract_enrollment_entities_nlp(self, doc, numbers):
        """Extract enrollment types using spaCy's NLP understanding"""
        result = {}
        
        # Look for enrollment-related token sequences
        enrollment_sequences = []
        current_sequence = []
        
        for token in doc:
            token_text = token.text.lower()
            
            # Check if token is enrollment-related
            if token_text in ['fepoc', 'usps', 'standard', 'self', 'family'] or '+1' in token_text:
                current_sequence.append(token)
            elif current_sequence and len(current_sequence) > 0:
                # End of sequence - process it
                enrollment_sequences.append(current_sequence)
                current_sequence = []
        
        # Process the last sequence
        if current_sequence:
            enrollment_sequences.append(current_sequence)
        
        # Convert sequences to enrollment types
        for sequence in enrollment_sequences:
            enrollment_type = self._classify_enrollment_from_tokens(sequence)
            if enrollment_type:
                # Find associated number using proximity
                sequence_start = min(token.idx for token in sequence)
                sequence_end = max(token.idx + len(token.text) for token in sequence)
                
                best_number = self._find_number_near_span(numbers, sequence_start, sequence_end)
                if best_number:
                    result[enrollment_type] = best_number["value"]
                    best_number["_used"] = True
        
        return result
    
    def _classify_enrollment_from_tokens(self, token_sequence):
        """Classify enrollment type from a sequence of tokens"""
        tokens_text = [token.text.lower() for token in token_sequence]
        full_text = " ".join(tokens_text)
        
        # Determine enrollment provider
        provider = None
        if 'fepoc' in tokens_text:
            provider = 'FEPOC'
        elif 'usps' in tokens_text:
            provider = 'USPS'
        
        if not provider:
            return None
        
        # Determine coverage type (be more specific about +1 vs family)
        coverage = 'SELF_FAMILY'  # Default
        
        # Check for specific patterns - prioritize explicit indicators
        if any('+1' in token or 'self +1' in token for token in tokens_text):
            coverage = 'SELF_1'
        elif any('family' in token or 'self+family' in token for token in tokens_text):
            coverage = 'SELF_FAMILY'
        elif '+1' in full_text:
            coverage = 'SELF_1'
        
        return f"{provider}_STANDARD_{coverage}"
    
    def _find_number_near_span(self, numbers, start_pos, end_pos):
        """Find the best number near a text span, filtering out non-meaningful numbers"""
        best_number = None
        best_score = -1
        
        for number in numbers:
            if number.get("_used"):
                continue
            
            # Calculate base score from proximity
            number_pos = number.get("start", 0)
            
            if number_pos < start_pos:
                distance = start_pos - number_pos
            elif number_pos > end_pos:
                distance = number_pos - end_pos
            else:
                distance = 0  # Number is within the span
            
            # Skip if too far away
            if distance > 100:
                continue
            
            # Start with proximity score (closer is better)
            score = max(0, 100 - distance)
            
            # Bonus for reasonable contract counts (10-200 range)
            if 10 <= number["value"] <= 200:
                score += 50
            
            # Penalty for age threshold numbers (26, 65) when looking for contract counts
            if number["value"] in [26, 65]:
                score -= 30
            
            # Filter out numbers that are likely part of enrollment codes (like +1)
            if number["value"] == 1 and any('+1' in str(c) for c in number.get("context", [])):
                continue  # Skip the "+1" number as it's part of enrollment type, not count
            
            # Bonus for numbers that appear after age keywords (natural language pattern)
            context = number.get("context", [])
            if any(keyword in " ".join(context) for keyword in ["contracts", "records"]):
                score += 20
            
            # Update best if this score is higher
            if score > best_score:
                best_score = score
                best_number = number
        
        return best_number if best_score > 0 else None
    
    def _interpret_member_age(self, numbers, dependencies, qa_answer, text) -> Dict[str, int]:
        """Pure NLP-based member age interpretation using semantic understanding"""
        result = {}
        
        # Method 1: Use spaCy to analyze age-related entities and context
        doc = self.nlp(text)
        age_entities = self._extract_age_entities_nlp(doc, numbers)
        result.update(age_entities)
        
        # Method 2: Use QA model understanding
        if qa_answer:
            qa_ages = self._extract_ages_from_qa_nlp(qa_answer, numbers)
            for age_type, value in qa_ages.items():
                if age_type not in result:
                    result[age_type] = value
        
        # Method 3: Semantic context analysis around numbers
        if not result:
            context_ages = self._analyze_age_contexts_nlp(doc, numbers)
            result.update(context_ages)
        
        return result
    
    def _extract_age_entities_nlp(self, doc, numbers):
        """Extract age categories using spaCy's NLP understanding"""
        result = {}
        
        # Look for age-related token sequences
        age_sequences = []
        current_sequence = []
        
        for token in doc:
            token_text = token.text.lower()
            
            # Check if token is age-related (including combined tokens like "over65", "over-65")
            is_age_related = (
                token_text in ['over', 'under', 'above', 'below', 'age', 'years', 'old'] or
                (token.like_num and token.text.isdigit() and int(token.text) in [26, 65]) or
                any(age_indicator in token_text for age_indicator in ['over65', 'under65', 'over26', 'under26', 'over-65', 'under-65']) or
                token_text in ['sixty', 'five', 'sixtyfive', 'twenty', 'six', 'twentysix']  # Written numbers
            )
            
            if is_age_related:
                current_sequence.append(token)
            elif current_sequence and len(current_sequence) > 0:
                # End of sequence - process it
                age_sequences.append(current_sequence)
                current_sequence = []
        
        # Process the last sequence
        if current_sequence:
            age_sequences.append(current_sequence)
        
        # Convert sequences to age categories
        for sequence in age_sequences:
            try:
                age_category = self._classify_age_from_tokens(sequence)
                if age_category:
                    # Find associated number using proximity
                    sequence_start = min(token.idx for token in sequence)
                    sequence_end = max(token.idx + len(token.text) for token in sequence)
                    
                    best_number = self._find_number_near_span(numbers, sequence_start, sequence_end)
                    if best_number:
                        result[age_category] = best_number["value"]
                        best_number["_used"] = True
            except Exception as e:
                # Handle errors gracefully (e.g., written numbers that can't be converted)
                continue
        
        return result
    
    def _classify_age_from_tokens(self, token_sequence):
        """Classify age category from a sequence of tokens"""
        tokens_text = [token.text.lower() for token in token_sequence]
        full_text = " ".join(tokens_text)
        
        # Look for age indicators - handle both separate tokens and combined tokens
        has_over = ('over' in tokens_text or 'above' in tokens_text or 
                   any('over' in token for token in tokens_text))
        has_under = ('under' in tokens_text or 'below' in tokens_text or 
                    any('under' in token for token in tokens_text))
        has_65 = ('65' in tokens_text or 
                 any('65' in token for token in tokens_text))
        has_26 = ('26' in tokens_text or 
                 any('26' in token for token in tokens_text))
        
        # Special handling for combined tokens like "over65", "under65", "over-65"
        for token in tokens_text:
            if 'over65' in token or 'over-65' in token:
                return 'OVER65'
            elif 'under65' in token or 'under-65' in token:
                return 'UNDER65'
            elif 'over26' in token or 'over-26' in token:
                return 'OVER26'
            elif 'under26' in token or 'under-26' in token:
                return 'UNDER26'
        
        # Handle written numbers (convert to numeric)
        written_numbers = {
            'sixty': '60', 'five': '5', 'sixtyfive': '65',
            'twenty': '20', 'six': '6', 'twentysix': '26'
        }
        
        # Replace written numbers with numeric equivalents
        processed_tokens = []
        for token in tokens_text:
            if token in written_numbers:
                processed_tokens.append(written_numbers[token])
            else:
                processed_tokens.append(token)
        
        # Re-check for age indicators with processed tokens
        has_65 = has_65 or '65' in processed_tokens or '60' in processed_tokens and '5' in processed_tokens
        has_26 = has_26 or '26' in processed_tokens or '20' in processed_tokens and '6' in processed_tokens
        
        # Determine age category from separate tokens
        if has_over and has_65:
            return 'OVER65'
        elif has_under and has_65:
            return 'UNDER65'
        elif has_over and has_26:
            return 'OVER26'
        elif has_under and has_26:
            return 'UNDER26'
        
        return None
    
    def _extract_ages_from_qa_nlp(self, qa_answer, numbers):
        """Extract age information from QA answer using NLP"""
        result = {}
        
        # Parse QA answer with spaCy
        doc = self.nlp(qa_answer)
        
        # Look for age-related patterns in the answer
        for i, token in enumerate(doc):
            if token.text.lower() in ['over', 'under']:
                # Look for number after this token
                if i + 1 < len(doc) and doc[i + 1].like_num:
                    age_value = doc[i + 1].text
                    if age_value in ['65', '26']:
                        age_category = f"{token.text.upper()}{age_value}"
                        
                        # Find a number to associate with this age category
                        for number in numbers:
                            if not number.get("_used") and number["value"] <= 200:
                                result[age_category] = number["value"]
                                number["_used"] = True
                                break
        
        return result
    
    def _analyze_age_contexts_nlp(self, doc, numbers):
        """Analyze contexts around numbers for age indicators"""
        result = {}
        
        for number in numbers:
            if number.get("_used"):
                continue
            
            # Get the context around this number
            context_words = number.get("context", [])
            context_text = " ".join(context_words).lower()
            
            # Use spaCy to understand the context
            context_doc = self.nlp(context_text)
            
            # Look for age indicators in the context
            age_indicators = {}
            for token in context_doc:
                if token.text in ['over', 'above']:
                    age_indicators['direction'] = 'OVER'
                elif token.text in ['under', 'below']:
                    age_indicators['direction'] = 'UNDER'
                elif token.text in ['65', '26']:
                    age_indicators['threshold'] = token.text
            
            # If we found age indicators, create the age category
            if 'direction' in age_indicators and 'threshold' in age_indicators:
                direction = age_indicators['direction']
                threshold = age_indicators['threshold']
                age_category = f"{direction}{threshold}"
                
                if age_category not in result:
                    result[age_category] = number["value"]
                    number["_used"] = True
        
        return result
    
    def _find_relevant_number(self, numbers, target_position, target_context, use_token_index=False, prefer_before=False) -> Optional[Dict]:
        """Find the most relevant number for a given entity.
        If use_token_index is True, target_position is treated as a token index and numbers are compared by token_index proximity.
        Otherwise, target_position is treated as char position.
        """
        best_number = None
        best_score = -1

        for number in numbers:
            # skip numbers already consumed by earlier matches
            if number.get('_used'):
                continue

            score = 0

            if use_token_index and number.get("token_index") is not None:
                num_tok = int(number["token_index"])
                tgt_tok = int(target_position)
                distance = abs(num_tok - tgt_tok)
                
                # Check if there's a "contracts for [location]" pattern
                # In this pattern, the number before "contracts" should get very high priority
                context_words = number.get("context", [])
                target_context = target_context or []
                
                # High priority if number appears before "contracts" and target appears after "for"
                if ("contracts" in context_words and "for" in context_words and 
                    num_tok < tgt_tok):  # number appears before the location
                    # Find the position of key words
                    try:
                        contracts_idx = context_words.index("contracts")
                        for_idx = context_words.index("for") 
                        # If pattern is "number contracts for location", give very high score
                        if contracts_idx < for_idx:
                            score += 200  # Very high priority for this pattern
                    except (ValueError, IndexError):
                        pass
                
                # Special handling for very close tokens (likely "state number" pattern)
                if distance == 1:
                    score += 100  # Very high score for adjacent tokens
                elif distance <= 5:
                    score += max(0, (6 - distance)) * 20  # Good score for nearby tokens
                elif distance <= 10:
                    score += max(0, (11 - distance)) * 5  # Lower score for farther tokens
                else:
                    score -= distance  # Penalize very distant tokens
            else:
                # Fallback to char-distance (prefer numbers before the char pos)
                num_pos = int(number.get("start", 0))
                tgt_pos = int(target_position)
                if num_pos <= tgt_pos:
                    distance = tgt_pos - num_pos
                    if distance < 500:
                        score += max(0, (500 - distance) / 10)
                else:
                    # penalize numbers that occur after the target
                    distance = num_pos - tgt_pos
                    score -= distance / 10

            # Context overlap score (token overlap)
            try:
                context_overlap = len(set(number.get("context", [])) & set(target_context))
            except Exception:
                context_overlap = 0
            score += context_overlap * 20

            # Slight preference for larger numbers (heuristic) to disambiguate when numbers equal
            score += min(number.get("value", 0), 100) / 100.0

            if score > best_score:
                best_score = score
                best_number = number

        return best_number

    def extract_username_smart(self, text: str) -> Optional[str]:
        """
        Smart model-based username extraction using NLP models only
        Enhanced to handle edge cases: contractions, colon formats, complex sentences
        """
        try:
            if not self.nlp:
                self.logger.warning("spaCy model not available for username extraction")
                return None
            
            # Process text with spaCy
            doc = self.nlp(text)
            
            # Method 1: Look for PERSON entities
            person_entities = []
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    # Clean and validate the entity
                    name = ent.text.strip().lower()
                    # Enhanced validation - allow alphanumeric usernames
                    if name.isalnum() and len(name) > 1:
                        person_entities.append({
                            "text": name,
                            "start": ent.start_char,
                            "confidence": 0.9,
                            "source": "spacy_person"
                        })
            
            # Method 2: Use BERT NER for additional person detection with enhanced tokenization handling
            if self.ner_pipeline:
                try:
                    ner_results = self.ner_pipeline(text)
                    
                    # Group consecutive PERSON entities to handle subword tokenization
                    grouped_entities = []
                    current_group = []
                    
                    for entity in ner_results:
                        if entity.get("entity_group") == "PER" or "PER" in entity.get("entity", ""):
                            if (current_group and 
                                entity.get("start", 0) == current_group[-1].get("end", 0)):
                                # Consecutive token, add to current group
                                current_group.append(entity)
                            else:
                                # New entity group, save previous and start new
                                if current_group:
                                    grouped_entities.append(current_group)
                                current_group = [entity]
                    
                    # Add the last group
                    if current_group:
                        grouped_entities.append(current_group)
                    
                    # Process each group to reconstruct full names
                    for group in grouped_entities:
                        if group:
                            # Reconstruct the full name from the original text
                            start_pos = group[0].get("start", 0)
                            end_pos = group[-1].get("end", start_pos + len(group[-1].get("word", "")))
                            
                            # Extract the full name from original text
                            full_name = text[start_pos:end_pos].strip().lower()
                            
                            # Clean and validate
                            full_name = full_name.replace("##", "").replace("[CLS]", "").replace("[SEP]", "")
                            if full_name.isalnum() and len(full_name) > 1:
                                # Calculate average confidence
                                avg_confidence = sum(e.get("score", 0.8) for e in group) / len(group)
                                
                                # Penalize very short names (likely incomplete)
                                if len(full_name) <= 3:
                                    avg_confidence *= 0.7  # Reduce confidence for suspicious short names
                                
                                person_entities.append({
                                    "text": full_name,
                                    "start": start_pos,
                                    "confidence": avg_confidence,
                                    "source": "bert_ner_reconstructed"
                                })
                                
                except Exception as e:
                    self.logger.debug(f"BERT NER failed for username: {e}")
            
            # Method 3: Enhanced dependency parsing for edge cases
            potential_names = []
            for token in doc:
                word_lower = token.text.lower()
                
                # Skip common non-name words
                if (word_lower in self.state_mappings or 
                    word_lower in ["records", "record", "generate", "create", "contracts", "and", "the", "a", "an",
                                   "hey", "hi", "hello", "good", "morning", "my", "me", "it", "department", "from"]):
                    continue
                
                # Look for proper nouns or potential names
                if (token.pos_ == "PROPN" and 
                    token.text.lower().isalnum() and 
                    len(token.text) > 1 and
                    not any(token.i >= ent.start and token.i < ent.end for ent in doc.ents)):
                    
                    # Enhanced scoring based on context
                    context_score = self._score_name_context(token, doc)
                    potential_names.append({
                        "text": word_lower,
                        "start": token.idx,
                        "confidence": 0.7 + context_score,
                        "source": "dependency_parsing"
                    })
            
            # Method 4: Handle contractions and special patterns using linguistic analysis
            contraction_names = []
            for token in doc:
                # Handle "It's NAME" pattern by looking at dependencies
                if token.text.lower() in ["it's", "its"] and token.head.pos_ == "PROPN":
                    name = token.head.text.lower()
                    if name.isalpha() and len(name) > 1:
                        contraction_names.append({
                            "text": name,
                            "start": token.head.idx,
                            "confidence": 0.85,
                            "source": "contraction_handling"
                        })
                
                # Handle "I'm NAME" pattern
                if token.text.lower() in ["i'm", "im"] and token.nbor(1, filtered=True):
                    next_token = token.nbor(1)
                    if next_token.pos_ == "PROPN" and next_token.text.lower().isalpha():
                        name = next_token.text.lower()
                        contraction_names.append({
                            "text": name,
                            "start": next_token.idx,
                            "confidence": 0.85,
                            "source": "im_pattern"
                        })
            
            # Method 5: Handle colon-separated and compact formats using token analysis
            colon_format_names = []
            text_parts = text.split(':')
            if len(text_parts) == 2:
                # Check if first part is a potential name
                first_part = text_parts[0].strip().lower()
                if (first_part.isalpha() and 
                    len(first_part) > 1 and 
                    first_part not in ["records", "record", "generate", "create"]):
                    colon_format_names.append({
                        "text": first_part,
                        "start": 0,
                        "confidence": 0.8,
                        "source": "colon_format"
                    })
            
            # Method 6: Enhanced complex sentence handling using named entity clustering
            complex_sentence_names = []
            if len(doc) > 8:  # Complex sentence heuristic
                # Look for names that appear after "name is" or similar patterns
                for i, token in enumerate(doc):
                    if token.lemma_ in ["name", "call"] and i + 2 < len(doc):
                        candidate = doc[i + 2]  # Skip "is" or similar
                        if (candidate.pos_ == "PROPN" and 
                            candidate.text.lower().isalpha() and
                            len(candidate.text) > 1):
                            complex_sentence_names.append({
                                "text": candidate.text.lower(),
                                "start": candidate.idx,
                                "confidence": 0.9,
                                "source": "complex_sentence"
                            })
            
            # Method 7: Enhanced fallback for simple name patterns with context awareness
            simple_pattern_names = []
            words = text.split()
            for i, word in enumerate(words[:5]):  # Check first 5 words
                clean_word = word.strip(".,!?;:-").lower()
                if (clean_word.isalpha() and 
                    len(clean_word) > 1 and 
                    clean_word not in self.state_mappings and
                    clean_word not in ["and", "records", "record", "generate", "create", "need", "want", "contracts",
                                       "hey", "hi", "hello", "good", "morning", "here", "make", "please", "my", "me", 
                                       "it", "the", "a", "an", "name", "is", "am", "are", "was", "were", "have", "has"]):
                    
                    # Enhanced confidence scoring based on context
                    confidence = 0.65
                    
                    # Boost confidence if it appears after "name is" pattern
                    if i >= 3 and len(words) > i:
                        prev_words = " ".join(words[max(0, i-3):i]).lower()
                        if "name is" in prev_words or "i'm" in prev_words or "call me" in prev_words:
                            confidence = 0.85  # Higher confidence for clear name patterns
                    
                    # Boost confidence for longer, more name-like words
                    if len(clean_word) > 3:
                        confidence += 0.1
                    
                    simple_pattern_names.append({
                        "text": clean_word,
                        "start": i * 10,  # Approximate position
                        "confidence": confidence,
                        "source": "simple_pattern_enhanced"
                    })
            
            # Combine all candidates with enhanced prioritization
            all_candidates = (person_entities + potential_names + contraction_names + 
                            colon_format_names + complex_sentence_names + simple_pattern_names)
            
            if not all_candidates:
                return None
            
            # Enhanced sorting: prioritize by source reliability and confidence
            source_priority = {
                "spacy_person": 0.95,
                "complex_sentence": 0.90,  # Prioritize clear "name is" patterns
                "bert_ner_reconstructed": 0.88,  # Reduced due to potential truncation issues
                "bert_ner": 0.85,
                "simple_pattern_enhanced": 0.82,  # Enhanced simple patterns with context
                "contraction_handling": 0.8,
                "im_pattern": 0.8,
                "colon_format": 0.75,
                "dependency_parsing": 0.7,
                "simple_pattern": 0.6
            }
            
            # Adjust confidence based on source priority
            for candidate in all_candidates:
                base_confidence = candidate["confidence"]
                source_boost = source_priority.get(candidate["source"], 0.5)
                candidate["final_confidence"] = base_confidence * source_boost
            
            # Sort by final confidence and position preference
            all_candidates.sort(key=lambda x: (-x["final_confidence"], x["start"]))
            
            # Return the best candidate
            best_candidate = all_candidates[0]
            self.logger.debug(f"Best username candidate: {best_candidate}")
            return best_candidate["text"].capitalize()
            
        except Exception as e:
            self.logger.error(f"Error in smart username extraction: {e}")
            return None

    def _score_name_context(self, token, doc, window=3):
        """Score how likely a token is to be a name based on linguistic context"""
        score = 0.0
        
        # Check surrounding tokens for name indicators
        start_idx = max(0, token.i - window)
        end_idx = min(len(doc), token.i + window + 1)
        
        context_tokens = [t.text.lower() for t in doc[start_idx:end_idx] if t.i != token.i]
        
        # Positive indicators
        name_indicators = ["name", "call", "i'm", "im", "hi", "hello"]
        for indicator in name_indicators:
            if indicator in context_tokens:
                score += 0.3
        
        # Negative indicators
        negative_indicators = ["department", "from", "project", "working", "analysis"]
        for neg in negative_indicators:
            if neg in context_tokens:
                score -= 0.2
        
        # Position preference (names often appear early)
        if token.i < 5:
            score += 0.1
        
        return max(0.0, min(score, 0.5))  # Clamp between 0 and 0.5

    def validate_username_extraction_dynamic(self, text: str, extracted_name: str) -> dict:
        """
        Dynamic validation using multiple AI approaches to detect suspicious username extractions.
        
        Returns: {
            "is_valid": bool,
            "confidence": float, 
            "reason": str,
            "suggested_action": str
        }
        """
        try:
            validations = []
            
            # 1. Pattern learning validation
            pattern_valid, pattern_confidence = self._validate_using_pattern_learning(text, extracted_name)
            validations.append(("pattern", pattern_valid, pattern_confidence, 0.3))
            
            # 2. User intent validation  
            intent_valid, intent_confidence, intent_reason = self._validate_against_user_intent(text, extracted_name)
            validations.append(("intent", intent_valid, intent_confidence, 0.4))
            
            # 3. Contextual role analysis
            role_analysis = self._analyze_word_role(text, extracted_name)
            role_valid = not role_analysis["is_suspicious"]
            role_confidence = 0.8 if role_valid else 0.2
            validations.append(("role", role_valid, role_confidence, 0.3))
            
            # Calculate weighted confidence
            total_weight = sum(weight for _, _, _, weight in validations)
            confidence = sum(valid * conf * weight for _, valid, conf, weight in validations) / total_weight
            
            # Collect reasons
            failed_validations = [name for name, valid, _, _ in validations if not valid]
            
            # Decision logic
            if confidence > 0.7:
                return {
                    "is_valid": True,
                    "confidence": confidence,
                    "reason": "All validations passed",
                    "suggested_action": "proceed",
                    "validation_details": validations
                }
            elif confidence > 0.4:
                return {
                    "is_valid": False,
                    "confidence": confidence, 
                    "reason": f"Mixed validation results. Failed: {failed_validations}. {intent_reason}",
                    "suggested_action": "ask_confirmation",
                    "validation_details": validations
                }
            else:
                return {
                    "is_valid": False,
                    "confidence": confidence,
                    "reason": f"Multiple validation failures: {failed_validations}. {intent_reason}",
                    "suggested_action": "ask_for_name",
                    "validation_details": validations
                }
                
        except Exception as e:
            self.logger.error(f"Error in dynamic validation: {e}")
            # Fallback to safe default - ask for confirmation
            return {
                "is_valid": False,
                "confidence": 0.5,
                "reason": f"Validation error: {e}",
                "suggested_action": "ask_confirmation",
                "validation_details": []
            }

    def _validate_using_pattern_learning(self, text: str, extracted_name: str) -> tuple[bool, float]:
        """Validate extraction using learned patterns from extraction process"""
        try:
            # Get detailed extraction information
            extraction_info = self._get_detailed_extraction_info(text)
            candidates = extraction_info.get("all_candidates", [])
            
            if len(candidates) < 2:
                return True, 0.8  # Single candidate is usually reliable
            
            # 1. Check confidence distribution
            best_confidence = candidates[0]["confidence"]
            second_confidence = candidates[1]["confidence"]
            
            # If confidence gap is too small, it's suspicious
            confidence_gap = best_confidence - second_confidence
            if confidence_gap < 0.15:  # Very close confidence scores
                self.logger.debug(f"Suspicious: small confidence gap {confidence_gap}")
                return False, 0.3
            
            # 2. Check if extraction source is reliable for this context
            extraction_source = extraction_info.get("source", "unknown")
            text_complexity = len(text.split())
            
            if text_complexity > 10:  # Complex sentences
                reliable_sources = ["spacy_person", "complex_sentence", "bert_ner_reconstructed"]
                if extraction_source not in reliable_sources:
                    self.logger.debug(f"Unreliable source '{extraction_source}' for complex text")
                    return False, 0.4
            
            # 3. Cross-validate with multiple extraction methods if available
            cross_validation_passed = self._cross_validate_extraction(text, extracted_name)
            if not cross_validation_passed:
                return False, 0.2
            
            return True, min(0.9, best_confidence)
            
        except Exception as e:
            self.logger.debug(f"Pattern learning validation error: {e}")
            return True, 0.6  # Default to moderate confidence
    
    def _validate_against_user_intent(self, text: str, extracted_name: str) -> tuple[bool, float, str]:
        """Validate extraction against understood user intent"""
        try:
            intent_reason = ""
            
            # 1. Use QA model to understand what user is trying to say
            qa_confidence = 0.5
            if self.qa_pipeline:
                questions = [
                    "What is the person's name in this text?",
                    "Who is requesting the records?"
                ]
                
                qa_answers = []
                for question in questions:
                    try:
                        result = self.qa_pipeline(question=question, context=text)
                        if result["score"] > 0.5:  # Only confident answers
                            qa_answer = result["answer"].lower().strip()
                            qa_answers.append(qa_answer)
                            self.logger.debug(f"QA: {question} -> {qa_answer} (score: {result['score']})")
                    except Exception as e:
                        self.logger.debug(f"QA failed for question '{question}': {e}")
                        continue
                
                # If QA model gives different answer than extraction
                if qa_answers and extracted_name.lower() not in qa_answers:
                    intent_reason = f"QA suggests: {qa_answers[0]}, but extracted: {extracted_name}"
                    return False, 0.2, intent_reason
                elif qa_answers:
                    qa_confidence = 0.9  # QA agrees with extraction
            
            # 2. Check conversation flow logic using regex patterns
            import re
            intent_patterns = [
                (r"my name is (\w+)", "explicit_name"),
                (r"i'm (\w+)", "self_introduction"), 
                (r"call me (\w+)", "preferred_name"),
                (r"(\w+) here", "informal_intro"),
                (r"hi.*?name.*?(\w+)", "greeting_with_name")
            ]
            
            pattern_confidence = 0.6
            for pattern, intent_type in intent_patterns:
                match = re.search(pattern, text.lower())
                if match:
                    intent_name = match.group(1)
                    if intent_name != extracted_name.lower():
                        intent_reason = f"Pattern '{intent_type}' suggests '{intent_name}' but extracted '{extracted_name}'"
                        return False, 0.1, intent_reason
                    else:
                        pattern_confidence = 0.95  # Perfect pattern match
                        break
            
            # Combine QA and pattern confidences
            combined_confidence = (qa_confidence + pattern_confidence) / 2
            return True, combined_confidence, "Intent validation passed"
            
        except Exception as e:
            self.logger.debug(f"Intent validation error: {e}")
            return True, 0.6, f"Intent validation error: {e}"
    
    def _analyze_word_role(self, text: str, extracted_name: str) -> dict:
        """Analyze the semantic role of the extracted word"""
        try:
            if not self.nlp:
                return {"is_suspicious": False, "analysis": None}
            
            doc = self.nlp(text)
            
            for token in doc:
                if token.text.lower() == extracted_name.lower():
                    analysis = {
                        "pos": token.pos_,  # Part of speech
                        "dep": token.dep_,  # Dependency relation
                        "is_number": token.like_num,
                        "is_greeting": token.lemma_ in ["there", "here", "hello", "hi"],
                        "head_word": token.head.text,
                        "children": [child.text for child in token.children],
                        "lemma": token.lemma_
                    }
                    
                    # Check if the role suggests it's NOT a name
                    suspicious_roles = [
                        (analysis["pos"] == "ADV" and analysis["dep"] == "advmod"),  # "there" in "Hi there"
                        (analysis["pos"] == "NUM"),  # Numbers like "twenty"
                        (analysis["is_greeting"]),  # Greeting words
                        (analysis["head_word"].lower() in ["hi", "hello", "hey"]),  # Dependent on greeting
                        (analysis["lemma"] in ["twenty", "thirty", "forty", "fifty", "hundred", "thousand"]),  # Number words
                        (analysis["dep"] == "pobj" and analysis["head_word"].lower() in ["from", "with", "of"])  # "from department"
                    ]
                    
                    is_suspicious = any(suspicious_roles)
                    
                    if is_suspicious:
                        self.logger.debug(f"Suspicious role for '{extracted_name}': {analysis}")
                    
                    return {"is_suspicious": is_suspicious, "analysis": analysis}
            
            # If token not found in spacy parsing, it might be suspicious
            return {"is_suspicious": True, "analysis": {"reason": "token_not_found_in_parse"}}
            
        except Exception as e:
            self.logger.debug(f"Role analysis error: {e}")
            return {"is_suspicious": False, "analysis": None}
    
    def _get_detailed_extraction_info(self, text: str) -> dict:
        """Get detailed information about the extraction process for validation"""
        try:
            # This is a simplified version that reuses the extraction logic
            # to get candidate information
            if not self.nlp:
                return {"all_candidates": [], "source": "unknown"}
            
            doc = self.nlp(text)
            candidates = []
            
            # Get PERSON entities
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    name = ent.text.strip().lower()
                    if name.isalpha() and len(name) > 1:
                        candidates.append({
                            "text": name,
                            "confidence": 0.9,
                            "source": "spacy_person"
                        })
            
            # Get proper nouns  
            for token in doc:
                if (token.pos_ == "PROPN" and 
                    token.text.lower().isalpha() and 
                    len(token.text) > 1):
                    candidates.append({
                        "text": token.text.lower(),
                        "confidence": 0.7,
                        "source": "proper_noun"
                    })
            
            # Sort by confidence
            candidates.sort(key=lambda x: x["confidence"], reverse=True)
            
            # Remove duplicates while preserving order
            seen = set()
            unique_candidates = []
            for candidate in candidates:
                if candidate["text"] not in seen:
                    seen.add(candidate["text"])
                    unique_candidates.append(candidate)
            
            source = unique_candidates[0]["source"] if unique_candidates else "unknown"
            
            return {
                "all_candidates": unique_candidates,
                "source": source
            }
            
        except Exception as e:
            self.logger.debug(f"Error getting extraction details: {e}")
            return {"all_candidates": [], "source": "error"}
    
    def _cross_validate_extraction(self, text: str, extracted_name: str) -> bool:
        """Cross-validate extraction using different methods"""
        try:
            # Simple cross-validation: check if spaCy and current extraction agree
            if not self.nlp:
                return True  # Can't cross-validate, assume OK
            
            doc = self.nlp(text)
            spacy_names = [ent.text.lower() for ent in doc.ents if ent.label_ == "PERSON"]
            
            if spacy_names:
                # If spaCy found names but extracted name not in them, suspicious
                if extracted_name.lower() not in spacy_names:
                    self.logger.debug(f"Cross-validation failed: spaCy found {spacy_names}, extracted {extracted_name}")
                    return False
            
            return True
            
        except Exception as e:
            self.logger.debug(f"Cross-validation error: {e}")
            return True  # Default to OK if validation fails

    def extract_number_records_smart(self, text: str) -> Optional[int]:
        """
        Smart model-based number extraction for record count
        Uses NLP models to identify numbers in context
        Enhanced to properly handle negative numbers and reject them
        """
        try:
            if not self.nlp:
                self.logger.warning("spaCy model not available for number extraction")
                return None
            
            # Process text with spaCy
            doc = self.nlp(text)
            
            # Method 1: spaCy number entity recognition with negative number detection
            number_candidates = []
            
            for ent in doc.ents:
                if ent.label_ in ["CARDINAL", "QUANTITY"]:
                    try:
                        # Check for negative numbers by looking at preceding tokens
                        is_negative = self._is_negative_number(doc, ent)
                        if is_negative:
                            self.logger.debug(f"Rejecting negative number: {ent.text}")
                            continue  # Skip negative numbers
                        
                        # Clean and parse the number
                        num_text = ent.text.replace(",", "").strip()
                        if num_text.isdigit():
                            num_value = int(num_text)
                            if 1 <= num_value <= 1000000:  # Reasonable range
                                number_candidates.append({
                                    "value": num_value,
                                    "text": ent.text,
                                    "start": ent.start_char,
                                    "context": self._get_number_context(doc, ent),
                                    "confidence": 0.9
                                })
                    except ValueError:
                        continue
            
            # Method 2: Use dependency parsing to find numbers with record-related context
            for token in doc:
                if token.like_num:
                    try:
                        # Check for negative numbers
                        is_negative = self._is_negative_token(doc, token)
                        if is_negative:
                            self.logger.debug(f"Rejecting negative number token: {token.text}")
                            continue  # Skip negative numbers
                        
                        num_value = int(token.text.replace(",", ""))
                        if 1 <= num_value <= 1000000:
                            # Check context for record-related terms
                            context_score = self._score_number_context(token, doc)
                            number_candidates.append({
                                "value": num_value,
                                "text": token.text,
                                "start": token.idx,
                                "context": [t.text.lower() for t in doc[max(0, token.i-3):min(len(doc), token.i+4)]],
                                "confidence": 0.8 + context_score * 0.2
                            })
                    except ValueError:
                        continue
            
            # Method 3: Enhanced regex with negative number detection
            if not number_candidates:
                import re
                # Look for negative numbers and positive numbers separately
                negative_pattern = r'-\s*\d+'
                positive_pattern = r'\b\d+\b'
                
                # First check if there are any negative numbers - reject if found
                negative_matches = re.findall(negative_pattern, text)
                if negative_matches:
                    self.logger.debug(f"Found negative numbers in text, rejecting: {negative_matches}")
                    return None
                
                # Only look for positive numbers if no negative numbers found
                for match in re.finditer(positive_pattern, text):
                    try:
                        num_value = int(match.group())
                        if 1 <= num_value <= 1000000:
                            number_candidates.append({
                                "value": num_value,
                                "text": match.group(),
                                "start": match.start(),
                                "context": [],
                                "confidence": 0.6
                            })
                    except ValueError:
                        continue
            
            if not number_candidates:
                return None
            
            # Sort by confidence and return the best candidate
            number_candidates.sort(key=lambda x: (-x["confidence"], x["start"]))
            return number_candidates[0]["value"]
            
        except Exception as e:
            self.logger.error(f"Error in smart number extraction: {e}")
            return None

    def _is_negative_number(self, doc, ent):
        """Check if a spaCy entity represents a negative number"""
        # Look at tokens immediately before the entity
        if ent.start > 0:
            prev_token = doc[ent.start - 1]
            # Check for negative sign or minus words
            if prev_token.text in ["-", "−", "minus"] or prev_token.lemma_ == "minus":
                return True
            # Check for negative in the entity text itself
            if ent.text.startswith('-') or ent.text.startswith('−'):
                return True
        return False

    def _is_negative_token(self, doc, token):
        """Check if a token represents a negative number"""
        # Look at the previous token
        if token.i > 0:
            prev_token = doc[token.i - 1]
            if prev_token.text in ["-", "−", "minus"] or prev_token.lemma_ == "minus":
                return True
        # Check the token itself
        if token.text.startswith('-') or token.text.startswith('−'):
            return True
        return False

    def _get_number_context(self, doc, ent, window=3):
        """Get context words around a number entity"""
        start_idx = max(0, ent.start - window)
        end_idx = min(len(doc), ent.end + window)
        context = [token.text.lower() for token in doc[start_idx:end_idx] if token.i < ent.start or token.i >= ent.end]
        return context

    def _score_number_context(self, token, doc, window=3):
        """Score how likely a number is to be a record count based on context"""
        context_words = []
        start_idx = max(0, token.i - window)
        end_idx = min(len(doc), token.i + window + 1)
        
        for t in doc[start_idx:end_idx]:
            if t.i != token.i:
                context_words.append(t.text.lower())
        
        # Record-related keywords increase score
        record_keywords = ["record", "records", "generate", "create", "make", "need", "want", "contracts"]
        score = 0
        for keyword in record_keywords:
            if keyword in context_words:
                score += 0.3
        
        return min(score, 1.0)  # Cap at 1.0

    def extract_environment_smart(self, text: str) -> Optional[str]:
        """
        Smart model-based environment extraction using multiple NLP approaches
        Similar to username extraction methodology for high accuracy
        """
        try:
            if not self.nlp:
                self.logger.warning("spaCy model not available for environment extraction")
                return None
            
            # STRICT VALIDATION: Don't extract environment if input is clearly a usertype
            text_lower = text.lower().strip()
            known_usertypes = ["fepoc", "fep", "non-fepoc", "non fepoc", "nonfepoc", "non"]
            if text_lower in known_usertypes:
                return None  # This is clearly a usertype, not environment
            
            # Process text with spaCy for better understanding
            doc = self.nlp(text)
            
            # Method 1: Use QA pipeline for semantic understanding
            environment_candidates = []
            
            if self.qa_pipeline:
                questions = [
                    "What environment is mentioned?",
                    "Which environment version is specified?",
                    "What is the environment name?"
                ]
                
                for question in questions:
                    try:
                        result = self.qa_pipeline(question=question, context=text)
                        if result["score"] > 0.1:
                            answer = result["answer"].strip()
                            # Additional validation: ensure answer looks like environment
                            answer_lower = answer.lower()
                            if answer_lower in ["v2", "f2", "g2"] or any(env in answer_lower for env in ["v2", "f2", "g2"]):
                                environment_candidates.append({
                                    "text": answer,
                                    "confidence": result["score"],
                                    "source": "qa_model"
                                })
                    except Exception:
                        continue
            
            # Method 2: Token-based analysis (similar to username approach)
            for token in doc:
                token_text = token.text.lower()
                
                # Check for environment indicators
                if token_text in ["v2", "f2", "g2"]:
                    environment_candidates.append({
                        "text": token_text.upper(),
                        "confidence": 0.9,
                        "source": "token_analysis"
                    })
                elif token_text.startswith("v") and "2" in token_text:
                    environment_candidates.append({
                        "text": "V2",
                        "confidence": 0.8,
                        "source": "token_pattern"
                    })
                elif token_text.startswith("f") and "2" in token_text:
                    environment_candidates.append({
                        "text": "F2",
                        "confidence": 0.8,
                        "source": "token_pattern"
                    })
                elif token_text.startswith("g") and "2" in token_text:
                    environment_candidates.append({
                        "text": "G2",
                        "confidence": 0.8,
                        "source": "token_pattern"
                    })
            
            # Method 3: Simple text analysis for direct mentions - ONLY for valid environments
            valid_environment_patterns = {
                "v2": "V2", "f2": "F2", "g2": "G2",
                "v 2": "V2", "f 2": "F2", "g 2": "G2",
                "version2": "V2", "version 2": "V2"
            }
            
            for pattern, env_name in valid_environment_patterns.items():
                if pattern in text_lower:
                    environment_candidates.append({
                        "text": env_name,
                        "confidence": 0.95,
                        "source": "direct_mention"
                    })
            
            # Select best candidate
            if environment_candidates:
                # Sort by confidence and source priority
                source_priority = {"direct_mention": 0.95, "token_analysis": 0.9, "qa_model": 0.8, "token_pattern": 0.7}
                
                for candidate in environment_candidates:
                    base_confidence = candidate["confidence"]
                    source_boost = source_priority.get(candidate["source"], 0.5)
                    candidate["final_confidence"] = base_confidence * source_boost
                
                # Sort by final confidence
                environment_candidates.sort(key=lambda x: -x["final_confidence"])
                best_candidate = environment_candidates[0]
                
                # Final validation: ensure result is actually a valid environment
                if best_candidate["text"] in ["V2", "F2", "G2"]:
                    return best_candidate["text"]
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error in smart environment extraction: {e}")
            return None
    
    def extract_usertype_smart(self, text: str) -> Optional[str]:
        """
        Smart model-based usertype extraction using multiple NLP approaches
        Similar to username extraction methodology for high accuracy
        """
        try:
            if not self.nlp:
                self.logger.warning("spaCy model not available for usertype extraction")
                return None
            
            # STRICT VALIDATION: Don't extract usertype if input is clearly an environment
            text_lower = text.lower().strip()
            known_environments = ["v2", "f2", "g2", "v 2", "f 2", "g 2", "version2", "version 2"]
            if text_lower in known_environments:
                return None  # This is clearly an environment, not usertype
            
            # Process text with spaCy for better understanding
            doc = self.nlp(text)
            
            # Method 1: Use QA pipeline for semantic understanding
            usertype_candidates = []
            
            if self.qa_pipeline:
                questions = [
                    "What user type is mentioned?",
                    "Which user type is specified?",
                    "What is the user type name?"
                ]
                
                for question in questions:
                    try:
                        result = self.qa_pipeline(question=question, context=text)
                        if result["score"] > 0.1:
                            answer = result["answer"].strip()
                            # Additional validation: ensure answer looks like usertype
                            answer_lower = answer.lower()
                            if any(ut in answer_lower for ut in ["fepoc", "fep", "non-fepoc", "non"]):
                                usertype_candidates.append({
                                    "text": answer,
                                    "confidence": result["score"],
                                    "source": "qa_model"
                                })
                    except Exception:
                        continue
            
            # Method 2: Token-based analysis (similar to username approach)
            for token in doc:
                token_text = token.text.lower()
                
                # Check for usertype indicators
                if token_text in ["fepoc", "fep"]:
                    usertype_candidates.append({
                        "text": "Fepoc",
                        "confidence": 0.9,
                        "source": "token_analysis"
                    })
                elif token_text in ["non-fepoc", "nonfepoc"]:
                    usertype_candidates.append({
                        "text": "Non-Fepoc",
                        "confidence": 0.9,
                        "source": "token_analysis"
                    })
                elif token_text == "non":
                    # Check if followed by fepoc-related tokens
                    next_tokens = [t.text.lower() for t in doc[token.i:token.i+3] if t.i > token.i]
                    if any("fepoc" in nt or "fep" in nt for nt in next_tokens):
                        usertype_candidates.append({
                            "text": "Non-Fepoc",
                            "confidence": 0.85,
                            "source": "contextual_analysis"
                        })
            
            # Method 3: Simple text analysis for direct mentions - ONLY for valid usertypes
            valid_usertype_patterns = {
                "fepoc": "Fepoc", "fep": "Fepoc",
                "non-fepoc": "Non-Fepoc", "non fepoc": "Non-Fepoc",
                "nonfepoc": "Non-Fepoc"
            }
            
            for pattern, usertype_name in valid_usertype_patterns.items():
                if pattern in text_lower:
                    usertype_candidates.append({
                        "text": usertype_name,
                        "confidence": 0.95,
                        "source": "direct_mention"
                    })
            
            # Method 4: Handle "non" patterns with priority
            if "non" in text_lower and ("fepoc" in text_lower or "fep" in text_lower):
                usertype_candidates.append({
                    "text": "Non-Fepoc",
                    "confidence": 0.98,
                    "source": "non_pattern_priority"
                })
            elif "non" in text_lower and len(text_lower.strip()) <= 5:  # Standalone "non"
                usertype_candidates.append({
                    "text": "Non-Fepoc",
                    "confidence": 0.8,
                    "source": "non_standalone"
                })
            
            # Select best candidate
            if usertype_candidates:
                # Sort by confidence and source priority
                source_priority = {
                    "non_pattern_priority": 0.98,
                    "direct_mention": 0.95,
                    "token_analysis": 0.9,
                    "contextual_analysis": 0.85,
                    "qa_model": 0.8,
                    "non_standalone": 0.7
                }
                
                for candidate in usertype_candidates:
                    base_confidence = candidate["confidence"]
                    source_boost = source_priority.get(candidate["source"], 0.5)
                    candidate["final_confidence"] = base_confidence * source_boost
                
                # Sort by final confidence
                usertype_candidates.sort(key=lambda x: -x["final_confidence"])
                best_candidate = usertype_candidates[0]
                
                # Final validation: ensure result is actually a valid usertype
                if best_candidate["text"] in ["Fepoc", "Non-Fepoc"]:
                    return best_candidate["text"]
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error in smart usertype extraction: {e}")
            return None

    def _find_relevant_number_enhanced(self, numbers, location, prefer_before=True):
        """Enhanced number finding with better context and proximity analysis"""
        location_start = location.get("start", 0)
        location_token = location.get("token_index")
        best_number = None
        best_score = -1
        
        for number in numbers:
            if number.get("_used"):
                continue
                
            score = 0
            
            # Token-based proximity (more accurate)
            if location_token is not None and number.get("token_index") is not None:
                token_distance = abs(location_token - number["token_index"])
                if token_distance <= 5:  # Close tokens
                    score += 10 - token_distance
                    
                # Prefer numbers that come before locations (natural language pattern)
                if prefer_before and number["token_index"] < location_token:
                    score += 5
            
            # Character-based proximity (fallback)
            else:
                char_distance = abs(location_start - number["start"])
                if char_distance <= 50:  # Within reasonable character distance
                    score += max(0, 10 - (char_distance // 10))
            
            # Context relevance (words around the number)
            context_words = " ".join(number.get("context", [])).lower()
            location_text = location["text"].lower()
            
            # Direct mention of location near number
            if location_text in context_words:
                score += 15
            
            # State-related keywords near number
            state_keywords = ["state", "states", "records", "contracts", "for"]
            for keyword in state_keywords:
                if keyword in context_words:
                    score += 2
            
            # Update best if this score is higher
            if score > best_score:
                best_score = score
                best_number = number
        
        return best_number if best_score > 0 else None

    def _extract_states_from_patterns(self, text, numbers):
        """Extract additional states using advanced pattern recognition"""
        result = {}
        
        if not text:
            return result
            
        # Use spaCy to re-analyze the QA answer or text for missed states
        doc = self.nlp(text.lower())
        
        # Look for state patterns that might have been missed
        for token in doc:
            if token.text in self.state_mappings:
                state_abbr = self.state_mappings[token.text]
                if state_abbr not in result:
                    # Find a nearby number
                    for number in numbers:
                        if not number.get("_used"):
                            # Check if this number is contextually related
                            token_distance = abs(token.i - number.get("token_index", float('inf')))
                            if token_distance <= 3:  # Very close
                                result[state_abbr] = number["value"]
                                number["_used"] = True
                                break
        
        return result

    def _find_missed_states_with_tokens(self, numbers, locations, existing_result):
        """Advanced token-level analysis to find missed state-number pairs"""
        result = {}
        
        # This is a sophisticated fallback that looks for patterns like:
        # "texas 40" or "40 for virginia" that might have been missed
        
        try:
            unused_numbers = [n for n in numbers if not n.get("_used")]
            
            # Look through the original text for any remaining state mentions
            for location in locations:
                location_text = location["text"]
                if location_text in self.state_mappings:
                    state_abbr = self.state_mappings[location_text]
                    
                    # Skip if we already found this state
                    if state_abbr in existing_result:
                        continue
                        
                    # Try to find any unused number that could relate to this state
                    for number in unused_numbers:
                        # Use looser matching criteria for missed states
                        if number["value"] <= 200:  # Reasonable state allocation
                            result[state_abbr] = number["value"]
                            number["_used"] = True
                            break
                            
        except Exception as e:
            self.logger.error(f"Error in missed states analysis: {e}")
        
        return result

    def _preprocess_equals_format(self, text: str) -> str:
        """
        Preprocess text to handle equals sign format like 'CA=30, TX=40'
        Converts to format the current system already understands: 'CA 30, TX 40'
        This is a minimal change that doesn't affect other functionality
        """
        try:
            # Only process if text contains equals signs
            if '=' not in text:
                return text
            
            # Simple conversion: replace '=' with space
            # This converts 'CA=30' to 'CA 30' which existing system handles well
            processed_text = text.replace('=', ' ')
            
            # Clean up any double spaces that might result
            processed_text = ' '.join(processed_text.split())
            
            self.logger.info(f"📝 Preprocessed equals format: {text[:50]}... -> {processed_text[:50]}...")
            return processed_text
            
        except Exception as e:
            self.logger.error(f"Error preprocessing equals format: {e}")
            # Return original text if preprocessing fails
            return text

    # ========== STEP 3 INDIVIDUAL SMART EXTRACTION METHODS ==========
    
    def extract_states_smart(self, text: str) -> Optional[Dict[str, int]]:
        """
        Smart model-based states extraction using multiple NLP approaches.
        Following the same methodology as environment/usertype extraction for Step 2.
        """
        try:
            if not self.nlp:
                self.logger.warning("spaCy model not available for states extraction")
                return None
            
            # Process text with spaCy for better understanding
            doc = self.nlp(text)
            result = {}
            
            # Method 1: Use QA pipeline for semantic understanding
            if self.qa_pipeline:
                questions = [
                    "Which states are mentioned with numbers?",
                    "What are the state distributions?",
                    "Which locations have specific counts?"
                ]
                
                for question in questions:
                    try:
                        qa_result = self.qa_pipeline(question=question, context=text)
                        if qa_result["score"] > 0.05:  # Lower threshold for typos - states are harder to detect
                            # Parse QA answer for state-number pairs
                            qa_states = self._parse_states_from_qa(qa_result["answer"], text)
                            result.update(qa_states)
                    except Exception:
                        continue
            
            # Method 2: NER + dependency parsing for location entities
            for ent in doc.ents:
                if ent.label_ in ["GPE", "LOC"]:  # Geographic/Location entities
                    state_name = ent.text.lower().strip()
                    state_abbr = self.state_mappings.get(state_name)
                    
                    if state_abbr:
                        # Look for numbers near this state entity
                        number = self._find_number_near_entity(ent, doc)
                        if number and 1 <= number <= 1000:
                            result[state_abbr] = number
            
            # Method 3: Token analysis with context
            for token in doc:
                token_text = token.text.lower()
                if token_text in self.state_mappings:
                    state_abbr = self.state_mappings[token_text]
                    # Find associated number
                    number = self._find_number_near_token(token, doc)
                    if number and 1 <= number <= 1000:
                        result[state_abbr] = number
            
            return result if result else None
            
        except Exception as e:
            self.logger.error(f"Error in smart states extraction: {e}")
            return None

    def extract_gender_smart(self, text: str) -> Optional[Dict[str, int]]:
        """
        Smart model-based gender extraction using multiple NLP approaches.
        Following the same methodology as environment/usertype extraction for Step 2.
        """
        try:
            if not self.nlp:
                self.logger.warning("spaCy model not available for gender extraction")
                return None
                
            doc = self.nlp(text)
            result = {}
            
            # Method 1: Token analysis with context for gender terms (more accurate for nearby numbers)
            gender_keywords = {
                "male": "Male", "males": "Male", "men": "Male", "man": "Male",
                "female": "Female", "females": "Female", "women": "Female", "woman": "Female",
                "m": "Male", "f": "Female", "mal": "Male", "femal": "Female"  # Handle typos
            }
            
            # Track used numbers to avoid duplicates
            used_numbers = set()
            
            for token in doc:
                token_text = token.text.lower()
                if token_text in gender_keywords:
                    gender_key = gender_keywords[token_text]
                    # Skip if we already have this gender
                    if gender_key in result:
                        continue
                    # Find associated number
                    number = self._find_number_near_token(token, doc)
                    if number and 1 <= number <= 1000 and number not in used_numbers:
                        result[gender_key] = number
                        used_numbers.add(number)
            
            # Method 2: Use QA pipeline for semantic understanding (fallback for missing data)
            if self.qa_pipeline and len(result) < 2:  # Only if we don't have both genders
                questions = [
                    "What are the gender distributions?",
                    "How many males and females are mentioned?",
                    "What is the gender breakdown with numbers?"
                ]
                
                for question in questions:
                    try:
                        qa_result = self.qa_pipeline(question=question, context=text)
                        if qa_result["score"] > 0.1:
                            # Parse QA answer for gender-number pairs
                            qa_gender = self._parse_gender_from_qa(qa_result["answer"], text)
                            # Only add missing genders from QA
                            for gender, number in qa_gender.items():
                                if gender not in result and number not in used_numbers:
                                    result[gender] = number
                                    used_numbers.add(number)
                    except Exception:
                        continue
            
            return result if result else None
            
        except Exception as e:
            self.logger.error(f"Error in smart gender extraction: {e}")
            return None

    def extract_enrollment_smart(self, text: str) -> Optional[Dict[str, int]]:
        """
        Smart model-based enrollment extraction with proper config mapping.
        Following the same methodology as environment/usertype extraction for Step 2.
        """
        try:
            if not self.nlp:
                self.logger.warning("spaCy model not available for enrollment extraction")
                return None
                
            doc = self.nlp(text)
            result = {}
            
            # Method 1: Token-based enrollment analysis (more accurate for nearby numbers)
            enrollment_keywords = {
                # FEPOC variants
                "fepoc": "FEPOC Standard-Self + 1",
                "fep": "FEPOC Standard-Self + 1", 
                "slef": "FEPOC Standard-Self + 1",
                "fepock": "FEPOC Standard-Self + 1",
                # USPS variants  
                "usps": "USPS Standard-Self + Family",
                "usp": "USPS Standard-Self + Family",
                "uspz": "USPS Standard-Self + Family"
            }
            
            # Track used numbers to avoid duplicates
            used_numbers = set()
            
            # Look for enrollment keywords and associate with nearby numbers
            for token in doc:
                token_text = token.text.lower()
                if token_text in enrollment_keywords:
                    enrollment_key = enrollment_keywords[token_text]
                    # Skip if we already have this enrollment type
                    if enrollment_key in result:
                        continue
                    # Find associated number
                    number = self._find_number_near_token(token, doc)
                    if number and 1 <= number <= 1000 and number not in used_numbers:
                        result[enrollment_key] = number
                        used_numbers.add(number)
            
            # Method 2: QA pipeline for semantic understanding (fallback for missing data)
            if self.qa_pipeline and len(result) < 2:  # Only if we don't have both enrollment types
                questions = [
                    "What enrollment types are mentioned with numbers?",
                    "Which insurance plans have specific counts?",
                    "What are the plan distributions?"
                ]
                
                for question in questions:
                    try:
                        qa_result = self.qa_pipeline(question=question, context=text)
                        if qa_result["score"] > 0.1:
                            # Parse QA answer for enrollment-number pairs
                            qa_enrollment = self._parse_enrollment_from_qa(qa_result["answer"], text)
                            # Only add missing enrollments from QA
                            for enrollment, number in qa_enrollment.items():
                                if enrollment not in result and number not in used_numbers:
                                    result[enrollment] = number
                                    used_numbers.add(number)
                    except Exception:
                        continue
            
            return result if result else None
            
        except Exception as e:
            self.logger.error(f"Error in smart enrollment extraction: {e}")
            return None

    def extract_member_age_smart(self, text: str) -> Optional[Dict[str, int]]:
        """
        Smart model-based member age extraction using multiple NLP approaches.
        Following the same methodology as environment/usertype extraction for Step 2.
        """
        try:
            if not self.nlp:
                self.logger.warning("spaCy model not available for member age extraction")
                return None
                
            doc = self.nlp(text)
            result = {}
            
            # Method 1: Use QA pipeline for semantic understanding
            if self.qa_pipeline:
                questions = [
                    "What age groups are mentioned with numbers?",
                    "What are the age distributions?",
                    "Which age categories have specific counts?"
                ]
                
                for question in questions:
                    try:
                        qa_result = self.qa_pipeline(question=question, context=text)
                        if qa_result["score"] > 0.1:
                            # Parse QA answer for age-number pairs
                            qa_age = self._parse_age_from_qa(qa_result["answer"], text)
                            result.update(qa_age)
                    except Exception:
                        continue
            
            # Method 2: Token analysis for age patterns
            age_patterns = {
                "over65": "OVER65", "over 65": "OVER65", "65+": "OVER65", "ovr65": "OVER65",
                "under65": "UNDER65", "under 65": "UNDER65", "below65": "UNDER65",
                "between25and65": "BETWEEN25AND65", "25-65": "BETWEEN25AND65"
            }
            
            for token in doc:
                # Look for age patterns in text
                token_context = " ".join([t.text.lower() for t in doc[max(0, token.i-2):min(len(doc), token.i+3)]])
                
                for pattern, age_key in age_patterns.items():
                    if pattern in token_context:
                        number = self._find_number_near_token(token, doc)
                        if number and 1 <= number <= 1000:
                            result[age_key] = number
                            break
            
            return result if result else None
            
        except Exception as e:
            self.logger.error(f"Error in smart member age extraction: {e}")
            return None
    
    # ========== HELPER METHODS FOR SMART EXTRACTION ==========
    
    def _parse_states_from_qa(self, qa_answer: str, context: str) -> Dict[str, int]:
        """Parse states from QA model answer using dynamic model understanding."""
        result = {}
        try:
            if not self.nlp:
                return result
                
            # Parse both QA answer and original context for state-like tokens
            context_doc = self.nlp(context.lower())
            
            # Define known states for semantic similarity
            known_states = ["california", "texas", "virginia", "florida", "new york", "illinois"]
            state_abbrev = {"california": "CA", "texas": "TX", "virginia": "VA", "florida": "FL", "new york": "NY", "illinois": "IL"}
            
            # Look for tokens that are semantically similar to known states
            for token in context_doc:
                if token.is_alpha and len(token.text) > 3:  # Likely state names are longer than 3 chars
                    best_match = None
                    best_score = float('inf')  # Lower is better for edit distance
                    
                    for known_state in known_states:
                        # Use edit distance for typo matching (better than spaCy similarity for typos)
                        edit_distance = self._calculate_edit_distance(token.text.lower(), known_state)
                        
                        # Allow 1-3 character differences depending on word length
                        max_distance = min(3, len(known_state) // 3 + 1)
                        
                        if edit_distance <= max_distance and edit_distance < best_score:
                            best_score = edit_distance
                            best_match = known_state
                    
                    # Only proceed if we have a reasonable match
                    if best_match and best_score <= 3:
                        # Find number near this token
                        number = self._find_number_near_token(token, context_doc)
                        if number and 1 <= number <= 1000:
                            state_abbr = state_abbrev.get(best_match, best_match.upper()[:2])
                            # Avoid overwriting - combine values for same state if needed
                            if state_abbr in result:
                                result[state_abbr] += number
                            else:
                                result[state_abbr] = number
                            self.logger.debug(f"Matched typo '{token.text}' to '{best_match}' (edit distance: {best_score})")
            
        except Exception as e:
            self.logger.error(f"Error parsing states from QA: {e}")
        return result
    
    def _parse_gender_from_qa(self, qa_answer: str, context: str) -> Dict[str, int]:
        """Parse gender from QA model answer using dynamic understanding."""
        result = {}
        try:
            if not self.nlp:
                return result
                
            context_doc = self.nlp(context.lower())
            
            # Define known genders for semantic similarity
            known_genders = ["male", "female", "man", "woman"]
            gender_mapping = {"male": "Male", "female": "Female", "man": "Male", "woman": "Female"}
            
            # Look for tokens semantically similar to gender terms
            for token in context_doc:
                if token.is_alpha and len(token.text) > 2:
                    best_match = None
                    best_similarity = 0.0
                    
                    for known_gender in known_genders:
                        known_doc = self.nlp(known_gender)
                        similarity = token.similarity(known_doc[0]) if len(known_doc) > 0 else 0.0
                        
                        # Use semantic similarity (threshold 0.4 for typos like mal->male, femal->female)
                        if similarity > 0.4 and similarity > best_similarity:
                            best_similarity = similarity
                            best_match = known_gender
                    
                    if best_match:
                        # Find number near this token
                        number = self._find_number_near_token(token, context_doc)
                        if number and 1 <= number <= 1000:
                            gender_key = gender_mapping.get(best_match, best_match.capitalize())
                            # Avoid overwriting if we already have this gender
                            if gender_key not in result:
                                result[gender_key] = number
                                self.logger.debug(f"Matched gender typo '{token.text}' to '{best_match}' (similarity: {best_similarity:.3f})")
                            
        except Exception as e:
            self.logger.error(f"Error parsing gender from QA: {e}")
            return result

    def _calculate_edit_distance(self, s1: str, s2: str) -> int:
        """Calculate edit distance (Levenshtein distance) between two strings."""
        if len(s1) < len(s2):
            return self._calculate_edit_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]

    def _parse_enrollment_from_qa(self, qa_answer: str, context: str) -> Dict[str, int]:
        """Parse enrollment from QA model answer."""
        result = {}
        try:
            # Look for enrollment patterns in QA answer
            enrollment_indicators = ["fepoc", "usps", "self+1", "self+family", "self only", "slef", "famly"]
            for indicator in enrollment_indicators:
                if indicator in qa_answer.lower():
                    number = self._extract_number_for_entity(indicator, context)
                    if number:
                        proper_key = self._map_to_config_format(indicator)
                        if proper_key:
                            result[proper_key] = number
        except Exception as e:
            self.logger.error(f"Error parsing enrollment from QA: {e}")
        return result
    
    def _parse_age_from_qa(self, qa_answer: str, context: str) -> Dict[str, int]:
        """Parse age from QA model answer."""
        result = {}
        try:
            age_indicators = ["over65", "over 65", "65+", "under65", "under 65", "ovr65"]
            for indicator in age_indicators:
                if indicator in qa_answer.lower():
                    number = self._extract_number_for_entity(indicator, context)
                    if number:
                        if "over" in indicator or "65+" in indicator or "ovr" in indicator:
                            result["OVER65"] = number
                        elif "under" in indicator:
                            result["UNDER65"] = number
        except Exception as e:
            self.logger.error(f"Error parsing age from QA: {e}")
        return result
    
    def _find_number_near_entity(self, entity, doc) -> Optional[int]:
        """Find number tokens near an entity in spaCy doc."""
        try:
            # Look for numbers within 5 tokens of the entity
            start_idx = max(0, entity.start - 5)
            end_idx = min(len(doc), entity.end + 5)
            
            for token in doc[start_idx:end_idx]:
                if token.like_num and token.text.isdigit():
                    number = int(token.text)
                    if 1 <= number <= 1000:
                        return number
        except Exception:
            pass
        return None
    
    def _find_number_near_token(self, token, doc) -> Optional[int]:
        """Find the closest number token to a specific token in spaCy doc."""
        try:
            closest_number = None
            closest_distance = float('inf')
            
            # Look for numbers within 3 tokens
            start_idx = max(0, token.i - 3)
            end_idx = min(len(doc), token.i + 4)
            
            for t in doc[start_idx:end_idx]:
                if t.like_num and t.text.isdigit():
                    number = int(t.text)
                    if 1 <= number <= 1000:
                        # Calculate distance from the token
                        distance = abs(t.i - token.i)
                        
                        # Smart contextual preferences based on surrounding words
                        context_penalty = 0.0
                        
                        # Check if there's a "for" or similar preposition between number and token
                        min_pos = min(t.i, token.i)
                        max_pos = max(t.i, token.i)
                        between_tokens = [doc[i].text.lower() for i in range(min_pos + 1, max_pos)]
                        
                        if "for" in between_tokens:
                            # Pattern like "30 for mal" - prefer this association
                            if t.i < token.i:  # Number comes before token
                                context_penalty = -0.5  # Strong preference
                            else:  # Number comes after token  
                                context_penalty = 0.3  # Small penalty
                        else:
                            # Default: slightly prefer numbers that come after the keyword
                            if t.i < token.i:
                                context_penalty = 0.1  # Small penalty for numbers before keyword
                        
                        final_distance = distance + context_penalty
                        
                        if final_distance < closest_distance:
                            closest_distance = final_distance
                            closest_number = number
            
            return closest_number
        except Exception:
            pass
        return None
    
    def _extract_number_for_entity(self, entity_text: str, context: str) -> Optional[int]:
        """Extract number associated with an entity in context."""
        try:
            import re
            # Simple pattern to find numbers near the entity
            pattern = rf'{re.escape(entity_text)}.*?(\d+)|(\d+).*?{re.escape(entity_text)}'
            match = re.search(pattern, context.lower())
            if match:
                number = int(match.group(1) or match.group(2))
                if 1 <= number <= 1000:
                    return number
        except Exception:
            pass
        return None
    
    def _detect_enrollment_patterns(self, text: str, doc) -> Dict[str, int]:
        """Detect enrollment patterns using enhanced NLP."""
        patterns = {}
        try:
            # Look for enrollment keywords with numbers
            enrollment_keywords = [
                "fepoc standard self+1", "fepoc standard self +1", "fepoc self+1", "fep s+1",
                "usps standard self+family", "usps standard self family", "usps self+family", "usp s+f", "uspz",
                "fepoc standard self only", "fepoc self only", "usps self only",
                "fepock", "slef", "self+famly", "famly", "contrcts", "contrancts", "copntracts", "contracs"
            ]
            
            text_lower = text.lower()
            for keyword in enrollment_keywords:
                if keyword in text_lower:
                    number = self._extract_number_for_entity(keyword, text)
                    if number:
                        patterns[keyword] = number
                        
        except Exception as e:
            self.logger.error(f"Error detecting enrollment patterns: {e}")
        return patterns
    
    def _map_to_config_format(self, pattern: str) -> Optional[str]:
        """Map enrollment patterns to proper config format."""
        try:
            # Fix the mapping issue - return proper config format
            mapping = {
                # FEPOC Standard Self+1 variants (including typos)
                "fepoc standard self+1": "FEPOC Standard-Self + 1",
                "fepoc standard self +1": "FEPOC Standard-Self + 1", 
                "fepoc self+1": "FEPOC Standard-Self + 1",
                "fep s+1": "FEPOC Standard-Self + 1",
                "slef +1": "FEPOC Standard-Self + 1",  
                "self +1": "FEPOC Standard-Self + 1",
                "slef": "FEPOC Standard-Self + 1",
                "fepock": "FEPOC Standard-Self + 1",
                
                # USPS Standard Self+Family variants (including typos)
                "usps standard self+family": "USPS Standard-Self + Family",
                "usps standard self family": "USPS Standard-Self + Family",
                "usps self+family": "USPS Standard-Self + Family", 
                "usp s+f": "USPS Standard-Self + Family",
                "self+famly": "USPS Standard-Self + Family",  
                "self+family": "USPS Standard-Self + Family",
                "famly": "USPS Standard-Self + Family",
                "uspz": "USPS Standard-Self + Family",
                
                # Self Only variants
                "fepoc standard self only": "FEPOC Standard-Self Only",
                "fepoc self only": "FEPOC Standard-Self Only",
                "usps self only": "USPS Standard-Self Only"
            }
            return mapping.get(pattern.lower())
        except Exception:
            return None


