"""
Streamlined BERT Chatbot for Synthetic Data Generation
=====================================================

Refactored and optimized version of the BERT chatbot with
reduced redundancy and improved maintainability.
"""

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForTokenClassification
import re
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import logging

from config import *
from utils import save_form_data_to_json, setup_logging
from extractors import EntityExtractors


class BERTChatbot:
    """
    Streamlined BERT-based chatbot for synthetic data generation.
    """
    
    def __init__(self):
        self.setup_logging()
        self.initialize_models()
        self.initialize_data_structure()
        self.initialize_conversation_flow()
        self.extractors = EntityExtractors(self)
        
    def setup_logging(self):
        """Setup logging configuration."""
        setup_logging()
        self.logger = logging.getLogger(__name__)
        
    def initialize_models(self):
        """Initialize BERT models with error handling."""
        try:
            # Initialize BERT tokenizer and model
            model_name = "bert-base-uncased"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.eval()
            
            # Initialize NER model
            ner_model_name = "dbmdz/bert-large-cased-finetuned-conll03-english"
            self.ner_tokenizer = AutoTokenizer.from_pretrained(ner_model_name)
            self.ner_model = AutoModelForTokenClassification.from_pretrained(ner_model_name)
            self.ner_model.eval()
            
            # Initialize sentence transformer
            try:
                from sentence_transformers import SentenceTransformer
                self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
                self.logger.info("Sentence transformer model loaded successfully")
            except ImportError:
                self.sentence_model = None
                self.logger.warning("Sentence transformers not available")
            
            # Initialize spaCy
            try:
                import spacy
                self.nlp = spacy.load("en_core_web_sm")
                self.logger.info("spaCy model loaded successfully")
            except (ImportError, OSError):
                self.nlp = None
                self.logger.warning("spaCy model not available")
                
            self.logger.info("BERT models initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Error initializing models: {e}")
            # Set None values for graceful degradation
            self.tokenizer = None
            self.model = None
            self.ner_model = None
            self.sentence_model = None
            self.nlp = None
    
    def initialize_data_structure(self):
        """Initialize the form data structure."""
        self.form_data = DEFAULT_FORM_DATA.copy()
        
    def initialize_conversation_flow(self):
        """Initialize conversation flow."""
        self.conversation_steps = CONVERSATION_STEPS
        
        # Initialize session state if using Streamlit
        if 'chatbot_step' not in st.session_state:
            st.session_state.chatbot_step = 0
        if 'chatbot_data' not in st.session_state:
            st.session_state.chatbot_data = self.form_data.copy()
        if 'conversation_history' not in st.session_state:
            st.session_state.conversation_history = []
            
    def get_current_step(self) -> Dict:
        """Get current conversation step."""
        step_index = st.session_state.chatbot_step
        if step_index < len(self.conversation_steps):
            return self.conversation_steps[step_index]
        return {"key": "complete", "question": "Conversation completed."}
    
    def encode_text(self, text: str) -> torch.Tensor:
        """Encode text using BERT."""
        if not self.tokenizer or not self.model:
            return None
            
        try:
            with torch.no_grad():
                inputs = self.tokenizer(
                    text, 
                    return_tensors="pt", 
                    padding=True, 
                    truncation=True, 
                    max_length=512
                )
                outputs = self.model(**inputs)
                return outputs.last_hidden_state.mean(dim=1)
        except Exception as e:
            self.logger.error(f"Error encoding text: {e}")
            return None
    
    def calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts."""
        if self.sentence_model:
            try:
                embeddings = self.sentence_model.encode([text1, text2])
                similarity = torch.cosine_similarity(
                    torch.tensor(embeddings[0]).unsqueeze(0),
                    torch.tensor(embeddings[1]).unsqueeze(0)
                ).item()
                return max(0.0, min(1.0, similarity))
            except Exception as e:
                self.logger.error(f"Error calculating similarity: {e}")
        
        # Fallback to simple word overlap
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        if not words1 or not words2:
            return 0.0
        
        overlap = len(words1.intersection(words2))
        total = len(words1.union(words2))
        return overlap / total if total > 0 else 0.0
    
    def extract_entities_with_ner(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities using BERT NER."""
        if not self.ner_model or not self.ner_tokenizer:
            return {}
            
        try:
            # Tokenize and predict
            inputs = self.ner_tokenizer(
                text, 
                return_tensors="pt", 
                padding=True, 
                truncation=True,
                max_length=512
            )
            
            with torch.no_grad():
                outputs = self.ner_model(**inputs)
                predictions = torch.argmax(outputs.logits, dim=2)
            
            # Decode predictions
            tokens = self.ner_tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
            labels = [self.ner_model.config.id2label[pred.item()] for pred in predictions[0]]
            
            # Group entities
            entities = {"PERSON": [], "ORG": [], "LOC": [], "MISC": []}
            current_entity = ""
            current_label = ""
            
            for token, label in zip(tokens, labels):
                if token.startswith("##"):
                    if current_entity:
                        current_entity += token[2:]
                elif label.startswith("B-"):
                    if current_entity and current_label:
                        entity_type = current_label.split("-")[1]
                        if entity_type in entities:
                            entities[entity_type].append(current_entity)
                    current_entity = token
                    current_label = label
                elif label.startswith("I-") and current_entity:
                    current_entity += " " + token
                else:
                    if current_entity and current_label:
                        entity_type = current_label.split("-")[1]
                        if entity_type in entities:
                            entities[entity_type].append(current_entity)
                    current_entity = ""
                    current_label = ""
            
            # Clean up entities
            for entity_type in entities:
                entities[entity_type] = list(set([
                    ent for ent in entities[entity_type] 
                    if ent and len(ent) > 1 and not ent.startswith("[")
                ]))
            
            return entities
            
        except Exception as e:
            self.logger.error(f"Error in NER extraction: {e}")
            return {}
    
    def preprocess_with_spacy(self, text: str) -> Dict[str, Any]:
        """Preprocess text using spaCy."""
        if not self.nlp:
            return {}
            
        try:
            doc = self.nlp(text)
            
            return {
                "persons": [ent.text for ent in doc.ents if ent.label_ == "PERSON"],
                "numbers": [int(token.text) for token in doc if token.like_num and token.text.isdigit()],
                "dates": [ent.text for ent in doc.ents if ent.label_ == "DATE"],
                "locations": [ent.text for ent in doc.ents if ent.label_ in ["GPE", "LOC"]],
                "organizations": [ent.text for ent in doc.ents if ent.label_ == "ORG"]
            }
        except Exception as e:
            self.logger.error(f"Error in spaCy preprocessing: {e}")
            return {}
    
    def process_user_input(self, user_input: str) -> Tuple[bool, str]:
        """Process user input and extract relevant information."""
        try:
            current_step = self.get_current_step()
            step_name = current_step.get("key", "")
            
            # Extract information based on current step
            if step_name == "username":
                username = self.extractors.extract_username(user_input)
                if username:
                    st.session_state.chatbot_data["username"] = username
                    st.session_state.chatbot_step += 1
                    return True, f"Nice to meet you, {username}!"
                else:
                    return False, "I didn't catch your name. Could you please tell me your name?"
                    
            elif step_name == "numberOfRecords":
                num_records = self.extractors.extract_number_of_records(user_input)
                if num_records:
                    st.session_state.chatbot_data["numberOfRecords"] = num_records
                    st.session_state.chatbot_step += 1
                    return True, f"Great! I'll generate {num_records} records for you."
                else:
                    return False, "Please specify a valid number of records (e.g., 1000, 5000)."
                    
            elif step_name == "state_percentages":
                state_data = self.extractors.extract_state_percentages(user_input)
                if state_data:
                    st.session_state.chatbot_data["state_percentages"] = state_data
                    st.session_state.chatbot_step += 1
                    return True, f"Got it! State distribution: {', '.join([f'{k}: {v}%' for k, v in state_data.items()])}"
                else:
                    return False, "Please specify states with percentages (e.g., 'California 60%, Texas 40%')."
                    
            elif step_name == "gender_percentages":
                gender_data = self.extractors.extract_gender_percentages(user_input)
                if any(word in user_input.lower() for word in ["skip", "default", "no"]):
                    st.session_state.chatbot_step += 1
                    return True, "Using default gender distribution (50% Male, 50% Female)."
                elif gender_data:
                    st.session_state.chatbot_data["gender_percentages"] = gender_data
                    st.session_state.chatbot_step += 1
                    return True, f"Gender distribution set: {', '.join([f'{k}: {v}%' for k, v in gender_data.items()])}"
                else:
                    return False, "Please specify gender percentages (e.g., 'Male 60%, Female 40%') or say 'skip' for default."
                    
            elif step_name == "enrollmentCode":
                enrollment_data = self.extractors.extract_enrollment_data(user_input)
                if enrollment_data:
                    st.session_state.chatbot_data["enrollmentCode"] = enrollment_data
                    st.session_state.chatbot_step += 1
                    return True, f"Enrollment types set: {', '.join([f'{k}: {v}%' for k, v in enrollment_data.items()])}"
                else:
                    return False, "Please specify enrollment types with percentages (e.g., 'FEPOC Standard Family 70%')."
                    
            elif step_name == "effectiveDate":
                date = self.extractors.extract_effective_date(user_input)
                if date:
                    st.session_state.chatbot_data["effectiveDate"] = date
                    st.session_state.chatbot_step += 1
                    return True, f"Effective date set to: {date}"
                else:
                    return False, "Please provide a valid date (e.g., '2024-01-01' or 'January 1, 2024')."
                    
            elif step_name == "memberAge":
                age_data = self.extractors.extract_member_age_data(user_input)
                if any(word in user_input.lower() for word in ["skip", "no", "none"]):
                    st.session_state.chatbot_step += 1
                    return True, "Skipping member age distributions."
                elif age_data:
                    st.session_state.chatbot_data["memberAge"] = age_data
                    st.session_state.chatbot_step += 1
                    return True, f"Member age distributions set."
                else:
                    return False, "Please specify age distributions (e.g., 'over 65: 30%') or say 'skip'."
                    
            elif step_name == "childType":
                child_data = self.extractors.extract_child_type_data(user_input)
                if any(word in user_input.lower() for word in ["skip", "no", "none"]):
                    st.session_state.chatbot_step += 1
                    return True, "Skipping child type data."
                elif child_data:
                    st.session_state.chatbot_data["childType"] = child_data
                    st.session_state.chatbot_step += 1
                    return True, f"Child type distributions set."
                else:
                    return False, "Please specify child types (e.g., 'newborn 20%, minor 30%') or say 'skip'."
                    
            elif step_name == "spouseAge":
                spouse_data = self.extractors.extract_spouse_age_data(user_input)
                if any(word in user_input.lower() for word in ["skip", "no", "none"]):
                    st.session_state.chatbot_step += 1
                    return True, "Skipping spouse age data."
                elif spouse_data:
                    st.session_state.chatbot_data["spouseAge"] = spouse_data
                    st.session_state.chatbot_step += 1
                    return True, f"Spouse age distributions set."
                else:
                    return False, "Please specify spouse age (e.g., 'spouse under 65: 60%') or say 'skip'."
                    
            elif step_name == "optionalEntries":
                optional_data = self.extractors.extract_optional_entries(user_input)
                if any(word in user_input.lower() for word in ["skip", "no", "none"]):
                    st.session_state.chatbot_step += 1
                    return True, "Skipping optional entries."
                elif optional_data:
                    st.session_state.chatbot_data["optionalEntries"] = optional_data
                    st.session_state.chatbot_step += 1
                    return True, f"Optional entries set."
                else:
                    return False, "Please specify optional entries (e.g., 'email yes, phone no') or say 'skip'."
                    
            elif step_name == "countryList":
                country_data = self.extractors.extract_country_data(user_input)
                if any(word in user_input.lower() for word in ["skip", "no", "none"]):
                    st.session_state.chatbot_step += 1
                    return True, "Skipping country data."
                elif country_data:
                    st.session_state.chatbot_data["countryList"] = country_data
                    st.session_state.chatbot_step += 1
                    return True, f"Country preferences set."
                else:
                    return False, "Please specify countries (e.g., 'US yes, GB yes') or say 'skip'."
                    
            elif step_name == "cityZip":
                city_zip_data = self.extractors.extract_city_zip_data(user_input)
                if any(word in user_input.lower() for word in ["skip", "no", "none"]):
                    st.session_state.chatbot_step += 1
                    return True, "Skipping city/zip data."
                elif city_zip_data:
                    st.session_state.chatbot_data["cityZip"] = city_zip_data
                    st.session_state.chatbot_step += 1
                    return True, f"City/zip information set."
                else:
                    return False, "Please specify city/zip (e.g., 'New York 10001') or say 'skip'."
                    
            elif step_name == "confirmation":
                if any(word in user_input.lower() for word in ["yes", "confirm", "proceed", "generate", "ok"]):
                    # Save data to JSON file
                    success = save_form_data_to_json(st.session_state.chatbot_data)
                    if success:
                        st.session_state.chatbot_step += 1
                        return True, "Fantastic! Your synthetic data has been generated successfully. Check the generated_files directory for your data files."
                    else:
                        return False, "There was an error generating your data. Please try again."
                else:
                    return False, "Please confirm if you'd like to proceed with data generation (say 'yes' or 'confirm')."
                    
            return False, "I didn't understand your input. Please try again."
            
        except Exception as e:
            self.logger.error(f"Error processing user input: {e}")
            return False, "Sorry, I encountered an error. Please try again."
    
    def get_next_question(self) -> str:
        """Get the next question in the conversation flow."""
        current_step = self.get_current_step()
        return current_step["question"]
        
    def reset_conversation(self):
        """Reset the conversation to the beginning."""
        st.session_state.chatbot_step = 0
        st.session_state.chatbot_data = self.form_data.copy()
        st.session_state.conversation_history = []
