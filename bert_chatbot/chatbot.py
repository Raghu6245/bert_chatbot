"""
Advanced Conversational BERT Chatbot for Synthetic Data Generation
================================================================

Enhanced 7-step conversation flow chatbot with advanced NLP processing,
enrollment hierarchy logic, and comprehensive validation.
Follows the complete conversation flow specification.
"""

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForTokenClassification
import re
import json
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import logging

from config import *
from utils import save_form_data_to_json, setup_logging
from extractors import EntityExtractors


class EnhancedBERTChatbot:
    """
    Enhanced BERT-based chatbot implementing the 7-step conversation flow
    for synthetic data generation with advanced NLP and validation.
    """
    
    def __init__(self):
        self.setup_logging()
        self.initialize_models()
        self.initialize_data_structure()
        self.initialize_conversation_flow()
        self.extractors = EntityExtractors(self)
        
        # Feature flags for advanced functionality
        self.use_username_validation = True  # Phase 4: Smart validation is now DEFAULT
        self.validation_mode = "conservative"  # "conservative" or "aggressive"
        # Note: Validation can be disabled by setting use_username_validation = False if needed
        
        self.load_workspace_data()
        
    def setup_logging(self):
        """Setup logging configuration."""
        setup_logging()
        self.logger = logging.getLogger(__name__)
        
    def load_workspace_data(self):
        """Load validation data from workspace files."""
        try:
            # Load json_template.json for validation
            with open("../json_template.json", "r") as f:
                self.json_template = json.load(f)
            
            # Extract valid options from config
            self.valid_states = list(STATE_MAPPINGS.keys())
            self.valid_enrollments = list(ENROLLMENT_MAP.keys())
            self.valid_genders = ["Male", "Female", "M", "F"]
            self.valid_environments = ["V2", "F2", "G2"]
            self.valid_usertypes = ["Fepoc", "Non-Fepoc"]
            
            self.logger.info("Workspace data loaded successfully")
        except Exception as e:
            self.logger.error(f"Error loading workspace data: {e}")
            self.json_template = {}
            self.valid_states = []
            self.valid_enrollments = []
    
    def initialize_conversation_flow(self):
        """Initialize enhanced conversation flow with session state."""
        self.conversation_steps = CONVERSATION_STEPS
        
        # Initialize session state
        if 'conversation_step' not in st.session_state:
            st.session_state.conversation_step = 0
        if 'collected_data' not in st.session_state:
            st.session_state.collected_data = {}
        if 'conversation_history' not in st.session_state:
            st.session_state.conversation_history = []
        if 'missing_fields' not in st.session_state:
            st.session_state.missing_fields = []
        if 'validation_errors' not in st.session_state:
            st.session_state.validation_errors = []
        if 'last_interaction_success' not in st.session_state:
            st.session_state.last_interaction_success = None
    
    def get_current_step(self) -> Dict:
        """Get current conversation step with dynamic content."""
        step_index = st.session_state.conversation_step
        
        # Debug: Log current step
        self.logger.info(f"get_current_step: step_index = {step_index}")
        
        # Handle completion state
        if step_index >= len(self.conversation_steps):
            return {
                "key": "completed",
                "question": "🎉 Conversation completed! Thank you for using the chatbot.",
                "required": False,
                "step": step_index,
                "extracts": []
            }
        
        step = self.conversation_steps[step_index].copy()
        
        # Debug: Log step details
        self.logger.info(f"get_current_step: step_key = {step.get('key', 'unknown')}")
        
        # Format question with collected data safely
        question = step["question"]
        data = st.session_state.collected_data
        
        # Prepare all format variables
        format_vars = {}
        if "{username}" in question:
            format_vars["username"] = data.get("username", "")
        if "{numberOfRecords}" in question:
            format_vars["numberOfRecords"] = data.get("numberOfRecords", "")
        if "{missing_fields}" in question:
            # Always provide missing_fields, even if empty
            missing_list = st.session_state.get('missing_fields', [])
            format_vars["missing_fields"] = ", ".join(missing_list) if missing_list else "none"
        if "{summary}" in question:
            format_vars["summary"] = self.generate_summary()
        
        # Apply all formatting at once
        if format_vars:
            try:
                question = question.format(**format_vars)
            except KeyError as e:
                # If formatting fails, use original question
                self.logger.warning(f"Could not format question due to missing key: {e}")
                pass
        
        step["question"] = question
        return step
    
    def generate_summary(self) -> str:
        """Generate a user-friendly summary of collected data for confirmation."""
        data = st.session_state.collected_data
        
        if not data:
            return "No data collected yet."
        
        # Create a nice formatted summary
        summary = "📋 **Data Summary**\n\n"
        
        # Basic info
        summary += "**📌 Basic Information:**\n"
        if "username" in data:
            summary += f"• **Name:** {data['username']}\n"
        if "numberOfRecords" in data:
            summary += f"• **Total Records:** {data['numberOfRecords']}\n"
        if "environment" in data:
            summary += f"• **Environment:** {data['environment']}\n"
        if "usertype" in data:
            summary += f"• **User Type:** {data['usertype']}\n"
        
        summary += "\n**🌍 Geographic Distribution:**\n"
        if "states" in data and data["states"]:
            for state, count in data["states"].items():
                summary += f"• **{state}:** {count} records\n"
        
        summary += "\n**👥 Demographics:**\n"
        if "gender" in data and data["gender"]:
            for gender, count in data["gender"].items():
                summary += f"• **{gender}:** {count} records\n"
        
        summary += "\n**🏥 Enrollment Details:**\n"
        if "enrollment" in data and data["enrollment"]:
            for enrollment, count in data["enrollment"].items():
                summary += f"• **{enrollment}:** {count} records\n"
        
        summary += "\n**👤 Member Age Distribution:**\n"
        if "member_age" in data and data["member_age"]:
            for age_cat, count in data["member_age"].items():
                age_display = age_cat.replace('over', 'Over ').replace('under', 'Under ')
                summary += f"• **{age_display}:** {count} records\n"
        
        summary += "\n**👶 Dependents:**\n"
        if "dependents" in data and data["dependents"]:
            for dep_type, count in data["dependents"].items():
                dep_display = dep_type.replace('CHILD_', '').replace('_', ' ').title()
                summary += f"• **{dep_display}:** {count} records\n"
        
        summary += "\n**💑 Spouse Information:**\n"
        if "spouse" in data and data["spouse"]:
            for spouse_type, count in data["spouse"].items():
                spouse_display = spouse_type.replace('SPOUSE_', 'Spouse ').replace('UNDER65', 'Under 65').replace('OVER65', 'Over 65')
                summary += f"• **{spouse_display}:** {count} records\n"
        
        return summary
        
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
        """Initialize the enhanced data structure."""
        self.form_data = {
            "userId": "",
            "env": "", 
            "numberOfRecords": "",
            "statePercentage": [],
            "subscriberGender": [],
            "enrollmentCode": [],
            "memberAge": [],
            "dependentAge": [],
            "spouseAge": [],
            "optionalEntries": []
        }
    
    def process_user_input(self, user_input: str) -> Tuple[bool, str]:
        """Enhanced user input processing for 7-step conversation flow."""
        try:
            current_step = self.get_current_step()
            step_key = current_step.get("key", "")
            step_number = current_step.get("step", 0)
            
            self.logger.info(f"Processing step {step_number}: {step_key}")
            
            # Step 1: Username and Number of Records  
            if step_key == "username_and_records":
                # Check if we're in confirmation mode
                if "pending_confirmation" in st.session_state:
                    return self.handle_confirmation_response(user_input)
                
                # Always use smart validation (Phase 4: Default behavior)
                return self._process_step1_username_records_with_validation(user_input)
            
            # Step 2: Environment and User Type
            elif step_key == "environment_usertype":
                return self._process_step2_environment_usertype(user_input)
            
            # Step 3: Detailed Record Specifications
            elif step_key == "detailed_specifications":
                return self._process_step3_detailed_specifications(user_input)
            
            # Step 4: Family Details (Conditional)
            elif step_key == "family_details":
                return self._process_step4_family_details(user_input)
            
            # Step 5: Missing Information Handling
            elif step_key == "missing_information":
                return self._process_step5_missing_information(user_input)
            
            # Step 6: Confirmation
            elif step_key == "confirmation":
                return self._process_step6_confirmation(user_input)
            
            # Step 7: Edit and Update
            elif step_key == "edit_and_update":
                return self._process_step7_edit_update(user_input)
            
            # Step 8: Final Submission
            elif step_key == "final_submission":
                return self._process_step8_final_submission(user_input)
            
            return False, "I didn't understand your input. Please try again."
            
        except Exception as e:
            self.logger.error(f"Error processing user input: {e}")
            return False, "Sorry, I encountered an error. Please try again."
    
    def _process_step1_username_records_with_validation(self, user_input: str) -> Tuple[bool, str]:
        """
        Alternative step 1 processing with username validation enabled.
        This method is only called when self.use_username_validation = True
        """
        try:
            self.logger.info("Processing step 1 with validation: username_and_records")
            
            # Get existing data
            existing_username = st.session_state.collected_data.get("username")
            existing_records = st.session_state.collected_data.get("numberOfRecords")
            
            # Check for negative numbers or zero first
            import re
            negative_pattern = r'-\s*\d+'
            zero_pattern = r'\b0\b'
            has_negative_number = re.search(negative_pattern, user_input)
            has_zero = re.search(zero_pattern, user_input)
            
            # Handle username with validation
            if not existing_username:
                # Check if this looks like a direct username input (short input, no numbers, no "record" keywords)
                is_likely_username_only = (
                    len(user_input.split()) <= 3 and 
                    not re.search(r'\d', user_input) and
                    'record' not in user_input.lower()
                )
                
                if is_likely_username_only:
                    # Validate username format directly
                    format_validation = self.extractors.validate_username_input(user_input.strip())
                    
                    if format_validation["needs_correction"]:
                        return False, format_validation["feedback_message"]
                    else:
                        # Valid username format
                        username = format_validation["username"]
                        st.session_state.collected_data["username"] = username
                        self.logger.info(f"✅ Stored validated username: {username}")
                        return False, f"Perfect! Hi {username}! How many records do you want to generate?"
                else:
                    # Extract from full sentence
                    username_result = self.extractors.extract_username_with_validation(user_input)
                    
                    if username_result["needs_input"]:
                        return False, username_result["suggested_response"]
                    elif username_result["needs_confirmation"]:
                        # Store the confirmation state
                        st.session_state.pending_confirmation = {
                            "type": "username",
                            "suggested_name": username_result.get("suggested_name"),
                            "extracted_name": username_result.get("extracted_name"),
                            "original_input": user_input
                        }
                        return False, username_result["suggested_response"]
                    else:
                        # Valid username extracted
                        username = username_result["username"]
                        st.session_state.collected_data["username"] = username
                        self.logger.info(f"✅ Stored validated username: {username}")
            else:
                username = existing_username
            
            # Handle number of records (existing logic)
            if not existing_records:
                # Check for problematic numbers first
                if has_negative_number:
                    return False, "I can only generate a positive number of records. How many records would you like?"
                if has_zero:
                    return False, "I need to generate at least 1 record. How many records would you like?"
                
                num_records = self.extractors.extract_number_of_records(user_input)
                if num_records:
                    st.session_state.collected_data["numberOfRecords"] = num_records
                    self.logger.info(f"✅ Stored number of records: {num_records}")
                else:
                    return False, f"Hi {username}! How many records do you want to generate?"
            else:
                num_records = existing_records
            
            # If we have both username and records, proceed
            if username and num_records:
                # Initialize session state for next step  
                if "conversation_step" not in st.session_state:
                    st.session_state.conversation_step = 0
                
                st.session_state.conversation_step = 1  # Move to step 2
                return True, f"Nice to meet you, {username}! I'll generate {num_records} records for you."
            
            # Still missing something
            missing = []
            if not username:
                missing.append("your name")
            if not num_records:
                missing.append("number of records")
            
            return False, f"I still need {' and '.join(missing)}. Could you provide that information?"
            
        except Exception as e:
            self.logger.error(f"Error in step 1 with validation: {e}")
            return False, "I encountered an error. Could you please tell me your name and how many records you need?"
    
    def handle_confirmation_response(self, user_input: str) -> Tuple[bool, str]:
        """Handle user response to confirmation questions"""
        try:
            if "pending_confirmation" not in st.session_state:
                return False, "I'm not sure what you're confirming. Could you please repeat your request?"
            
            confirmation = st.session_state.pending_confirmation
            user_response = user_input.lower().strip()
            
            # Check for positive responses
            positive_responses = ["yes", "y", "yeah", "yep", "correct", "right", "true", "that's right"]
            negative_responses = ["no", "n", "nope", "wrong", "incorrect", "false", "that's wrong"]
            
            if any(pos in user_response for pos in positive_responses):
                # User confirmed the suggested name
                if confirmation["type"] == "username":
                    suggested_name = confirmation["suggested_name"]
                    st.session_state.collected_data["username"] = suggested_name
                    self.logger.info(f"✅ Confirmed username: {suggested_name}")
                    
                    # Clear pending confirmation
                    del st.session_state.pending_confirmation
                    
                    # Continue with the original input to extract number of records
                    original_input = confirmation["original_input"]
                    return self._continue_after_username_confirmation(original_input, suggested_name)
                    
            elif any(neg in user_response for neg in negative_responses):
                # User rejected the suggestion
                del st.session_state.pending_confirmation
                return False, "Could you please tell me your correct name?"
            else:
                # Ambiguous response, ask for clarification
                return False, "Please answer with 'yes' or 'no' - is that your correct name?"
                
        except Exception as e:
            self.logger.error(f"Error handling confirmation: {e}")
            return False, "I encountered an error. Could you please tell me your name again?"
    
    def _continue_after_username_confirmation(self, original_input: str, username: str) -> Tuple[bool, str]:
        """Continue processing after username confirmation"""
        try:
            # Extract number of records from original input
            num_records = self.extractors.extract_number_of_records(original_input)
            
            if num_records:
                st.session_state.collected_data["numberOfRecords"] = num_records
                self.logger.info(f"✅ Stored number of records: {num_records}")
                
                # Initialize session state for next step
                if "conversation_step" not in st.session_state:
                    st.session_state.conversation_step = 0
                
                st.session_state.conversation_step = 1  # Move to step 2
                return True, f"Perfect! Nice to meet you, {username}! I'll generate {num_records} records for you."
            else:
                return False, f"Great! Hi {username}! How many records do you want to generate?"
                
        except Exception as e:
            self.logger.error(f"Error continuing after confirmation: {e}")
            return False, f"Hi {username}! How many records do you want to generate?"

    def _process_step1_username_records(self, user_input: str) -> Tuple[bool, str]:
        """Process Step 1: Extract username and numberOfRecords with smart partial handling."""
        # Check if we already have some data stored
        existing_username = st.session_state.collected_data.get("username")
        existing_records = st.session_state.collected_data.get("numberOfRecords")
        
        # Check for negative numbers or zero in input first (before extraction)
        import re
        negative_pattern = r'-\s*\d+'
        zero_pattern = r'\b0\b'
        has_negative_number = re.search(negative_pattern, user_input)
        has_zero = re.search(zero_pattern, user_input)
        
        # Extract from current input
        username = self.extractors.extract_username(user_input) if not existing_username else existing_username
        num_records = self.extractors.extract_number_of_records(user_input) if not existing_records else existing_records
        
        # Store any newly found data immediately
        if username and not existing_username:
            st.session_state.collected_data["username"] = username
            self.logger.info(f"✅ Stored username: {username}")
        
        if num_records and not existing_records:
            st.session_state.collected_data["numberOfRecords"] = num_records
            self.logger.info(f"✅ Stored number of records: {num_records}")
        
        # Check what's still missing
        missing = []
        if not username:
            missing.append("name")
        if not num_records:
            missing.append("number of records")
        
        if missing:
            if len(missing) == 2:
                # Check if negative number or zero was provided
                if has_negative_number or has_zero:
                    return False, "I need a positive number of records and your name. Please provide both (e.g., 'My name is John and I need 1000 records')"
                return False, "I didn't catch your name and the number of records. Could you please provide both? (e.g., 'My name is John and I need 1000 records')"
            elif "name" in missing:
                # We have records but need name
                return False, f"Great! I have {num_records} records noted. What's your name?"
            else:
                # We have name but need records - check if negative number or zero was attempted
                if has_negative_number:
                    return False, f"Hi {username}! I can only generate a positive number of records. How many would you like? (e.g., 100, 500, 1000)"
                elif has_zero:
                    return False, f"Hi {username}! I need a positive number of records (greater than 0). How many would you like? (e.g., 100, 500, 1000)"
                return False, f"Hi {username}! How many records do you want to generate?"
        
        # Validation for number of records
        if not isinstance(num_records, int) or num_records <= 0:
            # Clear invalid number and ask again
            if "numberOfRecords" in st.session_state.collected_data:
                del st.session_state.collected_data["numberOfRecords"]
            
            # Provide specific message based on the issue
            if isinstance(num_records, int) and num_records <= 0:
                if num_records == 0:
                    return False, f"Hi {username}! I need a positive number of records (greater than 0). How many would you like to generate?"
                else:
                    return False, f"Hi {username}! I can only generate a positive number of records. Please provide a number greater than 0."
            else:
                return False, f"Hi {username}! Please provide a valid positive number of records (e.g., 100, 500, 1000)."
        
        # Both pieces are valid - advance to next step
        st.session_state.conversation_step += 1
        return True, f"Nice to meet you, {username}! I'll generate {num_records} records for you."
    
    def _process_step2_environment_usertype(self, user_input: str) -> Tuple[bool, str]:
        """Process Step 2: Extract environment and usertype with smart validation."""
        try:
            # Check what we already have
            current_env = st.session_state.collected_data.get("environment")
            current_usertype = st.session_state.collected_data.get("usertype")
            
            # If we have both, move to next step
            if current_env and current_usertype:
                st.session_state.conversation_step += 1
                return True, f"Perfect! Environment: {current_env}, User Type: {current_usertype}"
            
            # Extract from current input
            env_result = self.extractors.extract_environment_with_validation(user_input)
            usertype_result = self.extractors.extract_usertype_with_validation(user_input)
            
            # Determine what was provided in this input
            provided_env = env_result.get("environment") if not env_result.get("needs_input") and not env_result.get("needs_confirmation") else None
            provided_usertype = usertype_result.get("usertype") if not usertype_result.get("needs_input") and not usertype_result.get("needs_confirmation") else None
            
            # Store any new valid information
            if provided_env:
                st.session_state.collected_data["environment"] = provided_env
                current_env = provided_env
                
            if provided_usertype:
                st.session_state.collected_data["usertype"] = provided_usertype
                current_usertype = provided_usertype
            
            # Check if we now have both
            if current_env and current_usertype:
                st.session_state.conversation_step += 1
                return True, f"Perfect! Environment: {current_env}, User Type: {current_usertype}"
            
            # Ask for what's still missing
            if not current_env and not current_usertype:
                # Neither provided yet
                return False, "I need both the environment and user type. Please specify both (e.g., 'V2 environment and Fepoc user type'). Available environments: V2, F2, G2. Available user types: Fepoc, Non-Fepoc."
            elif not current_env:
                # Have usertype, need environment
                return False, f"Great! I got the user type ({current_usertype}). Now I need the environment. Which environment would you like: V2, F2, or G2?"
            else:
                # Have environment, need usertype  
                return False, f"Great! I got the environment ({current_env}). Now I need the user type. Which user type are you: Fepoc or Non-Fepoc?"
            
        except Exception as e:
            self.logger.error(f"Error in _process_step2_environment_usertype: {e}")
            return False, "I need the environment and user type. Available environments: V2, F2, G2. Available user types: Fepoc, Non-Fepoc."
    
    def _process_step3_detailed_specifications(self, user_input: str) -> Tuple[bool, str]:
        """Process Step 3: Parse and validate demographic specifications with incremental collection (like Step 2)."""
        try:
            # Step 3 fields to collect
            required_fields = ["states", "gender", "enrollment", "member_age"]
            total_records = st.session_state.collected_data["numberOfRecords"]
            
            # 1. Check existing data (like Step 2)
            current_states = st.session_state.collected_data.get("states")
            current_gender = st.session_state.collected_data.get("gender")
            current_enrollment = st.session_state.collected_data.get("enrollment")
            current_member_age = st.session_state.collected_data.get("member_age")
            
            # 2. If all complete, advance (like Step 2)
            if current_states and current_gender and current_enrollment and current_member_age:
                st.session_state.conversation_step += 1
                return True, "Perfect! I have all demographic information. Moving to family details based on your enrollment types."
            
            # 3. Extract each field with model-based validation (like Step 2)
            states_result = self.extractors.extract_states_with_validation(user_input, total_records)
            gender_result = self.extractors.extract_gender_with_validation(user_input, total_records)
            enrollment_result = self.extractors.extract_enrollment_with_validation(user_input, total_records)
            member_age_result = self.extractors.extract_member_age_with_validation(user_input, total_records)
            
            # 4. Store any valid data immediately (like Step 2)
            newly_stored = []
            
            # Store states if valid
            if states_result.get("states") and not states_result.get("needs_input") and not current_states:
                st.session_state.collected_data["states"] = states_result["states"]
                current_states = states_result["states"]
                newly_stored.append("states")
                self.logger.info(f"✅ Stored states: {states_result['states']}")
                
            # Store gender if valid
            if gender_result.get("gender") and not gender_result.get("needs_input") and not current_gender:
                st.session_state.collected_data["gender"] = gender_result["gender"]
                current_gender = gender_result["gender"]
                newly_stored.append("gender")
                self.logger.info(f"✅ Stored gender: {gender_result['gender']}")
                
            # Store enrollment if valid
            if enrollment_result.get("enrollment") and not enrollment_result.get("needs_input") and not current_enrollment:
                st.session_state.collected_data["enrollment"] = enrollment_result["enrollment"]
                current_enrollment = enrollment_result["enrollment"]
                newly_stored.append("enrollment")
                self.logger.info(f"✅ Stored enrollment: {enrollment_result['enrollment']}")
                
            # Store member_age if valid
            if member_age_result.get("member_age") and not member_age_result.get("needs_input") and not current_member_age:
                st.session_state.collected_data["member_age"] = member_age_result["member_age"]
                current_member_age = member_age_result["member_age"]
                newly_stored.append("member_age")
                self.logger.info(f"✅ Stored member_age: {member_age_result['member_age']}")
            
            # 5. Check if we now have everything (like Step 2)
            still_missing = []
            if not current_states:
                still_missing.append("states")
            if not current_gender:
                still_missing.append("gender")
            if not current_enrollment:
                still_missing.append("enrollment")
            if not current_member_age:
                still_missing.append("member_age")
            
            # 6. Smart messaging (like Step 2)
            if not still_missing:
                # All complete now
                st.session_state.conversation_step += 1
                return True, "Excellent! I have all demographic information. Moving to family details based on your enrollment types."
            else:
                # Build smart message like Step 2
                if newly_stored:
                    message = f"Great! I got {', '.join(newly_stored)}. "
                else:
                    message = ""
                
                message += f"I still need: {', '.join(still_missing)}. "
                message += f"Please provide distributions that add up to {total_records}."
                
                return False, message
                
        except Exception as e:
            self.logger.error(f"Error in Step 3 processing: {e}")
            return False, f"Sorry, I had trouble processing your input. I need distributions for states, gender, enrollment, and member age that add up to {total_records}."
    
    def _process_step4_family_details(self, user_input: str) -> Tuple[bool, str]:
        """Process Step 4: Handle family details based on enrollment hierarchy."""
        try:
            # Determine enrollment hierarchy level
            enrollment_data = st.session_state.collected_data.get("enrollment", {})
            if not enrollment_data:
                return False, "Error: No enrollment data found. Please go back to Step 3."
            
            hierarchy_level = self._determine_enrollment_hierarchy(enrollment_data)
            total_records = st.session_state.collected_data.get("numberOfRecords", 0)
            
            # Check if all enrollment types are "self only"
            if hierarchy_level == "self_only":
                # Auto-fill dependents and spouse with EMPTY
                st.session_state.collected_data["dependents"] = {"EMPTY": total_records}
                st.session_state.collected_data["spouse"] = {"EMPTY": total_records}
                
                # Skip to confirmation step
                st.session_state.conversation_step += 2  # Skip step 5 (missing info), go to step 6 (confirmation)
                return True, "I am skipping child/spouse details as you selected only self only enrollment types."
            
            else:
                # Extract family details from user input
                extracted_data = self.extractors.extract_complex_distributions(user_input)
                total_records = st.session_state.collected_data["numberOfRecords"]
                
                # Validate and store extracted data
                validation_result = self._validate_and_store_distributions(extracted_data, total_records)
                
                if validation_result["success"]:
                    # Check for missing family fields
                    family_fields = ["dependents", "spouse"]
                    missing = []
                    
                    # Dependents is MANDATORY for self+1 and self+family
                    if "dependents" not in st.session_state.collected_data:
                        missing.append("dependents")
                    
                    # Spouse is OPTIONAL - if missing, auto-fill with EMPTY
                    if "spouse" not in st.session_state.collected_data:
                        st.session_state.collected_data["spouse"] = {"EMPTY": total_records}
                    
                    if missing:
                        st.session_state.missing_fields = missing
                        st.session_state.conversation_step += 1  # Move to step 5 (missing information)
                        return True, f"I got some family details but I'm missing: {', '.join(missing)}. Please provide those."
                    else:
                        st.session_state.conversation_step += 2  # Skip step 5, move to step 6 (confirmation)
                        return True, "Perfect! I have all the family details I need."
                else:
                    return False, validation_result["message"]
                    
        except Exception as e:
            self.logger.error(f"Error in family details processing: {e}")
            return False, "Sorry, there was an error processing family details. Please try again."

    def _process_step5_missing_information(self, user_input: str) -> Tuple[bool, str]:
        """Process Step 4: Handle missing information."""
        missing_fields = st.session_state.missing_fields
        
        # Extract information for missing fields
        extracted_data = self.extractors.extract_complex_distributions(user_input)
        
        # Debug: Log what was extracted in step 4
        self.logger.info(f"Step 4 - Extracted data: {extracted_data}")
        
        total_records = st.session_state.collected_data["numberOfRecords"]
        
        validation_result = self._validate_and_store_distributions(extracted_data, total_records)
        
        if validation_result["success"]:
            # Apply enrollment hierarchy logic FIRST
            self._apply_enrollment_hierarchy()
            
            # Update missing fields list AFTER applying hierarchy
            still_missing = [field for field in missing_fields if field not in st.session_state.collected_data]
            
            # Debug: Log current state
            self.logger.info(f"Step 4 - Still missing after hierarchy: {still_missing}")
            self.logger.info(f"Step 4 - Current collected data: {st.session_state.collected_data}")
            
            if still_missing:
                st.session_state.missing_fields = still_missing
                return True, f"Thanks! I still need details for: {', '.join(still_missing)}."
            else:
                st.session_state.conversation_step += 1  # Move to step 6 (confirmation)
                return True, "Excellent! Now I have all the required information."
        else:
            return False, validation_result["message"]
    
    def _process_step6_confirmation(self, user_input: str) -> Tuple[bool, str]:
        """Process Step 5: Handle confirmation or edit request."""
        user_input_lower = user_input.lower().strip()
        
        if any(word in user_input_lower for word in ["yes", "correct", "proceed", "confirm", "ok", "✅"]):
            # Apply final validation and business logic
            final_validation = self._final_validation()
            if final_validation["success"]:
                # Directly proceed to final submission instead of moving to step 8
                return self._process_step8_final_submission("")
            else:
                return False, f"Validation error: {final_validation['message']}"
        
        elif any(word in user_input_lower for word in ["change", "edit", "modify", "update", "🔄"]):
            st.session_state.conversation_step += 1  # Move to step 7 (edit)
            return True, "Which field(s) would you like to modify? Please specify what you'd like to change."
        
        else:
            return False, "Please respond with 'Yes' to proceed or 'Change' to modify the data."
    
    def _process_step7_edit_update(self, user_input: str) -> Tuple[bool, str]:
        """Process Step 6: Handle field updates."""
        # Extract field updates from user input
        updates = self.extractors.extract_field_updates(user_input)
        
        if updates:
            # Apply updates to collected data
            for field, value in updates.items():
                st.session_state.collected_data[field] = value
            
            # Re-apply enrollment hierarchy if enrollment was changed
            if "enrollment" in updates:
                self._apply_enrollment_hierarchy()
            
            # Go back to confirmation step
            st.session_state.conversation_step = 5  # Back to confirmation (step 6 in 0-indexed)
            return True, f"Updated {', '.join(updates.keys())}. Let me show you the updated summary."
        else:
            return False, "I didn't understand what you'd like to change. Please specify the field and new value (e.g., 'Change states to California 50, Texas 50')"
    
    def _process_step8_final_submission(self, user_input: str) -> Tuple[bool, str]:
        """Process Step 7: Generate final JSON and complete."""
        try:
            # Generate final JSON structure
            self.logger.info("Starting final submission process...")
            final_json = self._generate_final_json()
            
            if not final_json:
                self.logger.error("Failed to generate final JSON - empty result")
                return False, "Sorry, there was an error generating your data. Please try again."
            
            # Save to file
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            username = st.session_state.collected_data.get("username", "user")
            filename = f"{username}_data_{timestamp}.json"
            
            self.logger.info(f"Attempting to save file: {filename}")
            success = save_form_data_to_json(final_json, filename)
            
            if success:
                st.session_state.conversation_step = 8  # Mark as completed (beyond defined steps)
                self.logger.info(f"File saved successfully: {filename}")
                return True, f"✅ Success! Your request has been submitted and the JSON has been created as {filename}."
            else:
                self.logger.error("save_form_data_to_json returned False")
                return False, "There was an error saving your data. Please try again."
                
        except Exception as e:
            self.logger.error(f"Error in final submission: {e}")
            import traceback
            self.logger.error(f"Full traceback: {traceback.format_exc()}")
            return False, "Sorry, there was an error generating your data. Please try again."
    
    def _validate_and_store_distributions(self, extracted_data: Dict, total_records: int) -> Dict:
        """Validate extracted distributions and store if valid with dynamic feedback."""
        try:
            errors = []
            warnings = []
            missing_fields = []
            
            # Track what user provided and what's missing
            provided_fields = []
            expected_fields = ["states", "gender", "enrollment", "member_age", "dependents", "spouse"]
            
            # Validate states
            if "states" in extracted_data:
                states = extracted_data["states"]
                provided_fields.append("states")
                state_total = sum(states.values())
                if state_total != total_records:
                    state_list = [f"{state}: {count}" for state, count in states.items()]
                    errors.append(f"State distributions ({', '.join(state_list)}) total {state_total} records, but need exactly {total_records}")
                else:
                    st.session_state.collected_data["states"] = states
                    warnings.append(f"✅ States validated: {len(states)} states with {state_total} total records")
            else:
                missing_fields.append("states")
            
            # Validate gender
            if "gender" in extracted_data:
                gender = extracted_data["gender"]
                provided_fields.append("gender")
                gender_total = sum(gender.values())
                if gender_total != total_records:
                    gender_list = [f"{g}: {count}" for g, count in gender.items()]
                    errors.append(f"Gender distributions ({', '.join(gender_list)}) total {gender_total} records, but need exactly {total_records}")
                else:
                    st.session_state.collected_data["gender"] = gender
                    warnings.append(f"✅ Gender validated: {len(gender)} categories with {gender_total} total records")
            else:
                missing_fields.append("gender")
            
            # Validate enrollment
            if "enrollment" in extracted_data:
                enrollment = extracted_data["enrollment"]
                provided_fields.append("enrollment")
                st.session_state.collected_data["enrollment"] = enrollment
                enrollment_total = sum(enrollment.values()) if isinstance(enrollment, dict) else 0
                warnings.append(f"✅ Enrollment validated: {len(enrollment)} types with {enrollment_total} total records")
            else:
                missing_fields.append("enrollment")
            
            # Store other fields with dynamic feedback
            for field in ["member_age", "dependents", "spouse"]:
                if field in extracted_data:
                    data = extracted_data[field]
                    provided_fields.append(field)
                    if data:  # Only store if data exists
                        st.session_state.collected_data[field] = data
                        # Dynamic feedback based on what was extracted
                        if isinstance(data, dict):
                            total_count = sum(data.values())
                            categories = list(data.keys())
                            if field == "member_age":
                                warnings.append(f"✅ Member age validated: {len(categories)} age groups ({', '.join(categories)}) with {total_count} records")
                            elif field == "dependents":
                                warnings.append(f"✅ Dependents validated: {len(categories)} categories ({', '.join(categories)}) with {total_count} records")
                            elif field == "spouse":
                                warnings.append(f"✅ Spouse validated: {len(categories)} categories ({', '.join(categories)}) with {total_count} records")
                        else:
                            warnings.append(f"✅ {field.replace('_', ' ').title()} data received and stored")
                else:
                    missing_fields.append(field)
            
            # Generate dynamic response based on what was provided vs missing
            if errors:
                error_message = "; ".join(errors)
                
                # Add specific guidance based on missing fields
                if missing_fields:
                    missing_guidance = self._generate_missing_field_guidance(missing_fields, total_records)
                    error_message += f". Missing: {missing_guidance}"
                
                if warnings:
                    error_message += f". Successfully processed: {'; '.join(warnings)}"
                    
                return {"success": False, "message": error_message}
            else:
                # Success with dynamic summary
                success_message = f"✅ Successfully validated {len(provided_fields)} field categories"
                
                if missing_fields:
                    missing_guidance = self._generate_missing_field_guidance(missing_fields, total_records)
                    success_message += f". Still needed: {missing_guidance}"
                
                if warnings:
                    success_message += f". Details: {'; '.join(warnings)}"
                    
                return {"success": True, "message": success_message}
                
        except Exception as e:
            self.logger.error(f"Error validating distributions: {e}")
            return {"success": False, "message": "Validation error occurred"}
    
    def _generate_missing_field_guidance(self, missing_fields: List[str], total_records: int) -> str:
        """Generate dynamic guidance for missing fields based on what's needed."""
        guidance_messages = []
        
        for field in missing_fields:
            if field == "states":
                guidance_messages.append(f"state distributions (must total {total_records} records)")
            elif field == "gender":
                guidance_messages.append(f"gender distributions (must total {total_records} records)")
            elif field == "enrollment":
                guidance_messages.append("enrollment type specifications")
            elif field == "member_age":
                guidance_messages.append("member age distributions (can be any total)")
            elif field == "dependents":
                guidance_messages.append("dependent/children specifications")
            elif field == "spouse":
                guidance_messages.append("spouse detail specifications")
        
        return ", ".join(guidance_messages)
    
    def _validate_record_counts(self, data: Dict, expected_total: int) -> bool:
        """Validate that record counts sum to expected total."""
        if not data:
            return False
        total = sum(data.values())
        return total == expected_total
    
    def _apply_enrollment_hierarchy(self):
        """Apply enrollment hierarchy logic for dependency rules."""
        try:
            enrollment_data = st.session_state.collected_data.get("enrollment", {})
            if not enrollment_data:
                return
            
            # Get total number of records for proper assignment
            total_records = st.session_state.collected_data.get("numberOfRecords", 0)
            
            # Determine highest enrollment level
            hierarchy_level = self._determine_enrollment_hierarchy(enrollment_data)
            
            # Apply dependency rules
            rules = ENROLLMENT_DEPENDENCY_RULES.get(hierarchy_level, {})
            
            # Handle dependents
            if rules.get("dependents") == "EMPTY":
                st.session_state.collected_data["dependents"] = {"EMPTY": total_records}
                self.logger.info(f"Applied hierarchy rule: dependents set to EMPTY with {total_records} records")
            
            # Handle spouse
            if rules.get("spouse") == "EMPTY":
                st.session_state.collected_data["spouse"] = {"EMPTY": total_records}
                self.logger.info(f"Applied hierarchy rule: spouse set to EMPTY with {total_records} records")
            elif rules.get("spouse") == "OPTIONAL":
                # If spouse is missing or empty, map to EMPTY with total records
                if "spouse" not in st.session_state.collected_data or not st.session_state.collected_data.get("spouse"):
                    st.session_state.collected_data["spouse"] = {"EMPTY": total_records}
                    self.logger.info(f"Applied hierarchy rule: optional spouse skipped, set to EMPTY with {total_records} records")
                    
        except Exception as e:
            self.logger.error(f"Error applying enrollment hierarchy: {e}")
    
    def _determine_enrollment_hierarchy(self, enrollment_data: Dict) -> str:
        """Determine the highest enrollment level based on hierarchy."""
        enrollment_types = list(enrollment_data.keys())
        
        # Check for self_family (highest priority)
        for enrollment in enrollment_types:
            for keyword in ENROLLMENT_HIERARCHY["self_family"]:
                if keyword.lower() in enrollment.lower():
                    return "self_family"
        
        # Check for self_plus_one
        for enrollment in enrollment_types:
            for keyword in ENROLLMENT_HIERARCHY["self_plus_one"]:
                if keyword.lower() in enrollment.lower():
                    return "self_plus_one"
        
        # Default to self_only
        return "self_only"
    
    def _final_validation(self) -> Dict:
        """Perform final validation before submission."""
        try:
            data = st.session_state.collected_data
            required_fields = ["username", "numberOfRecords", "environment", "usertype", "states", "gender", "enrollment"]
            
            missing = [field for field in required_fields if field not in data or not data[field]]
            if missing:
                return {"success": False, "message": f"Missing required fields: {', '.join(missing)}"}
            
            # Validate total record counts
            total_records = data["numberOfRecords"]
            
            if "states" in data and not self._validate_record_counts(data["states"], total_records):
                return {"success": False, "message": "State record counts don't match total records"}
            
            if "gender" in data and not self._validate_record_counts(data["gender"], total_records):
                return {"success": False, "message": "Gender record counts don't match total records"}
            
            return {"success": True, "message": "All validation passed"}
            
        except Exception as e:
            self.logger.error(f"Error in final validation: {e}")
            return {"success": False, "message": "Validation error occurred"}
    
    def _generate_final_json(self) -> Dict:
        """Generate the final JSON structure per specification."""
        try:
            data = st.session_state.collected_data
            self.logger.info(f"Generating final JSON with data: {data}")
            
            final_json = {
                "userId": data.get("usertype", ""),
                "env": data.get("environment", ""),
                "numberOfRecords": str(data.get("numberOfRecords", "")),
                "statePercentage": self._format_state_percentage(data.get("states", {})),
                "subscriberGender": self._format_subscriber_gender(data.get("gender", {})),
                "enrollmentCode": self._format_enrollment_code(data.get("enrollment", {})),
                "memberAge": self._format_member_age(data.get("member_age", {})),
                "dependentAge": self._format_dependent_age(data.get("dependents", {})),
                "spouseAge": self._format_spouse_age(data.get("spouse", {})),
                "optionalEntries": []
            }
            
            self.logger.info(f"Generated final JSON successfully: {final_json}")
            return final_json
            
        except Exception as e:
            self.logger.error(f"Error generating final JSON: {e}")
            import traceback
            self.logger.error(f"Full traceback: {traceback.format_exc()}")
            return {}
    
    def _format_state_percentage(self, states_data: Dict) -> List[Dict]:
        """Format states data for final JSON."""
        return [{"state": state, "count": str(count)} for state, count in states_data.items()]
    
    def _format_subscriber_gender(self, gender_data: Dict) -> List[Dict]:
        """Format gender data for final JSON."""
        result = []
        for gender, count in gender_data.items():
            gender_code = "M" if gender.lower() in ["male", "m"] else "F"
            result.append({"gender": gender_code, "count": str(count)})
        
        # Add EMPTY entry if needed
        if not any(g["gender"] == "EMPTY" for g in result):
            result.append({"gender": "EMPTY", "count": "0"})
            
        return result
    
    def _format_enrollment_code(self, enrollment_data: Dict) -> List[Dict]:
        """Format enrollment data for final JSON."""
        result = []
        for enrollment, count in enrollment_data.items():
            # Map enrollment to code using ENROLLMENT_MAP
            enrollment_code = ENROLLMENT_MAP.get(enrollment, enrollment)
            result.append({"enrollmentCode": enrollment_code, "count": str(count)})
        return result
    
    def _format_member_age(self, age_data: Dict) -> List[Dict]:
        """Format member age data for final JSON."""
        result = []
        for age_type, count in age_data.items():
            result.append({
                "age": age_type,
                "type": "bracket", 
                "count": str(count)
            })
        return result
    
    def _format_dependent_age(self, dependent_data: Dict) -> List[Dict]:
        """Format dependent age data for final JSON."""
        result = []
        for dep_type, count in dependent_data.items():
            if dep_type == "EMPTY":
                result.append({"childType": "EMPTY", "count": str(count)})
            else:
                child_type = CHILD_TYPE_MAPPINGS.get(dep_type.lower(), dep_type)
                result.append({"childType": child_type, "count": str(count)})
        return result
    
    def _format_spouse_age(self, spouse_data: Dict) -> List[Dict]:
        """Format spouse age data for final JSON."""
        result = []
        for spouse_type, count in spouse_data.items():
            if spouse_type == "EMPTY":
                result.append({"spouseType": "EMPTY", "count": str(count)})
            else:
                spouse_age = SPOUSE_AGE_MAPPINGS.get(spouse_type.lower(), spouse_type)
                result.append({"spouseType": spouse_age, "count": str(count)})
        return result
    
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
    
    def get_next_question(self) -> str:
        """Get the next question in the conversation flow."""
        current_step = self.get_current_step()
        return current_step["question"]
        
    def reset_conversation(self):
        """Reset the conversation to the beginning."""
        st.session_state.conversation_step = 0
        st.session_state.collected_data = {}
        st.session_state.conversation_history = []
        st.session_state.missing_fields = []
        st.session_state.validation_errors = []

# Legacy class name alias for backward compatibility
BERTChatbot = EnhancedBERTChatbot
