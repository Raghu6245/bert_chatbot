"""
Utility Functions for BERT Chatbot
=================================

Common utility functions used across the chatbot application.
"""

import json
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Any
import logging


def save_form_data_to_json(data: Dict[str, Any], filename: str = None) -> bool:
    """Save form data to JSON file in generated_files directory."""
    try:
        # Create generated_files directory if it doesn't exist
        output_dir = os.path.join(os.path.dirname(__file__), "generated_files")
        os.makedirs(output_dir, exist_ok=True)
        
        # Use provided filename or generate one
        if filename:
            # Remove 'generated_files/' prefix if present
            if filename.startswith("generated_files/"):
                filename = filename.replace("generated_files/", "")
            filepath = os.path.join(output_dir, filename)
        else:
            username = data.get("username", "user")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{username}_data_{timestamp}.json"
            filepath = os.path.join(output_dir, filename)
        
        # Save as JSON
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logging.info(f"Data saved to: {filepath}")
        return True
    except Exception as e:
        logging.error(f"Error saving data: {e}")
        return False


def clean_username(username: str) -> str:
    """Clean and validate username - alphanumeric only, no spaces."""
    if not username:
        return ""
    # Remove special characters and spaces, make lowercase
    clean_name = re.sub(r'[^a-zA-Z0-9]', '', username.lower())
    return clean_name if len(clean_name) >= 2 else ""


def validate_username_format(username: str) -> Dict[str, Any]:
    """
    Validate username format and provide helpful feedback.
    Only alphanumeric characters allowed, no spaces or special characters.
    
    Returns: {
        "valid": bool,
        "cleaned": str,
        "needs_correction": bool,
        "feedback_message": str
    }
    """
    if not username:
        return {
            "valid": False,
            "cleaned": "",
            "needs_correction": True,
            "feedback_message": "Username cannot be empty. Please provide your name using only letters and numbers."
        }
    
    original = username.strip()
    has_spaces = ' ' in original
    has_special_chars = bool(re.search(r'[^a-zA-Z0-9\s]', original))
    clean_version = re.sub(r'[^a-zA-Z0-9]', '', original.lower())
    
    # Check minimum length after cleaning
    if len(clean_version) < 2:
        return {
            "valid": False,
            "cleaned": clean_version,
            "needs_correction": True,
            "feedback_message": "Username must be at least 2 characters long using only letters and numbers. Please try again."
        }
    
    # Check if cleaning was needed
    if has_spaces or has_special_chars:
        issues = []
        if has_spaces:
            issues.append("spaces")
        if has_special_chars:
            issues.append("special characters")
        
        return {
            "valid": False,
            "cleaned": clean_version,
            "needs_correction": True,
            "feedback_message": f"Username cannot contain {' and '.join(issues)}. Only letters and numbers are allowed. Please enter your name again (e.g., '{clean_version}' would work)."
        }
    
    # Username is already valid
    return {
        "valid": True,
        "cleaned": clean_version,
        "needs_correction": False,
        "feedback_message": f"Perfect! Username '{clean_version}' is valid."
    }


def extract_percentages(text: str) -> Dict[str, int]:
    """Extract percentage values from text."""
    percentages = {}
    
    # Pattern to match "word(s) percentage%"
    pattern = r'([a-zA-Z\s]+?)\s*(\d+)%'
    matches = re.findall(pattern, text.lower())
    
    for category, percentage in matches:
        category = category.strip()
        try:
            percentages[category] = int(percentage)
        except ValueError:
            continue
    
    return percentages


def extract_numbers(text: str) -> List[int]:
    """Extract all positive numbers from text, reject negative numbers."""
    # First check for negative numbers - if found, return empty list
    negative_pattern = r'-\s*\d+'
    if re.search(negative_pattern, text):
        return []  # Reject negative numbers
    
    # Only extract positive numbers
    pattern = r'\b\d+\b'
    numbers = re.findall(pattern, text)
    return [int(num) for num in numbers]


def extract_dates(text: str) -> List[str]:
    """Extract date patterns from text."""
    date_patterns = [
        r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
        r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
        r'\d{2}-\d{2}-\d{4}',  # MM-DD-YYYY
        r'\b\d{1,2}/\d{1,2}/\d{4}\b',  # M/D/YYYY
    ]
    
    dates = []
    for pattern in date_patterns:
        matches = re.findall(pattern, text)
        dates.extend(matches)
    
    return dates


def normalize_text(text: str) -> str:
    """Normalize text for better matching."""
    if not text:
        return ""
    
    # Convert to lowercase and remove extra whitespace
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    
    return text


def validate_percentage_dict(percentages: Dict[str, int]) -> Dict[str, int]:
    """Validate and normalize percentage dictionary."""
    validated = {}
    total = 0
    
    for key, value in percentages.items():
        if isinstance(value, (int, float)) and 0 <= value <= 100:
            validated[key] = int(value)
            total += int(value)
    
    # If total exceeds 100, normalize proportionally
    if total > 100:
        factor = 100 / total
        for key in validated:
            validated[key] = int(validated[key] * factor)
    
    return validated


def get_state_abbreviation(state_name: str, state_mappings: Dict[str, str]) -> Optional[str]:
    """Get state abbreviation from state name or abbreviation."""
    if not state_name:
        return None
    
    state_lower = state_name.lower().strip()
    
    # Check if it's already an abbreviation
    if len(state_lower) == 2 and state_lower.upper() in state_mappings.values():
        return state_lower.upper()
    
    # Look up in mappings
    return state_mappings.get(state_lower)


def setup_logging(log_level: str = "INFO") -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('app.log'),
            logging.StreamHandler()
        ]
    )








