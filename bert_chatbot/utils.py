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


def save_form_data_to_json(data: Dict[str, Any]) -> bool:
    """Save form data to JSON file in generated_files directory."""
    try:
        # Create generated_files directory if it doesn't exist
        output_dir = os.path.join(os.path.dirname(__file__), "generated_files")
        os.makedirs(output_dir, exist_ok=True)
        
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
    """Clean and validate username."""
    if not username:
        return ""
    # Remove special characters and make lowercase
    clean_name = re.sub(r'[^a-zA-Z0-9]', '', username.lower())
    return clean_name if len(clean_name) >= 2 else ""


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
    """Extract all numbers from text."""
    pattern = r'\d+'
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


def merge_dicts(*dicts: Dict) -> Dict:
    """Merge multiple dictionaries, with later dicts taking precedence."""
    result = {}
    for d in dicts:
        if d:
            result.update(d)
    return result


def extract_key_value_pairs(text: str, separators: List[str] = [':']) -> Dict[str, str]:
    """Extract key-value pairs from text using various separators."""
    pairs = {}
    
    for separator in separators:
        # Pattern to match "key separator value"
        pattern = f'([^{separator}]+?){separator}([^,;\\n]+)'
        matches = re.findall(pattern, text)
        
        for key, value in matches:
            key = key.strip().lower()
            value = value.strip()
            if key and value:
                pairs[key] = value
    
    return pairs
