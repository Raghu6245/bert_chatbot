"""
Configuration and Constants for BERT Chatbot
===========================================

Centralized configuration file containing all mappings, constants,
and default values used across the chatbot application.
"""

# State mappings for natural language processing
STATE_MAPPINGS = {
    # Full state names to abbreviations
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
    "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
    "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
    "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV",
    "wisconsin": "WI", "wyoming": "WY", "washington dc": "DC", "district of columbia": "DC",
    # Common abbreviations
    "ca": "CA", "ny": "NY", "tx": "TX", "fl": "FL", "va": "VA", "ga": "GA",
    "pa": "PA", "oh": "OH", "il": "IL", "mi": "MI", "nc": "NC", "nj": "NJ",
    # Overseas
    "overseas": "OS"
}

# Enrollment mappings
ENROLLMENT_MAP = {
    "FEPOC Standard-Self Only": "104",
    "FEPOC Standard-Self + Family": "105",
    "FEPOC Standard-Self + 1": "106",
    "FEPOC Basic-Self Only": "111",
    "FEPOC Basic-Self + Family": "112",
    "FEPOC Basic-Self + 1": "113",
    "FEPOC BlueFocus-Self Only": "131",
    "FEPOC BlueFocus-Self + Family": "132",
    "FEPOC BlueFocus-Self + 1": "133",
    "USPS Basic Self Only": "33A",
    "USPS Basic Self + 1": "33C",
    "USPS Basic Self + Family": "33B",
    "USPS Blue Focus Self Only": "35A",
    "USPS Blue Focus Self + 1": "35C",
    "USPS Blue Focus Self + Family": "35B",
    "USPS Standard Self Only": "33D",
    "USPS Standard Self + 1": "33F",
    "USPS Standard Self + Family": "33E",
}

ALL_ENROLLMENT_TYPES = list(ENROLLMENT_MAP.keys())

# Country mappings
COUNTRY_MAPPINGS = {
    "united states": "US",
    "usa": "US", 
    "us": "US",
    "united kingdom": "GB",
    "uk": "GB",
    "gb": "GB",
    "canada": "CA",
    "ca": "CA"
}

COUNTRY_OPTIONS = ["US", "GB", "CA"]

MEMBER_AGE_TYPES = ["MALE", "FEMALE", "EMPTY"]

# Child type constants
ALL_CHILD_TYPES = [
    "CHILD_NEW_BORN", 
    "CHILD_MINOR", 
    "CHILD_MAJOR", 
    "CHILD_UNDER_13", 
    "CHILD_OVER_13",
    "EMPTY"
]

# Spouse age options
SPOUSE_AGE_OPTIONS = ["SPOUSE_UNDER65", "SPOUSE_OVER65", "EMPTY"]


# Natural language mappings
CHILD_TYPE_MAPPINGS = {
    "newborn": "CHILD_NEW_BORN",
    "new born": "CHILD_NEW_BORN", 
    "baby": "CHILD_NEW_BORN",
    "minor": "CHILD_MINOR",
    "minor child": "CHILD_MINOR",
    "major": "CHILD_MAJOR",
    "adult child": "CHILD_MAJOR",
    "grown child": "CHILD_MAJOR",
    "under 13": "CHILD_UNDER_13",
    "under thirteen": "CHILD_UNDER_13",
    "younger than 13": "CHILD_UNDER_13",
    "over 13": "CHILD_OVER_13",
    "over thirteen": "CHILD_OVER_13",
    "older than 13": "CHILD_OVER_13",
    "teenager": "CHILD_OVER_13"
}

SPOUSE_AGE_MAPPINGS = {
    "spouse under 65": "SPOUSE_UNDER65",
    "spouse under65": "SPOUSE_UNDER65",
    "spouse below 65": "SPOUSE_UNDER65",
    "spouse over 65": "SPOUSE_OVER65",
    "spouse over65": "SPOUSE_OVER65",
    "spouse above 65": "SPOUSE_OVER65",
    "senior spouse": "SPOUSE_OVER65"
}



# Default form data structure
DEFAULT_FORM_DATA = {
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

# Enhanced 7-step conversation flow per specification
CONVERSATION_STEPS = [
    {
        "key": "username_and_records",
        "question": "Hey! What's your name and how many records do you want to generate?",
        "required": True,
        "step": 1,
        "extracts": ["username", "numberOfRecords"]
    },
    {
        "key": "environment_usertype", 
        "question": "Hey {username}! To proceed, I need the environment and user type you want to generate for.",
        "required": True,
        "step": 2,
        "extracts": ["environment", "usertype"]
    },
    {
        "key": "detailed_specifications",
        "question": "Hey {username}, to generate {numberOfRecords} records, please provide distributions for states, gender, enrollment type, and member age.",
        "required": True,
        "step": 3,
        "extracts": ["states", "gender", "enrollment", "member_age"]
    },
    {
        "key": "family_details",
        "question": "Based on your enrollment types, I need dependents and spouse details.",
        "required": True,
        "step": 4,
        "extracts": ["dependents", "spouse"]
    },
    {
        "key": "missing_information",
        "question": "I'm missing details for {missing_fields}. Could you please provide that?",
        "required": True,
        "step": 5,
        "extracts": ["missing_fields"]
    },
    {
        "key": "confirmation",
        "question": "Here's what I've got so far — does this look correct?\n\n{summary}\n\n✅ Yes — Proceed to submission\n🔄 Change — Modify fields",
        "required": True,
        "step": 6,
        "extracts": ["confirmation_choice"]
    },
    {
        "key": "edit_and_update",
        "question": "Which field(s) would you like to modify? Please specify what you'd like to change.",
        "required": False,
        "step": 7,
        "extracts": ["field_updates"]
    },
    {
        "key": "final_submission",
        "question": "✅ Success! Your request has been submitted and the JSON has been created.",
        "required": True,
        "step": 8,
        "extracts": ["completion"]
    }
]

# Enrollment hierarchy logic for dependency rules
ENROLLMENT_HIERARCHY = {
    "self_only": ["self only", "individual", "single"],
    "self_plus_one": ["self + 1", "self+1", "self plus one", "couple"],
    "self_family": ["self + family", "self+family", "family", "self plus family"]
}

# Enrollment dependency rules based on hierarchy
ENROLLMENT_DEPENDENCY_RULES = {
    "self_only": {
        "dependents": "EMPTY",
        "spouse": "EMPTY"
    },
    "self_plus_one": {
        "dependents": "MANDATORY",
        "spouse": "OPTIONAL"  # If missing, map to "EMPTY"
    },
    "self_family": {
        "dependents": "MANDATORY", 
        "spouse": "OPTIONAL"  # If missing, map to "EMPTY"
    }
}
