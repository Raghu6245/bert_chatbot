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
    "overseas": "OS", "international": "OS", "foreign": "OS", "other": "OS"
}

# Enrollment mappings
ENROLLMENT_MAP = {
    "FEPOC Standard-Self Only": "104",
    "FEPOC Standard-Self + Family": "105", 
    "FEPOC Standard-Self + 1": "106",
    "FEPOC Basic-Self Only": "111",
    "FEPOC Basic-Self + Family": "112",
    "FEPOC Basic-Self + 1": "113",
    "FEHB Blue Cross Basic": "101",
    "FEHB Blue Cross Standard": "102",
    "FEHB High Option": "201",
    "FEHB Standard Option": "202",
    "GEHA High": "301",
    "GEHA Standard": "302",
    "Kaiser High": "401",
    "Kaiser Standard": "402"
}

ALL_ENROLLMENT_TYPES = list(ENROLLMENT_MAP.keys())

# Child type constants
ALL_CHILD_TYPES = [
    "CHILD_NEW_BORN", 
    "CHILD_MINOR", 
    "CHILD_MAJOR", 
    "CHILD_UNDER_13", 
    "CHILD_OVER_13"
]

# Spouse age options
SPOUSE_AGE_OPTIONS = ["SPOUSE_UNDER65", "SPOUSE_OVER65"]

# Country options
COUNTRY_OPTIONS = [
    "US", "GB", "CA", "AU", "DE", "FR", "IT", "ES", "NL", "BE",
    "IL", "ZA", "IQ", "AF", "IN", "CN", "JP", "KR", "BR", "MX",
    "RU", "UA", "PL", "SE", "NO", "DK", "FI", "AT", "CH", "ZW"
]

# Natural language mappings
CHILD_TYPE_MAPPINGS = {
    "newborn": "CHILD_NEW_BORN",
    "new born": "CHILD_NEW_BORN", 
    "baby": "CHILD_NEW_BORN",
    "infant": "CHILD_NEW_BORN",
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
    "younger spouse": "SPOUSE_UNDER65",
    "spouse below 65": "SPOUSE_UNDER65",
    "spouse over 65": "SPOUSE_OVER65",
    "spouse over65": "SPOUSE_OVER65",
    "older spouse": "SPOUSE_OVER65",
    "spouse above 65": "SPOUSE_OVER65",
    "senior spouse": "SPOUSE_OVER65"
}

COUNTRY_MAPPINGS = {
    "great britain": "GB",
    "united kingdom": "GB",
    "uk": "GB",
    "britain": "GB",
    "israel": "IL",
    "south africa": "ZA",
    "iraq": "IQ",
    "afghanistan": "AF",
    "australia": "AU",
    "zimbabwe": "ZW"
}

# Default form data structure
DEFAULT_FORM_DATA = {
    "username": "",
    "numberOfRecords": 1000,
    "enrollmentCode": "",
    "effectiveDate": "",
    "memberAge": {},
    "childType": {},
    "spouseAge": {},
    "optionalEntries": {},
    "countryList": {},
    "cityZip": {},
    "state_percentages": {},
    "gender_percentages": {"Male": 50, "Female": 50},
    "state_default": "OS",
}

# Conversation flow steps
CONVERSATION_STEPS = [
    {
        "key": "username",
        "question": "Hi! I'm your AI assistant for generating synthetic data. What's your name?",
        "required": True
    },
    {
        "key": "numberOfRecords", 
        "question": "How many records would you like me to generate?",
        "required": True
    },
    {
        "key": "state_percentages",
        "question": "Which states should I include and what percentages? (e.g., 'California 60%, Texas 40%')",
        "required": True
    },
    {
        "key": "gender_percentages",
        "question": "What gender distribution? (e.g., 'Male 60%, Female 40%')",
        "required": False
    },
    {
        "key": "enrollmentCode",
        "question": "What enrollment types do you need? (e.g., 'FEPOC Standard Family 70%, Basic Self Only 30%')",
        "required": True
    },
    {
        "key": "effectiveDate",
        "question": "What's the effective date for this data? (e.g., '2024-01-01')",
        "required": True
    },
    {
        "key": "memberAge",
        "question": "Any specific age distributions? (e.g., 'over 65: 30%, under 65: 70%')",
        "required": False
    },
    {
        "key": "childType",
        "question": "Need child type data? (e.g., 'newborn 20%, minor 30%')",
        "required": False
    },
    {
        "key": "spouseAge", 
        "question": "Spouse age distributions? (e.g., 'spouse under 65: 60%')",
        "required": False
    },
    {
        "key": "optionalEntries",
        "question": "Any optional entries to include? (e.g., 'email yes, phone no')",
        "required": False
    },
    {
        "key": "countryList",
        "question": "Include country data? (e.g., 'US yes, GB yes')",
        "required": False
    },
    {
        "key": "cityZip",
        "question": "Need city/zip information? (e.g., 'New York 10001, Los Angeles 90210')",
        "required": False
    },
    {
        "key": "confirmation",
        "question": "Great! I've collected all the information. Should I generate your synthetic data now?",
        "required": True
    }
]
