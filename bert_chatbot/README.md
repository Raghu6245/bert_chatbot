# BERT Chatbot for Synthetic Data Generation

This directory contains a BERT-based chatbot implementation that can understand natural language input and extract structured information for synthetic data generation.

## Features

- **Natural Language Understanding**: Uses BERT models to understand user intent and extract entities
- **Multi-step Conversation**: Guides users through all required data collection steps
- **Intelligent Entity Extraction**: Extracts usernames, numbers, state percentages, gender distributions, etc.
- **Validation**: Ensures data integrity (e.g., percentages sum to 100%)
- **Streamlit UI**: Modern chat interface with conversation history

## Files

- `bert_chatbot.py`: Main chatbot class with conversation management
- `entity_extractors.py`: Specialized entity extraction functions
- `chatbot_ui.py`: Streamlit user interface
- `requirements.txt`: Python dependencies
- `__init__.py`: Package initialization

## Usage

Run the chatbot:
Activate venv using .venv\Scripts\Activate.ps1
```bash
streamlit run chatbot_ui.py
```

## Examples

The chatbot can understand natural language like:

- **Username**: "My name is john123", "I am sarah", or just "alex"
- **Records**: "I need 100 records", "Generate 50 records", or just "75"
- **States**: "California 50% and Texas 50%", "CA with 60% and NY 40%"
- **Gender**: "Male 60% Female 40%", "Men with 70% and Women 30%"

## Data Flow

1. User provides input in natural language
2. BERT model processes and understands the intent
3. Entity extractors pull out structured data
4. Data is validated and stored
5. Process continues until all required fields are collected
6. Final data is passed to the existing `save_form_data` function

## Integration

This chatbot integrates seamlessly with the existing synthetic data generation system by using the same data structures and `save_form_data` function from `utils.py`.
