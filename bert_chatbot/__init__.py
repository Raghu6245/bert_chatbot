"""
BERT Chatbot Package
===================

This package contains a BERT-based chatbot for synthetic data generation
that can understand natural language input and extract structured information.
"""

from .bert_chatbot import BERTChatbot
from .entity_extractors import EntityExtractors
from .chatbot_ui import render_bert_chatbot

__version__ = "1.0.0"
__all__ = ["BERTChatbot", "EntityExtractors", "render_bert_chatbot"]
