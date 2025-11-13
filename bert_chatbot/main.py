"""
Main Launcher for BERT Chatbot
==============================

This file serves as the main entry point for the BERT-based chatbot
for synthetic data generation.

Run this file with: streamlit run main.py
"""

import streamlit as st
import sys
import os

# Add current directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Import the enhanced chatbot UI
from chatbot_ui import render_enhanced_bert_chatbot

def main():
    """Main function to launch the BERT chatbot."""
    # Configure Streamlit page
    st.set_page_config(
        page_title="BERT Chatbot - Synthetic Data Generator",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Add custom CSS for better styling
    st.markdown("""
    <style>
    .main > div {
        padding-top: 2rem;
    }
    .stChatMessage {
        border-radius: 10px;
        margin: 10px 0;
    }
    .stProgress > div > div {
        background-color: #00c896;
    }
    
    /* Custom chat styling */
    .bot-message {
        background-color: #2d3748;
        color: #ffffff;
        padding: 15px;
        border-radius: 15px 15px 15px 5px;
        margin: 10px 50px 10px 10px;
        border-left: 4px solid #4299e1;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .user-message {
        background-color: #38a169;
        color: #ffffff;
        padding: 15px;
        border-radius: 15px 15px 5px 15px;
        margin: 10px 10px 10px 50px;
        border-right: 4px solid #68d391;
        text-align: right;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .chat-container {
        max-width: 800px;
        margin: 0 auto;
    }
    
    .bot-message strong {
        color: #90cdf4;
    }
    
    .user-message strong {
        color: #c6f6d5;
    }
    </style>
    """, unsafe_allow_html=True)
    
        # Render the enhanced chatbot interface
    render_enhanced_bert_chatbot()

if __name__ == "__main__":
    main()
