"""
Streamlit UI for BERT Chatbot
=============================

This module provides the Streamlit interface for the BERT-based chatbot
that handles synthetic data generation through natural language conversation.
"""

import streamlit as st
import sys
import os

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from chatbot import BERTChatbot

def render_bert_chatbot():
    """Render the BERT chatbot interface in Streamlit."""
    st.title("🤖 BERT-Powered Synthetic Data Generator")
    st.markdown("---")
    st.markdown("""
    Welcome to the intelligent chatbot that can understand natural language and generate synthetic data!
    
    **Examples of what you can say:**
    - Username: "My name is john123" or just "sai"
    - Records: "I need 100 records" or "Generate 50 records"
    - States: "California 50% and Texas 50%" or "CA with 60% and NY 40%"
    - Gender: "Male 60% Female 40%" or "Men with 70% and Women 30%"
    """)
    st.markdown("---")
    
    # Initialize chatbot
    if 'bert_chatbot' not in st.session_state:
        with st.spinner("🔄 Initializing BERT models... This may take a moment."):
            try:
                st.session_state.bert_chatbot = BERTChatbot()
                # st.success("✅ BERT chatbot initialized successfully!")
            except Exception as e:
                st.error(f"❌ Failed to initialize chatbot: {e}")
                return
    
    chatbot = st.session_state.bert_chatbot
    
    # Display conversation history
    if st.session_state.conversation_history:
        st.subheader("💬 Conversation History")
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        
        for i, (role, message) in enumerate(st.session_state.conversation_history):
            if role == "bot":
                st.markdown(f'''
                <div class="bot-message">
                    <strong>🤖 Assistant:</strong><br>
                    {message}
                </div>
                ''', unsafe_allow_html=True)
            else:
                st.markdown(f'''
                <div class="user-message">
                    <strong>👤 You:</strong><br>
                    {message}
                </div>
                ''', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Get current question
    current_question = chatbot.get_next_question()
    
    # Display current question only if it's not already in conversation history
    if current_question and chatbot.get_current_step()["key"] != "complete":
        # Check if this question is already in history
        question_in_history = False
        if st.session_state.conversation_history:
            question_in_history = st.session_state.conversation_history[-1][1] == current_question
        
        if not question_in_history:
            st.markdown('<div class="chat-container">', unsafe_allow_html=True)
            st.markdown(f'''
            <div class="bot-message">
                <strong>🤖 Assistant:</strong><br>
                <strong>{current_question}</strong>
            </div>
            ''', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Check if conversation is complete
    if chatbot.get_current_step()["key"] == "complete":
        st.success("🎉 Conversation completed! Your synthetic data has been generated.")
        
        col1, col2 = st.columns([1, 1])
        with col1:
            if st.button("🔄 Start New Conversation", type="primary"):
                chatbot.reset_conversation()
                st.rerun()
        with col2:
            if st.button("📊 View Generated Data"):
                st.json(st.session_state.chatbot_data)
        return
    
    # User input section
    st.markdown("### 💭 Your Response")
    
    # Use chat input for better UX
    user_input = st.chat_input("Type your response here...")
    
    if user_input and user_input.strip():
        # First, add the current question to history if it's not already there
        current_question = chatbot.get_next_question()
        if current_question and chatbot.get_current_step()["key"] != "complete":
            # Check if this question is already in history to avoid duplicates
            if not st.session_state.conversation_history or st.session_state.conversation_history[-1][1] != current_question:
                st.session_state.conversation_history.append(("bot", current_question))
        
        # Add user input to history
        st.session_state.conversation_history.append(("user", user_input))
        
        # Process input
        with st.spinner("🤔 Processing your response..."):
            success, bot_response = chatbot.process_user_input(user_input)
        
        # Add bot response to history
        st.session_state.conversation_history.append(("bot", bot_response))
        
        # Show immediate feedback
        if success:
            st.success("✅ " + bot_response)
        else:
            st.error("❌ " + bot_response)
        
        # Rerun to update the conversation
        st.rerun()
    
    # Action buttons
    st.markdown("### 🛠️ Actions")
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        if st.button("🔄 Reset Conversation"):
            chatbot.reset_conversation()
            st.success("Conversation reset!")
            st.rerun()
    
    with col2:
        if st.button("📋 Show Current Data"):
            with st.expander("Current Data Structure", expanded=True):
                st.json(st.session_state.chatbot_data)
    
    with col3:
        if st.button("❓ Help"):
            with st.expander("Help & Examples", expanded=True):
                st.markdown("""
                **How to use the chatbot:**
                
                1. **Username**: Provide your username in any natural way
                   - "My name is john123"
                   - "I am sarah"
                   - Just type "alex"
                
                2. **Number of Records**: Tell me how many records you need
                   - "I need 100 records"
                   - "Generate 50 records"
                   - Just type "75"
                
                3. **State Percentages**: Specify states and their percentages (must sum to 100%)
                   - "California 50% and Texas 50%"
                   - "CA with 60% and NY with 40%"
                   - "I want Virginia 30%, Georgia 30%, and Florida 40%"
                
                4. **Gender Distribution**: Specify gender percentages (must sum to 100%)
                   - "Male 60% Female 40%"
                   - "Men with 70% and Women with 30%"
                   - "Male 50%, Female 45%, Empty 5%"
                
                5. **Other Fields**: Follow the prompts for enrollment, dates, ages, etc.
                   - You can say "skip" for optional fields
                
                **Tips:**
                - Be specific with percentages
                - Use natural language - the AI understands context
                - If you make a mistake, just restart the conversation
                """)
    
    # Progress indicator
    current_step = st.session_state.chatbot_step
    total_steps = len(chatbot.conversation_steps)
    progress = min(current_step / total_steps, 1.0)
    
    st.markdown("### 📈 Progress")
    st.progress(progress)
    st.caption(f"Step {current_step + 1} of {total_steps}")
    
    # Show current step info
    current_step_info = chatbot.get_current_step()
    step_name = current_step_info["key"].replace("Data", "").replace("Value", "").title()
    if current_step_info["key"] != "complete":
        st.info(f"📍 Current Step: **{step_name}** ({'Required' if current_step_info.get('required', False) else 'Optional'})")


def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(
        page_title="BERT Chatbot - Synthetic Data Generator",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    render_bert_chatbot()


if __name__ == "__main__":
    main()
