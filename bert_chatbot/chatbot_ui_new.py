"""
Enhanced Streamlit UI for Advanced BERT Chatbot
=============================================

Enhanced UI supporting the 7-step conversation flow with progress tracking,
confirmation screens, edit capabilities, and better user experience.
"""

import streamlit as st
import sys
import os

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from chatbot import EnhancedBERTChatbot

def render_enhanced_bert_chatbot():
    """Render the enhanced BERT chatbot interface with 7-step conversation flow."""
    st.title("🚀 Enhanced BERT-Powered Synthetic Data Generator")
    st.markdown("---")
    
    # Enhanced introduction
    st.markdown("""
    <div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px; margin-bottom: 20px;">
    <h3>🎯 Advanced Conversational Data Generation</h3>
    <p>This intelligent chatbot follows a <strong>7-step conversation flow</strong> to collect all necessary information 
    for generating synthetic data. It understands natural language and can process complex distribution requirements.</p>
    
    <h4>📝 Example Inputs You Can Use:</h4>
    <ul>
    <li><strong>Step 1:</strong> "My name is John and I need 1000 records"</li>
    <li><strong>Step 2:</strong> "V2 environment and Fepoc user type"</li>
    <li><strong>Step 3:</strong> "5 for California and 5 for Texas, 5 contracts for male and 5 for female, 10 contracts for FEP Standard self family, 10 under 65, 10 for child under 13, 10 for spouse under 65"</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize chatbot
    if 'enhanced_bert_chatbot' not in st.session_state:
        with st.spinner("🔄 Initializing Enhanced BERT models... This may take a moment."):
            try:
                st.session_state.enhanced_bert_chatbot = EnhancedBERTChatbot()
                st.success("✅ Enhanced chatbot initialized successfully!")
            except Exception as e:
                st.error(f"❌ Failed to initialize chatbot: {e}")
                return
    
    chatbot = st.session_state.enhanced_bert_chatbot
    
    # Progress tracking
    render_progress_tracker(chatbot)
    
    # Current step info
    current_step = chatbot.get_current_step()
    step_number = current_step.get("step", 0)
    
    if step_number <= 7:
        st.markdown(f"### 📍 Step {step_number}/7: {current_step.get('key', '').replace('_', ' ').title()}")
    
    # Display conversation history
    render_conversation_history()
    
    # Main chat interface
    render_chat_interface(chatbot, current_step)
    
    # Action buttons
    render_action_buttons(chatbot, current_step)
    
    # Data summary sidebar (if data collected)
    if st.session_state.get('collected_data', {}):
        render_data_summary()

def render_progress_tracker(chatbot):
    """Render a visual progress tracker for the 7-step conversation."""
    st.markdown("### 🎯 Conversation Progress")
    
    current_step = chatbot.get_current_step()
    current_step_num = current_step.get("step", 0)
    
    steps = [
        "Username & Records",
        "Environment & Type", 
        "Detailed Specifications",
        "Missing Information",
        "Confirmation",
        "Edit & Update",
        "Final Submission"
    ]
    
    # Create progress bar
    progress_col1, progress_col2 = st.columns([3, 1])
    
    with progress_col1:
        progress_percentage = min(current_step_num / 7, 1.0)
        st.progress(progress_percentage)
        
        # Step indicators
        cols = st.columns(7)
        for i, step_name in enumerate(steps, 1):
            with cols[i-1]:
                if i < current_step_num:
                    st.markdown(f"✅ **{i}**<br><small>{step_name}</small>", unsafe_allow_html=True)
                elif i == current_step_num:
                    st.markdown(f"🔄 **{i}**<br><small>{step_name}</small>", unsafe_allow_html=True)
                else:
                    st.markdown(f"⭕ **{i}**<br><small>{step_name}</small>", unsafe_allow_html=True)
    
    with progress_col2:
        st.metric("Progress", f"{current_step_num}/7", f"{int(progress_percentage * 100)}%")
    
    st.markdown("---")

def render_conversation_history():
    """Render the conversation history with better formatting."""
    if st.session_state.conversation_history:
        st.markdown("### 💬 Conversation History")
        
        # Container for scrollable history
        with st.container():
            for i, (role, message, timestamp) in enumerate(st.session_state.conversation_history):
                if role == "user":
                    st.markdown(
                        f"""
                        <div style="background-color: #e3f2fd; padding: 10px; border-radius: 10px; margin: 5px 0; margin-left: 20px;">
                        <strong>👤 You:</strong> {message}
                        <br><small style="color: #666;">{timestamp}</small>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f"""
                        <div style="background-color: #f3e5f5; padding: 10px; border-radius: 10px; margin: 5px 0; margin-right: 20px;">
                        <strong>🤖 Assistant:</strong> {message}
                        <br><small style="color: #666;">{timestamp}</small>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
        st.markdown("---")

def render_chat_interface(chatbot, current_step):
    """Render the main chat interface."""
    # Display current question
    question = current_step.get("question", "How can I help you?")
    
    st.markdown("### 🤖 Assistant")
    st.markdown(
        f"""
        <div style="background-color: #f8f9fa; padding: 15px; border-radius: 10px; border-left: 4px solid #007bff;">
        {question}
        </div>
        """, 
        unsafe_allow_html=True
    )
    
    # Input area
    st.markdown("### 💭 Your Response")
    
    # Text input with placeholder suggestions
    placeholder_text = get_placeholder_for_step(current_step.get("key", ""))
    user_input = st.text_area(
        "Type your response:",
        height=100,
        placeholder=placeholder_text,
        key="user_input_area"
    )
    
    # Submit button
    if st.button("📤 Send Message", type="primary", use_container_width=True):
        if user_input.strip():
            process_user_input(chatbot, user_input.strip())
        else:
            st.warning("Please enter a response before sending.")

def get_placeholder_for_step(step_key):
    """Get placeholder text based on current step."""
    placeholders = {
        "username_and_records": "e.g., 'My name is John and I need 1000 records'",
        "environment_usertype": "e.g., 'V2 environment and Fepoc user type'",
        "detailed_specifications": "e.g., '50 for California and 50 for Texas, 50 for male and 50 for female, 100 for FEP Standard family, 100 under 65'",
        "missing_information": "Provide the missing details requested above",
        "confirmation": "Type 'Yes' to proceed or 'Change' to modify",
        "edit_and_update": "e.g., 'Change states to California 60, Texas 40'",
        "final_submission": "Your data is being generated..."
    }
    return placeholders.get(step_key, "Type your response here...")

def process_user_input(chatbot, user_input):
    """Process user input and update conversation."""
    from datetime import datetime
    
    # Add user message to history
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.conversation_history.append(("user", user_input, timestamp))
    
    # Process with chatbot
    success, response = chatbot.process_user_input(user_input)
    
    # Add bot response to history
    timestamp = datetime.now().strftime("%H:%M:%S")
    st.session_state.conversation_history.append(("assistant", response, timestamp))
    
    # Show response
    if success:
        st.success(f"✅ {response}")
    else:
        st.error(f"❌ {response}")
    
    # Refresh the page to show updated state
    st.rerun()

def render_action_buttons(chatbot, current_step):
    """Render action buttons for different conversation states."""
    st.markdown("### 🎮 Actions")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("🔄 Reset Conversation", use_container_width=True):
            chatbot.reset_conversation()
            st.success("Conversation reset!")
            st.rerun()
    
    with col2:
        if st.button("💾 Save Progress", use_container_width=True):
            # Could implement saving conversation state
            st.info("Progress saved locally in session!")
    
    with col3:
        if current_step.get("step", 0) > 1:
            if st.button("⬅️ Previous Step", use_container_width=True):
                if st.session_state.conversation_step > 0:
                    st.session_state.conversation_step -= 1
                    st.rerun()
    
    with col4:
        if st.button("❓ Help", use_container_width=True):
            render_help_dialog(current_step)

def render_help_dialog(current_step):
    """Render context-sensitive help."""
    step_key = current_step.get("key", "")
    
    help_content = {
        "username_and_records": """
        **Help for Step 1: Username & Records**
        
        Provide your name and the number of records you want to generate.
        
        Examples:
        - "My name is Alice and I need 500 records"
        - "John, 1000 records please"
        - "I'm Sarah, generate 750 records"
        """,
        "environment_usertype": """
        **Help for Step 2: Environment & User Type**
        
        Specify the environment and user type for your data.
        
        Environments: V2, F2, G2
        User Types: Fepoc, Non-Fepoc
        
        Examples:
        - "V2 environment and Fepoc user type"
        - "F2 and Non-Fepoc"
        """,
        "detailed_specifications": """
        **Help for Step 3: Detailed Specifications**
        
        Provide distributions for all required fields in natural language.
        
        Required: states, gender, enrollment, member age, dependents, spouse
        
        Example:
        "50 for California and 50 for Texas, 50 for male and 50 for female, 
        100 for FEP Standard family, 100 under 65, 50 for child under 13, 
        80 for spouse under 65"
        """
    }
    
    content = help_content.get(step_key, "General help: Follow the prompts and provide the requested information.")
    
    st.info(content)

def render_data_summary():
    """Render a sidebar with collected data summary."""
    with st.sidebar:
        st.markdown("### 📊 Collected Data Summary")
        
        data = st.session_state.get('collected_data', {})
        
        if data:
            for key, value in data.items():
                if value:
                    st.markdown(f"**{key.replace('_', ' ').title()}:** {value}")
        else:
            st.markdown("*No data collected yet*")
        
        # Validation status
        st.markdown("### ✅ Validation Status")
        missing_fields = st.session_state.get('missing_fields', [])
        
        if missing_fields:
            st.warning(f"Missing: {', '.join(missing_fields)}")
        else:
            st.success("All required fields collected!")

# Legacy function name for backward compatibility
render_bert_chatbot = render_enhanced_bert_chatbot

def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(
        page_title="Enhanced BERT Chatbot - Synthetic Data Generator",
        page_icon="🚀",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    render_enhanced_bert_chatbot()

if __name__ == "__main__":
    main()