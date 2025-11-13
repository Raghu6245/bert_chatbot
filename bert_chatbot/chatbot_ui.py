import streamlit as st
import sys
import os
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from chatbot import EnhancedBERTChatbot

def render_enhanced_bert_chatbot():
    st.title("Synthetic Data Generation Chatbot")
    st.markdown("---")
    
    # Add custom CSS for chat alignment
    st.markdown("""
    <style>
    .user-message {
        background-color: #f1f3f5;
        color: #333;
        padding: 10px 15px;
        border-radius: 15px 15px 5px 15px;
        margin: 10px 0;
        margin-left: 35%;
        text-align: left;
        max-width: 60%;
        float: right;
        clear: both;
        position: relative;
        right: -5px;
    }
    .bot-message {
        background-color: #007bff;
        color: white;
        padding: 10px 15px;
        border-radius: 15px 15px 15px 5px;
        margin: 10px 0 10px 0;
        text-align: left;
        max-width: 85%;
        float: left;
        clear: both;
        position: relative;
        left: -12px;
    }
    .chat-container {
        overflow: hidden;
        margin-bottom: 10px;
        margin-left: 0;
        padding-left: 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Initialize chatbot
    if 'enhanced_bert_chatbot' not in st.session_state:
        with st.spinner("Initializing BERT models..."):
            try:
                st.session_state.enhanced_bert_chatbot = EnhancedBERTChatbot()
                # st.success("Chatbot initialized!")
            except Exception as e:
                st.error(f"Failed to initialize: {e}")
                return
    
    chatbot = st.session_state.enhanced_bert_chatbot
    
    # Show progress
    current_step = st.session_state.conversation_step
    total_steps = len(chatbot.conversation_steps)
    progress = min(current_step / total_steps, 1.0)
    # st.progress(progress)
    # st.write(f"Step {current_step + 1}/{total_steps}")
    
    # Show conversation history
    if st.session_state.conversation_history:
        # st.subheader("Conversation")
        for role, message in st.session_state.conversation_history:
            if role == "user":
                # User messages on the right with blue background
                st.markdown(f"""
                <div class="chat-container">
                    <div class="user-message">
                        {message}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                # Assistant messages on the left with gray background
                st.markdown(f"""
                <div class="chat-container">
                    <div class="bot-message">
                        {message}
                    </div>
                </div>
                """, unsafe_allow_html=True)
    
    # Get current question and step info
    try:
        current_question = chatbot.get_next_question()
        current_step = chatbot.get_current_step()
        
        # Ensure current_step is a dictionary
        if not isinstance(current_step, dict):
            st.error(f"Error: Expected dictionary from get_current_step(), got {type(current_step)}: {current_step}")
            current_step = {"key": "unknown", "question": "Error in conversation flow"}
    except Exception as e:
        st.error(f"Error getting conversation state: {e}")
        current_step = {"key": "error", "question": "Error in conversation flow"}
        current_question = "There was an error. Please refresh the page."
    
    # Check if complete
    if current_step.get("key") == "complete":
        st.success("Complete! Data generated successfully.")
        if st.button("Reset"):
            chatbot.reset_conversation()
            st.rerun()
        return
    
    # Show current question logic - Enhanced for robust handling  
    show_question = True
    
    if st.session_state.conversation_history:
        last_speaker, last_message = st.session_state.conversation_history[-1]
        
        # Don't show question if:
        # 1. It's exactly the same as the last assistant message (duplicate)
        if (last_speaker == "assistant" and last_message == current_question):
            show_question = False
        # 2. The last interaction was a failure - let the failure message guide the user
        elif (last_speaker == "assistant" and 
              hasattr(st.session_state, 'last_interaction_success') and 
              st.session_state.last_interaction_success is False):
            # Don't show original question after a failure - the failure message is sufficient
            show_question = False
        # 3. After a successful step completion, show the next question
        # (This is handled naturally - success advances step, so current_question changes)
    
    if show_question:
        st.markdown(f"""
        <div class="chat-container">
            <div class="bot-message">
                {current_question}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Special handling for confirmation step - show data table
    if isinstance(current_step, dict) and current_step.get("key") == "confirmation" and st.session_state.collected_data:
        st.subheader("📋 Your Data Summary")
        
        # Create a nice summary table
        data = st.session_state.collected_data
        
        # Basic information section
        st.write("**📌 Basic Information:**")
        basic_data = []
        
        if "username" in data:
            basic_data.append({"Field": "👤 Name", "Value": str(data["username"])})
        if "numberOfRecords" in data:
            basic_data.append({"Field": "📊 Total Records", "Value": str(data["numberOfRecords"])})
        if "environment" in data:
            basic_data.append({"Field": "🌐 Environment", "Value": str(data["environment"])})
        if "usertype" in data:
            basic_data.append({"Field": "👥 User Type", "Value": str(data["usertype"])})
        
        if basic_data:
            df_basic = pd.DataFrame(basic_data)
            st.table(df_basic.set_index('Field'))
        
        # Distribution data section
        st.write("**📊 Distribution Breakdown:**")
        dist_data = []
        
        if "states" in data and data["states"]:
            for state, count in data["states"].items():
                dist_data.append({"Category": "🌍 States", "Item": state, "Count": count})
        
        if "gender" in data and data["gender"]:
            for gender, count in data["gender"].items():
                dist_data.append({"Category": "👫 Gender", "Item": gender, "Count": count})
        
        if "enrollment" in data and data["enrollment"]:
            for enrollment, count in data["enrollment"].items():
                # Truncate long enrollment names for better display
                enrollment_short = enrollment.replace("FEPOC ", "").replace("-Self + Family", " (Fam)").replace("-Self Only", " (Self)")
                dist_data.append({"Category": "🏥 Enrollment", "Item": enrollment_short, "Count": count})
        
        if "member_age" in data and data["member_age"]:
            for age_cat, count in data["member_age"].items():
                age_display = age_cat.replace('over', 'Over ').replace('under', 'Under ')
                dist_data.append({"Category": "👤 Member Age", "Item": age_display, "Count": count})
        
        if "dependents" in data and data["dependents"]:
            for dep_type, count in data["dependents"].items():
                dep_display = dep_type.replace('CHILD_', '').replace('_', ' ').title()
                dist_data.append({"Category": "👶 Dependents", "Item": dep_display, "Count": count})
        
        if "spouse" in data and data["spouse"]:
            for spouse_type, count in data["spouse"].items():
                spouse_display = spouse_type.replace('SPOUSE_', '').replace('UNDER65', 'Under 65').replace('OVER65', 'Over 65')
                dist_data.append({"Category": "💑 Spouse", "Item": spouse_display, "Count": count})
        
        if dist_data:
            df_dist = pd.DataFrame(dist_data)
            st.table(df_dist)
        
        # Validation summary
        total_records = data.get("numberOfRecords", 0)
        states_total = sum(data.get("states", {}).values())
        gender_total = sum(data.get("gender", {}).values())
        
        st.success(f"✅ **Validation Check**: States: {states_total}/{total_records} records, Gender: {gender_total}/{total_records} records")
        
        # Clear instruction
        st.info("👆 **Please respond with**: ✅ 'Yes' to proceed or 🔄 'Change' to modify data")
    
    
    # User input
    user_input = st.chat_input("Your response...")
    
    # Only process input if conversation is not completed
    current_step_check = chatbot.get_current_step()
    if isinstance(current_step_check, dict) and current_step_check.get("key") != "completed" and user_input:
        # Add to conversation history
        st.session_state.conversation_history.append(("user", user_input))
        
        # Process response
        success, response = chatbot.process_user_input(user_input)
        
        # Track the last interaction result
        st.session_state.last_interaction_success = success
        
        # Add bot response to history
        st.session_state.conversation_history.append(("assistant", response))
        
        # Rerun to update display
        st.rerun()
    elif isinstance(current_step_check, dict) and current_step_check.get("key") == "completed":
        # Show completion message and disable input
        st.success("🎉 **Conversation completed!** Your data has been generated successfully.")
        st.info("💡 **Tip**: Refresh the page to start a new conversation.")
    
    # Show collected data in sidebar
    st.sidebar.subheader("Collected Data")
    if st.session_state.collected_data:
        for key, value in st.session_state.collected_data.items():
            st.sidebar.write(f"**{key}**: {value}")
    
    # Show missing fields if any
    if st.session_state.missing_fields:
        st.sidebar.subheader("Missing Information")
        for field in st.session_state.missing_fields:
            st.sidebar.write(f"- {field}")

if __name__ == "__main__":
    render_enhanced_bert_chatbot()