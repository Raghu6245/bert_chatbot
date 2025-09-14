"""
Test script to simulate the UI workflow and identify the 'type' error
"""
import os
import sys

# Set up the environment like Streamlit would
os.environ['STREAMLIT_BROWSER_GATHER_USAGE_STATS'] = 'false'

# Import required modules
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# Mock streamlit session state
class MockSessionState:
    def __init__(self):
        self.data = {}
    
    def __getattr__(self, name):
        return self.data.get(name)
    
    def __setattr__(self, name, value):
        if name == 'data':
            super().__setattr__(name, value)
        else:
            self.data[name] = value
    
    def __contains__(self, name):
        return name in self.data

# Mock streamlit
class MockStreamlit:
    def __init__(self):
        self.session_state = MockSessionState()
    
    def error(self, msg):
        print(f"ERROR: {msg}")
    
    def success(self, msg):
        print(f"SUCCESS: {msg}")
    
    def spinner(self, msg):
        return MockSpinner(msg)

class MockSpinner:
    def __init__(self, msg):
        self.msg = msg
    
    def __enter__(self):
        print(f"SPINNER: {self.msg}")
        return self
    
    def __exit__(self, *args):
        pass

# Replace streamlit import
sys.modules['streamlit'] = MockStreamlit()
st = MockStreamlit()

try:
    print("Testing BERTChatbot initialization...")
    from bert_chatbot import BERTChatbot
    
    # Initialize the chatbot
    chatbot = BERTChatbot()
    print("✅ Chatbot initialized successfully")
    
    # Test the complete workflow
    print("\n🔄 Testing complete workflow...")
    
    # Simulate user inputs for each step
    test_inputs = [
        "My name is testuser",  # username
        "I need 50 records",    # numberOfRecords
        "California 60% and Texas 40%",  # statePercentage
        "Male 70% Female 30%",  # subscriberGender
        "skip",  # enrollmentData
        "skip",  # effectiveDateValue
        "over65 40% under65 60%",  # memberAgeData
        "skip",  # childTypeData
        "skip",  # spouseAgeData
        "skip",  # optionalEntriesData
        "skip",  # countryListData
        "skip",  # cityZipData
        "yes"    # confirmation
    ]
    
    for i, user_input in enumerate(test_inputs):
        print(f"\n--- Step {i+1}: {chatbot.get_current_step()['step']} ---")
        print(f"Question: {chatbot.get_next_question()}")
        print(f"User input: {user_input}")
        
        success, response = chatbot.process_user_input(user_input)
        print(f"Result: {'✅' if success else '❌'} {response}")
        
        if not success and "error" in response.lower():
            print(f"❌ FOUND THE ERROR: {response}")
            break
        
        # Check if we're done
        if chatbot.get_current_step()["step"] == "complete":
            print("🎉 Workflow completed successfully!")
            break
    
    print("\n📊 Final data structure:")
    print(st.session_state.chatbot_data)

except Exception as e:
    print(f"❌ Error during testing: {e}")
    import traceback
    traceback.print_exc()
