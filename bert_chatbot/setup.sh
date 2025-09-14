#!/bin/bash

# BERT Chatbot Setup Script
# =========================

echo "Setting up BERT Chatbot for Synthetic Data Generation..."
echo "========================================================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

echo "✅ Python 3 found"

# Check if pip is installed
if ! command -v pip3 &> /dev/null; then
    echo "❌ pip3 is not installed. Please install pip."
    exit 1
fi

echo "✅ pip3 found"

# Install requirements
echo "📦 Installing Python dependencies..."
pip3 install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "✅ Dependencies installed successfully"
else
    echo "❌ Failed to install dependencies"
    exit 1
fi

# Test the entity extractors
echo "🧪 Testing entity extractors..."
python3 test_extractors.py

if [ $? -eq 0 ]; then
    echo "✅ Entity extractors test passed"
else
    echo "⚠️  Entity extractors test had issues"
fi

echo ""
echo "🚀 Setup complete! You can now run the chatbot with:"
echo "   streamlit run main.py"
echo ""
echo "📚 For more information, see README.md"
