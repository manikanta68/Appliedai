#!/usr/bin/env python3
"""
Installation script for the AI-Powered Reviewer Selection System
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def download_spacy_model():
    """Download spaCy model"""
    print("\n🔤 Downloading spaCy model...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        print("✅ spaCy model downloaded successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"⚠️  Failed to download spaCy model: {e}")
        print("   The system will work without it, but with reduced functionality")
        return False

def create_directories():
    """Create necessary directories"""
    print("\n📁 Creating directories...")
    
    directories = ["temp_uploads", "src"]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created directory: {directory}")
    
    return True

def verify_installation():
    """Verify installation"""
    print("\n🔍 Verifying installation...")
    
    try:
        # Test imports
        from src.pdf_parsers import PDFParserManager
        from src.text_processor import TextProcessor
        from src.similarity_methods import SimilarityMethods
        from src.dataset_manager import DatasetManager
        from src.ranking_system import RankingSystem
        from src.ui_components import UIComponents
        
        print("✅ All modules imported successfully")
        
        # Test basic functionality
        pdf_manager = PDFParserManager()
        parsers = pdf_manager.get_available_parsers()
        print(f"✅ PDF parsers available: {len(parsers)}")
        
        similarity_methods = SimilarityMethods()
        methods = similarity_methods.get_available_methods()
        print(f"✅ Similarity methods available: {len(methods)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Verification failed: {e}")
        return False

def main():
    """Main installation function"""
    print("🚀 AI-Powered Reviewer Selection System - Installation")
    print("=" * 60)
    
    steps = [
        ("Installing requirements", install_requirements),
        ("Creating directories", create_directories),
        ("Downloading spaCy model", download_spacy_model),
        ("Verifying installation", verify_installation)
    ]
    
    success_count = 0
    
    for step_name, step_function in steps:
        print(f"\n📋 {step_name}...")
        try:
            if step_function():
                success_count += 1
        except Exception as e:
            print(f"❌ {step_name} failed: {e}")
    
    print("\n" + "=" * 60)
    print(f"📊 Installation Results: {success_count}/{len(steps)} steps completed")
    
    if success_count == len(steps):
        print("🎉 Installation completed successfully!")
        print("\nTo run the application:")
        print("streamlit run Appliedai.py")
        print("\nTo test the system:")
        print("python test_system.py")
        print("\nTo see a demo:")
        print("python demo_system.py")
    else:
        print("⚠️  Installation completed with some issues.")
        print("   The system may still work, but some features might be limited.")
    
    return success_count == len(steps)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
