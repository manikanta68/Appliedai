#!/usr/bin/env python3
"""
Compatibility fix script for the AI-Powered Reviewer Selection System
This script fixes common import and compatibility issues
"""

import subprocess
import sys
import os

def fix_sklearn_imports():
    """Fix sklearn import issues"""
    print("🔧 Fixing sklearn imports...")
    
    # Test if sklearn imports work
    try:
        from sklearn.metrics.pairwise import cosine_similarity
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import LatentDirichletAllocation, NMF
        print("✅ sklearn imports working correctly")
        return True
    except ImportError as e:
        print(f"❌ sklearn import error: {e}")
        return False

def fix_gensim_imports():
    """Fix gensim import issues"""
    print("🔧 Fixing gensim imports...")
    
    try:
        from gensim.models import Word2Vec, Doc2Vec
        from gensim.models.doc2vec import TaggedDocument
        print("✅ gensim imports working correctly")
        return True
    except ImportError as e:
        print(f"❌ gensim import error: {e}")
        return False

def fix_nltk_data():
    """Download required NLTK data"""
    print("🔧 Downloading NLTK data...")
    
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        print("✅ NLTK data downloaded successfully")
        return True
    except Exception as e:
        print(f"❌ NLTK data download failed: {e}")
        return False

def fix_spacy_model():
    """Download spaCy model"""
    print("🔧 Downloading spaCy model...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        print("✅ spaCy model downloaded successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"⚠️  spaCy model download failed: {e}")
        print("   The system will work without it, but with reduced functionality")
        return False

def test_all_imports():
    """Test all critical imports"""
    print("🧪 Testing all imports...")
    
    try:
        # Test basic imports
        import streamlit as st
        import pandas as pd
        import numpy as np
        import plotly.express as px
        print("✅ Basic imports working")
        
        # Test sklearn
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        from sklearn.decomposition import LatentDirichletAllocation, NMF
        print("✅ sklearn imports working")
        
        # Test gensim
        from gensim.models import Word2Vec, Doc2Vec
        from gensim.models.doc2vec import TaggedDocument
        print("✅ gensim imports working")
        
        # Test PDF libraries
        import PyPDF2
        import pdfplumber
        import fitz  # PyMuPDF
        print("✅ PDF libraries working")
        
        # Test our custom modules
        from src.pdf_parsers import PDFParserManager
        from src.text_processor import TextProcessor
        from src.similarity_methods import SimilarityMethods
        from src.dataset_manager import DatasetManager
        from src.ranking_system import RankingSystem
        from src.ui_components import UIComponents
        print("✅ Custom modules working")
        
        return True
        
    except Exception as e:
        print(f"❌ Import test failed: {e}")
        return False

def reinstall_packages():
    """Reinstall packages with correct versions"""
    print("🔄 Reinstalling packages...")
    
    packages = [
        "numpy==1.24.3",
        "pandas==2.1.3", 
        "scikit-learn==1.3.2",
        "gensim==4.3.2",
        "nltk==3.8.1",
        "spacy==3.7.2",
        "streamlit==1.28.1",
        "plotly==5.17.0",
        "PyPDF2==3.0.1",
        "pdfplumber==0.10.3",
        "pymupdf==1.23.8"
    ]
    
    try:
        for package in packages:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", package])
        print("✅ Packages reinstalled successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Package reinstallation failed: {e}")
        return False

def main():
    """Main compatibility fix function"""
    print("🔧 AI-Powered Reviewer Selection System - Compatibility Fix")
    print("=" * 60)
    
    # Test current state
    print("📋 Testing current state...")
    if test_all_imports():
        print("🎉 All imports working correctly! No fixes needed.")
        return True
    
    # Apply fixes
    fixes = [
        ("Fixing sklearn imports", fix_sklearn_imports),
        ("Fixing gensim imports", fix_gensim_imports),
        ("Downloading NLTK data", fix_nltk_data),
        ("Downloading spaCy model", fix_spacy_model),
    ]
    
    success_count = 0
    for fix_name, fix_function in fixes:
        print(f"\n🔧 {fix_name}...")
        try:
            if fix_function():
                success_count += 1
        except Exception as e:
            print(f"❌ {fix_name} failed: {e}")
    
    # If still having issues, try reinstalling packages
    if success_count < len(fixes):
        print("\n🔄 Attempting package reinstallation...")
        if reinstall_packages():
            print("✅ Package reinstallation completed")
            # Test again
            if test_all_imports():
                print("🎉 All imports now working correctly!")
                return True
    
    print("\n" + "=" * 60)
    print(f"📊 Fix Results: {success_count}/{len(fixes)} fixes applied")
    
    if test_all_imports():
        print("🎉 All imports working correctly!")
        print("\nTo run the application:")
        print("streamlit run Appliedai.py")
    else:
        print("⚠️  Some issues remain. Please check the error messages above.")
        print("\nManual fix suggestions:")
        print("1. Update pip: python -m pip install --upgrade pip")
        print("2. Reinstall packages: pip install -r requirements.txt --force-reinstall")
        print("3. Check Python version compatibility")
    
    return test_all_imports()

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
