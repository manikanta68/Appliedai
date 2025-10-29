#!/usr/bin/env python3
"""
Test script for the AI-Powered Reviewer Selection System
"""

import os
import sys
from pathlib import Path

def test_imports():
    """Test if all modules can be imported"""
    print("Testing imports...")
    
    try:
        from src.pdf_parsers import PDFParserManager
        print("✅ PDFParserManager imported successfully")
    except ImportError as e:
        print(f"❌ PDFParserManager import failed: {e}")
        return False
    
    try:
        from src.text_processor import TextProcessor
        print("✅ TextProcessor imported successfully")
    except ImportError as e:
        print(f"❌ TextProcessor import failed: {e}")
        return False
    
    try:
        from src.similarity_methods import SimilarityMethods
        print("✅ SimilarityMethods imported successfully")
    except ImportError as e:
        print(f"❌ SimilarityMethods import failed: {e}")
        return False
    
    try:
        from src.dataset_manager import DatasetManager
        print("✅ DatasetManager imported successfully")
    except ImportError as e:
        print(f"❌ DatasetManager import failed: {e}")
        return False
    
    try:
        from src.ranking_system import RankingSystem
        print("✅ RankingSystem imported successfully")
    except ImportError as e:
        print(f"❌ RankingSystem import failed: {e}")
        return False
    
    try:
        from src.ui_components import UIComponents
        print("✅ UIComponents imported successfully")
    except ImportError as e:
        print(f"❌ UIComponents import failed: {e}")
        return False
    
    return True

def test_dataset_structure():
    """Test if dataset structure is correct"""
    print("\nTesting dataset structure...")
    
    dataset_path = Path("Dataset")
    if not dataset_path.exists():
        print("❌ Dataset folder not found")
        return False
    
    author_dirs = [d for d in dataset_path.iterdir() if d.is_dir()]
    if not author_dirs:
        print("❌ No author directories found in Dataset folder")
        return False
    
    print(f"✅ Found {len(author_dirs)} author directories")
    
    # Check a few author directories for PDF files
    pdf_count = 0
    for author_dir in author_dirs[:5]:  # Check first 5 authors
        pdf_files = list(author_dir.glob("*.pdf")) + list(author_dir.glob("*.PDF"))
        pdf_count += len(pdf_files)
        print(f"  - {author_dir.name}: {len(pdf_files)} PDF files")
    
    print(f"✅ Total PDF files found: {pdf_count}")
    return True

def test_pdf_parsers():
    """Test PDF parsers"""
    print("\nTesting PDF parsers...")
    
    try:
        from src.pdf_parsers import PDFParserManager
        pdf_manager = PDFParserManager()
        
        parsers = pdf_manager.get_available_parsers()
        print(f"✅ Available parsers: {list(parsers.keys())}")
        
        for parser_name, parser_info in parsers.items():
            print(f"  - {parser_name}: {parser_info['accuracy']:.0%} accuracy")
        
        return True
    except Exception as e:
        print(f"❌ PDF parser test failed: {e}")
        return False

def test_similarity_methods():
    """Test similarity methods"""
    print("\nTesting similarity methods...")
    
    try:
        from src.similarity_methods import SimilarityMethods
        similarity_methods = SimilarityMethods()
        
        methods = similarity_methods.get_available_methods()
        print(f"✅ Available methods: {list(methods.keys())}")
        
        for method_name, method_info in methods.items():
            print(f"  - {method_name}: {method_info['accuracy']:.0%} accuracy")
        
        return True
    except Exception as e:
        print(f"❌ Similarity methods test failed: {e}")
        return False

def test_text_processing():
    """Test text processing"""
    print("\nTesting text processing...")
    
    try:
        from src.text_processor import TextProcessor
        processor = TextProcessor()
        
        test_text = "This is a test document about machine learning and artificial intelligence."
        
        # Test text cleaning
        cleaned = processor.clean_text(test_text)
        print(f"✅ Text cleaning: '{test_text}' -> '{cleaned}'")
        
        # Test keyword extraction
        keywords = processor.extract_keywords(test_text, top_n=5)
        print(f"✅ Keyword extraction: {[kw[0] for kw in keywords]}")
        
        # Test statistics
        stats = processor.get_text_statistics(test_text)
        print(f"✅ Text statistics: {len(stats)} metrics calculated")
        
        return True
    except Exception as e:
        print(f"❌ Text processing test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 AI-Powered Reviewer Selection System - Test Suite")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_dataset_structure,
        test_pdf_parsers,
        test_similarity_methods,
        test_text_processing
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test {test.__name__} failed with exception: {e}")
    
    print("\n" + "=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        print("\nTo run the application:")
        print("streamlit run Appliedai.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
