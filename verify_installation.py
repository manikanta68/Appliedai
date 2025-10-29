#!/usr/bin/env python3
"""
Installation verification script
Run this to verify everything is working correctly
"""

import sys
import subprocess

def check_python_version():
    """Check Python version"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} - Compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} - Requires Python 3.8+")
        return False

def check_packages():
    """Check if required packages are installed"""
    print("\n📦 Checking required packages...")
    
    required_packages = [
        'streamlit', 'pandas', 'numpy', 'scikit-learn', 'nltk', 
        'spacy', 'gensim', 'PyPDF2', 'pdfplumber', 'fitz', 
        'plotly', 'matplotlib', 'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'fitz':
                import fitz
            else:
                __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - Missing")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    return True

def test_imports():
    """Test critical imports"""
    print("\n🔍 Testing critical imports...")
    
    try:
        # Test sklearn imports
        from sklearn.metrics.pairwise import cosine_similarity
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import LatentDirichletAllocation, NMF
        print("✅ sklearn imports working")
        
        # Test gensim imports
        from gensim.models import Word2Vec, Doc2Vec
        from gensim.models.doc2vec import TaggedDocument
        print("✅ gensim imports working")
        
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

def test_functionality():
    """Test basic functionality"""
    print("\n⚙️ Testing basic functionality...")
    
    try:
        from src.similarity_methods import SimilarityMethods
        from src.pdf_parsers import PDFParserManager
        
        # Test similarity methods
        similarity_methods = SimilarityMethods()
        methods = similarity_methods.get_available_methods()
        print(f"✅ SimilarityMethods: {len(methods)} methods available")
        
        # Test PDF parsers
        pdf_manager = PDFParserManager()
        parsers = pdf_manager.get_available_parsers()
        print(f"✅ PDFParserManager: {len(parsers)} parsers available")
        
        # Test simple similarity calculation
        test_text = "machine learning artificial intelligence"
        test_docs = ["deep learning neural networks", "computer vision"]
        
        similarities = similarity_methods.calculate_similarity(
            test_text, test_docs, "TF-IDF + Cosine Similarity", top_k=2
        )
        print(f"✅ Similarity calculation: {len(similarities)} results")
        
        return True
        
    except Exception as e:
        print(f"❌ Functionality test failed: {e}")
        return False

def main():
    """Main verification function"""
    print("🔍 AI-Powered Reviewer Selection System - Installation Verification")
    print("=" * 70)
    
    tests = [
        ("Python Version", check_python_version),
        ("Required Packages", check_packages),
        ("Critical Imports", test_imports),
        ("Basic Functionality", test_functionality)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_function in tests:
        try:
            if test_function():
                passed += 1
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
    
    print("\n" + "=" * 70)
    print(f"📊 Verification Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        print("\n🚀 To run the application:")
        print("streamlit run Appliedai.py")
        print("\n📋 Additional commands:")
        print("python test_system.py    # Full system test")
        print("python demo_system.py    # Demo the system")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        print("\n🔧 To fix issues:")
        print("python fix_compatibility.py")
        print("pip install -r requirements.txt --force-reinstall")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
