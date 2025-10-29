#!/usr/bin/env python3
"""
Quick test script to verify the import fix
"""

def test_imports():
    """Test the specific import that was failing"""
    print("🧪 Testing imports...")
    
    try:
        # Test the specific import that was failing
        from sklearn.metrics.pairwise import cosine_similarity
        print("✅ sklearn.metrics.pairwise.cosine_similarity imported successfully")
        
        # Test other sklearn imports
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import LatentDirichletAllocation, NMF
        print("✅ Other sklearn imports working")
        
        # Test our custom modules
        from src.similarity_methods import SimilarityMethods
        print("✅ SimilarityMethods imported successfully")
        
        # Test instantiation
        similarity_methods = SimilarityMethods()
        methods = similarity_methods.get_available_methods()
        print(f"✅ SimilarityMethods instantiated successfully with {len(methods)} methods")
        
        # Test a simple similarity calculation
        test_text = "machine learning artificial intelligence"
        test_docs = ["deep learning neural networks", "computer vision image processing"]
        
        similarities = similarity_methods.calculate_similarity(
            test_text, test_docs, "TF-IDF + Cosine Similarity", top_k=2
        )
        print(f"✅ Similarity calculation working: {len(similarities)} results")
        
        return True
        
    except Exception as e:
        print(f"❌ Import test failed: {e}")
        return False

if __name__ == "__main__":
    success = test_imports()
    if success:
        print("\n🎉 All imports working correctly!")
        print("You can now run: streamlit run Appliedai.py")
    else:
        print("\n❌ Import issues remain. Please run: python fix_compatibility.py")
