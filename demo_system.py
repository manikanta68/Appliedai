#!/usr/bin/env python3
"""
Demo script for the AI-Powered Reviewer Selection System
This script demonstrates the core functionality without the Streamlit UI
"""

import os
import sys
from pathlib import Path

def demo_system():
    """Demonstrate the system functionality"""
    print("🔍 AI-Powered Reviewer Selection System - Demo")
    print("=" * 60)
    
    # Import modules
    try:
        from src.pdf_parsers import PDFParserManager
        from src.text_processor import TextProcessor
        from src.similarity_methods import SimilarityMethods
        from src.dataset_manager import DatasetManager
        from src.ranking_system import RankingSystem
        print("✅ All modules imported successfully")
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    
    # Initialize components
    print("\n🔧 Initializing components...")
    pdf_manager = PDFParserManager()
    text_processor = TextProcessor()
    similarity_methods = SimilarityMethods()
    dataset_manager = DatasetManager()
    ranking_system = RankingSystem()
    
    print("✅ Components initialized")
    
    # Show available parsers
    print("\n📄 Available PDF Parsers:")
    parsers = pdf_manager.get_available_parsers()
    for parser_name, parser_info in parsers.items():
        print(f"  - {parser_name}: {parser_info['accuracy']:.0%} accuracy")
    
    # Show available similarity methods
    print("\n🎯 Available Similarity Methods:")
    methods = similarity_methods.get_available_methods()
    for method_name, method_info in methods.items():
        print(f"  - {method_name}: {method_info['accuracy']:.0%} accuracy")
    
    # Test with sample text
    print("\n📝 Testing with sample research paper text...")
    sample_text = """
    Machine Learning Approaches for Medical Image Analysis
    
    Abstract: This paper presents novel machine learning techniques for analyzing medical images,
    particularly focusing on deep learning architectures for disease detection and classification.
    We propose a convolutional neural network approach that achieves state-of-the-art performance
    on various medical imaging datasets including X-rays, MRIs, and CT scans.
    
    Introduction: Medical image analysis has become increasingly important in modern healthcare.
    The application of artificial intelligence and machine learning techniques has revolutionized
    the field, enabling automated diagnosis and treatment planning.
    
    Methodology: Our approach combines deep learning with traditional computer vision techniques.
    We employ transfer learning from pre-trained models and fine-tune them on medical datasets.
    The proposed architecture includes attention mechanisms for improved feature extraction.
    
    Results: Experimental results show significant improvements over existing methods.
    The proposed system achieves 95% accuracy on the test dataset, outperforming previous approaches
    by 8% in terms of classification accuracy.
    
    Conclusion: The results demonstrate the effectiveness of our approach for medical image analysis.
    Future work will focus on extending the method to other medical imaging modalities.
    """
    
    # Process the sample text
    cleaned_text = text_processor.clean_text(sample_text)
    keywords = text_processor.extract_keywords(cleaned_text, top_n=10)
    research_areas = text_processor.extract_research_areas(cleaned_text)
    
    print(f"✅ Text processed: {len(cleaned_text)} characters")
    print(f"✅ Keywords extracted: {[kw[0] for kw in keywords[:5]]}")
    print(f"✅ Research areas found: {research_areas}")
    
    # Test similarity calculation
    print("\n🔍 Testing similarity calculation...")
    
    # Create sample documents for testing
    sample_documents = [
        "Deep learning and neural networks for computer vision applications in medical imaging.",
        "Machine learning algorithms for data mining and pattern recognition in healthcare.",
        "Artificial intelligence approaches for automated diagnosis and treatment planning.",
        "Computer vision techniques for image analysis and feature extraction.",
        "Natural language processing for medical text analysis and information extraction."
    ]
    
    # Test different similarity methods
    test_methods = ["TF-IDF + Cosine Similarity", "Keyword Matching", "Hybrid Approach"]
    
    for method in test_methods:
        try:
            similarities = similarity_methods.calculate_similarity(
                cleaned_text, sample_documents, method, top_k=3
            )
            print(f"✅ {method}: Found {len(similarities)} similar documents")
            for i, (doc_idx, score) in enumerate(similarities):
                print(f"    {i+1}. Document {doc_idx}: {score:.3f}")
        except Exception as e:
            print(f"❌ {method} failed: {e}")
    
    # Test dataset loading (if dataset exists)
    print("\n📚 Testing dataset loading...")
    if Path("Dataset").exists():
        try:
            # Load a small sample of the dataset
            authors_data = dataset_manager.load_dataset()
            if authors_data:
                print(f"✅ Dataset loaded: {len(authors_data)} authors")
                
                # Show sample author data
                sample_authors = list(authors_data.keys())[:3]
                for author in sample_authors:
                    author_data = authors_data[author]
                    print(f"  - {author}: {author_data.get('total_publications', 0)} publications")
                
                # Test ranking system
                print("\n🏆 Testing ranking system...")
                try:
                    ranked_reviewers = ranking_system.rank_reviewers(
                        cleaned_text, dataset_manager, "Hybrid Approach", top_k=3
                    )
                    
                    if ranked_reviewers:
                        print(f"✅ Ranking completed: {len(ranked_reviewers)} reviewers ranked")
                        for i, reviewer in enumerate(ranked_reviewers, 1):
                            print(f"    {i}. {reviewer['author_name']}: {reviewer['final_score']:.3f}")
                    else:
                        print("⚠️  No reviewers ranked (dataset might be empty)")
                        
                except Exception as e:
                    print(f"❌ Ranking system test failed: {e}")
            else:
                print("⚠️  Dataset is empty or could not be loaded")
        except Exception as e:
            print(f"❌ Dataset loading failed: {e}")
    else:
        print("⚠️  Dataset folder not found - skipping dataset tests")
    
    print("\n" + "=" * 60)
    print("🎉 Demo completed successfully!")
    print("\nTo run the full application with UI:")
    print("streamlit run Appliedai.py")
    
    return True

if __name__ == "__main__":
    success = demo_system()
    sys.exit(0 if success else 1)
