import re
import nltk
import spacy
from typing import List, Dict, Tuple
import pandas as pd
from collections import Counter
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.metrics.pairwise import cosine_similarity
from gensim.models import Word2Vec
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
import numpy as np
import streamlit as st

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass

class TextProcessor:
    """
    Handles text preprocessing and feature extraction
    """
    
    def __init__(self):
        self.stop_words = set(nltk.corpus.stopwords.words('english'))
        self.stop_words.update(['et', 'al', 'doi', 'http', 'https', 'www', 'com', 'org'])
        
        # Try to load spaCy model
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            st.warning("spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            self.nlp = None
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess text"""
        if not text:
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep alphanumeric and basic punctuation
        text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)]', ' ', text)
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove DOI patterns
        text = re.sub(r'10\.\d+/[^\s]+', '', text)
        
        return text.strip()
    
    def tokenize_and_lemmatize(self, text: str) -> List[str]:
        """Tokenize and lemmatize text"""
        if self.nlp:
            doc = self.nlp(text)
            tokens = [token.lemma_.lower() for token in doc 
                     if not token.is_stop and not token.is_punct 
                     and len(token.text) > 2 and token.is_alpha]
        else:
            # Fallback to NLTK
            tokens = nltk.word_tokenize(text.lower())
            lemmatizer = nltk.WordNetLemmatizer()
            tokens = [lemmatizer.lemmatize(token) for token in tokens 
                     if token not in self.stop_words and token.isalpha() and len(token) > 2]
        
        return tokens
    
    def extract_keywords(self, text: str, top_n: int = 50) -> List[Tuple[str, float]]:
        """Extract top keywords using TF-IDF"""
        if not text.strip():
            return []
        
        # Clean and tokenize
        tokens = self.tokenize_and_lemmatize(text)
        if not tokens:
            return []
        
        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),
            stop_words='english',
            min_df=1,
            max_df=0.8
        )
        
        try:
            # Fit and transform
            tfidf_matrix = vectorizer.fit_transform([' '.join(tokens)])
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf_matrix.toarray()[0]
            
            # Get top keywords
            keyword_scores = list(zip(feature_names, scores))
            keyword_scores.sort(key=lambda x: x[1], reverse=True)
            
            return keyword_scores[:top_n]
        except:
            return []
    
    def extract_named_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities using spaCy"""
        if not self.nlp or not text.strip():
            return {"PERSON": [], "ORG": [], "GPE": [], "WORK_OF_ART": []}
        
        doc = self.nlp(text)
        entities = {
            "PERSON": [],
            "ORG": [],
            "GPE": [],
            "WORK_OF_ART": []
        }
        
        for ent in doc.ents:
            if ent.label_ in entities:
                entities[ent.label_].append(ent.text.strip())
        
        # Remove duplicates
        for key in entities:
            entities[key] = list(set(entities[key]))
        
        return entities
    
    def extract_research_areas(self, text: str) -> List[str]:
        """Extract potential research areas from text"""
        research_keywords = [
            'machine learning', 'artificial intelligence', 'deep learning',
            'neural networks', 'computer vision', 'natural language processing',
            'data mining', 'big data', 'cloud computing', 'cybersecurity',
            'blockchain', 'internet of things', 'robotics', 'bioinformatics',
            'medical imaging', 'drug discovery', 'genomics', 'proteomics',
            'renewable energy', 'solar energy', 'wind energy', 'battery',
            'nanotechnology', 'materials science', 'chemistry', 'physics',
            'mathematics', 'statistics', 'optimization', 'algorithms'
        ]
        
        text_lower = text.lower()
        found_areas = []
        
        for area in research_keywords:
            if area in text_lower:
                found_areas.append(area)
        
        return found_areas
    
    def get_text_statistics(self, text: str) -> Dict:
        """Get comprehensive text statistics"""
        if not text:
            return {}
        
        tokens = self.tokenize_and_lemmatize(text)
        
        stats = {
            "total_characters": len(text),
            "total_words": len(text.split()),
            "unique_words": len(set(tokens)),
            "avg_word_length": np.mean([len(word) for word in tokens]) if tokens else 0,
            "sentence_count": len(re.split(r'[.!?]+', text)),
            "paragraph_count": len([p for p in text.split('\n\n') if p.strip()]),
            "readability_score": self._calculate_readability(text),
            "vocabulary_diversity": len(set(tokens)) / len(tokens) if tokens else 0
        }
        
        return stats
    
    def _calculate_readability(self, text: str) -> float:
        """Calculate simple readability score"""
        try:
            import textstat
            return textstat.flesch_reading_ease(text)
        except:
            # Simple fallback calculation
            sentences = len(re.split(r'[.!?]+', text))
            words = len(text.split())
            syllables = sum([self._count_syllables(word) for word in text.split()])
            
            if sentences == 0 or words == 0:
                return 0
            
            return 206.835 - 1.015 * (words / sentences) - 84.6 * (syllables / words)
    
    def _count_syllables(self, word: str) -> int:
        """Count syllables in a word"""
        word = word.lower()
        vowels = "aeiouy"
        syllable_count = 0
        prev_was_vowel = False
        
        for char in word:
            if char in vowels:
                if not prev_was_vowel:
                    syllable_count += 1
                prev_was_vowel = True
            else:
                prev_was_vowel = False
        
        if word.endswith('e'):
            syllable_count -= 1
        
        return max(1, syllable_count)
    
    def create_document_vector(self, text: str, method: str = "tfidf") -> np.ndarray:
        """Create document vector representation"""
        if method == "tfidf":
            return self._create_tfidf_vector(text)
        elif method == "word2vec":
            return self._create_word2vec_vector(text)
        else:
            return self._create_tfidf_vector(text)
    
    def _create_tfidf_vector(self, text: str) -> np.ndarray:
        """Create TF-IDF vector"""
        tokens = self.tokenize_and_lemmatize(text)
        if not tokens:
            return np.zeros(1000)  # Default size
        
        vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),
            stop_words='english'
        )
        
        try:
            tfidf_matrix = vectorizer.fit_transform([' '.join(tokens)])
            return tfidf_matrix.toarray()[0]
        except:
            return np.zeros(1000)
    
    def _create_word2vec_vector(self, text: str) -> np.ndarray:
        """Create Word2Vec vector"""
        tokens = self.tokenize_and_lemmatize(text)
        if not tokens:
            return np.zeros(100)
        
        # Simple word2vec implementation
        model = Word2Vec([tokens], vector_size=100, window=5, min_count=1, workers=1)
        
        # Average word vectors
        vectors = []
        for token in tokens:
            if token in model.wv:
                vectors.append(model.wv[token])
        
        if vectors:
            return np.mean(vectors, axis=0)
        else:
            return np.zeros(100)
