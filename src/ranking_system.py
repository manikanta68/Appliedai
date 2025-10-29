import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from collections import defaultdict
import streamlit as st
from src.similarity_methods import SimilarityMethods
from src.dataset_manager import DatasetManager

class RankingSystem:
    """
    Implements comprehensive ranking system for reviewer selection
    """
    
    def __init__(self):
        self.similarity_methods = SimilarityMethods()
        self.weights = {
            "content_similarity": 0.4,
            "publication_history": 0.2,
            "citation_metrics": 0.15,
            "research_interests": 0.15,
            "collaborations": 0.05,
            "institutional_affiliation": 0.05
        }
    
    def rank_reviewers(self, query_text: str, dataset_manager: DatasetManager,
                      similarity_method: str, top_k: int = 10,
                      custom_weights: Dict = None) -> List[Dict]:
        """
        Rank potential reviewers based on multiple criteria
        
        Args:
            query_text: Input paper text
            dataset_manager: Dataset manager instance
            similarity_method: Similarity method to use
            top_k: Number of top reviewers to return
            custom_weights: Custom weight configuration
            
        Returns:
            List of ranked reviewer dictionaries
        """
        if custom_weights:
            self.weights.update(custom_weights)
        
        # Get all authors from dataset
        authors_data = dataset_manager.processed_data
        if not authors_data:
            authors_data = dataset_manager.load_dataset()
        
        # Prepare documents for similarity calculation
        author_documents = []
        author_names = []
        
        for author_name, author_data in authors_data.items():
            # Combine all publications text for this author
            combined_text = author_data.get("text_content", "")
            if combined_text.strip():
                author_documents.append(combined_text)
                author_names.append(author_name)
        
        if not author_documents:
            st.error("No documents found in dataset")
            return []
        
        # Calculate content similarity
        try:
            similarity_scores = self.similarity_methods.calculate_similarity(
                query_text, author_documents, similarity_method, len(author_names)
            )
        except Exception as e:
            st.error(f"Error calculating similarity: {str(e)}")
            return []
        
        # Calculate comprehensive scores
        ranked_reviewers = []
        
        for doc_idx, similarity_score in similarity_scores:
            author_name = author_names[doc_idx]
            author_data = authors_data[author_name]
            
            # Calculate individual component scores
            scores = self._calculate_component_scores(
                query_text, author_data, similarity_score
            )
            
            # Calculate weighted final score
            final_score = self._calculate_weighted_score(scores)
            
            reviewer_info = {
                "author_name": author_name,
                "final_score": final_score,
                "similarity_score": similarity_score,
                "component_scores": scores,
                "author_data": author_data,
                "recommendation_reason": self._generate_recommendation_reason(scores)
            }
            
            ranked_reviewers.append(reviewer_info)
        
        # Sort by final score and return top_k
        ranked_reviewers.sort(key=lambda x: x["final_score"], reverse=True)
        return ranked_reviewers[:top_k]
    
    def _calculate_component_scores(self, query_text: str, author_data: Dict, 
                                  similarity_score: float) -> Dict[str, float]:
        """Calculate individual component scores"""
        scores = {}
        
        # Content similarity (already calculated)
        scores["content_similarity"] = similarity_score
        
        # Publication history score
        scores["publication_history"] = self._calculate_publication_score(author_data)
        
        # Citation metrics score
        scores["citation_metrics"] = self._calculate_citation_score(author_data)
        
        # Research interests score
        scores["research_interests"] = self._calculate_research_interests_score(
            query_text, author_data
        )
        
        # Collaborations score
        scores["collaborations"] = self._calculate_collaboration_score(author_data)
        
        # Institutional affiliation score
        scores["institutional_affiliation"] = self._calculate_institutional_score(author_data)
        
        return scores
    
    def _calculate_publication_score(self, author_data: Dict) -> float:
        """Calculate publication history score"""
        total_pubs = author_data.get("total_publications", 0)
        h_index = author_data.get("h_index_estimate", 0)
        
        # Normalize publication count (0-1 scale)
        pub_score = min(total_pubs / 50, 1.0)  # Max score at 50 publications
        
        # Normalize h-index (0-1 scale)
        h_score = min(h_index / 20, 1.0)  # Max score at h-index 20
        
        # Combined score
        return (pub_score * 0.6 + h_score * 0.4)
    
    def _calculate_citation_score(self, author_data: Dict) -> float:
        """Calculate citation metrics score"""
        total_citations = author_data.get("citations_estimate", 0)
        h_index = author_data.get("h_index_estimate", 0)
        
        # Normalize citation count
        citation_score = min(total_citations / 1000, 1.0)  # Max at 1000 citations
        
        # Normalize h-index
        h_score = min(h_index / 20, 1.0)  # Max at h-index 20
        
        return (citation_score * 0.7 + h_score * 0.3)
    
    def _calculate_research_interests_score(self, query_text: str, author_data: Dict) -> float:
        """Calculate research interests overlap score"""
        query_areas = self._extract_research_areas_from_text(query_text)
        author_areas = author_data.get("research_areas", [])
        
        if not query_areas or not author_areas:
            return 0.0
        
        # Calculate overlap
        query_areas_lower = [area.lower() for area in query_areas]
        author_areas_lower = [area.lower() for area in author_areas]
        
        overlap_count = 0
        for query_area in query_areas_lower:
            for author_area in author_areas_lower:
                if query_area in author_area or author_area in query_area:
                    overlap_count += 1
                    break
        
        return min(overlap_count / len(query_areas), 1.0)
    
    def _calculate_collaboration_score(self, author_data: Dict) -> float:
        """Calculate collaboration network score"""
        collaborations = author_data.get("collaborations", [])
        institutions = author_data.get("institutions", [])
        
        # Score based on number of unique collaborators
        collaboration_score = min(len(collaborations) / 20, 1.0)  # Max at 20 collaborators
        
        # Score based on institutional diversity
        institutional_score = min(len(institutions) / 5, 1.0)  # Max at 5 institutions
        
        return (collaboration_score * 0.6 + institutional_score * 0.4)
    
    def _calculate_institutional_score(self, author_data: Dict) -> float:
        """Calculate institutional affiliation score"""
        institutions = author_data.get("institutions", [])
        
        if not institutions:
            return 0.0
        
        # Score based on institutional prestige (simplified)
        prestige_keywords = [
            'university', 'institute', 'research', 'national', 'international',
            'center', 'centre', 'laboratory', 'academy'
        ]
        
        score = 0
        for institution in institutions:
            institution_lower = institution.lower()
            for keyword in prestige_keywords:
                if keyword in institution_lower:
                    score += 0.1
        
        return min(score, 1.0)
    
    def _calculate_weighted_score(self, scores: Dict[str, float]) -> float:
        """Calculate weighted final score"""
        final_score = 0
        total_weight = 0
        
        for component, score in scores.items():
            weight = self.weights.get(component, 0)
            final_score += weight * score
            total_weight += weight
        
        return final_score / total_weight if total_weight > 0 else 0
    
    def _extract_research_areas_from_text(self, text: str) -> List[str]:
        """Extract research areas from query text"""
        research_keywords = [
            'machine learning', 'artificial intelligence', 'deep learning',
            'neural networks', 'computer vision', 'natural language processing',
            'data mining', 'big data', 'cloud computing', 'cybersecurity',
            'blockchain', 'internet of things', 'robotics', 'bioinformatics',
            'medical imaging', 'drug discovery', 'genomics', 'proteomics',
            'renewable energy', 'solar energy', 'wind energy', 'battery',
            'nanotechnology', 'materials science', 'chemistry', 'physics',
            'mathematics', 'statistics', 'optimization', 'algorithms',
            'clustering', 'classification', 'regression', 'clustering techniques',
            'cardioprotection', 'ischemia', 'synthesis', 'nanocomposite',
            'oxygen', 'mannan', 'ros-regulated', 'maternal', 'fetal',
            'hydroxychloroquine', 'moisture barrier', 'myelin-specific',
            'fibroblast', 'thrombospondin', 'diabetic myocardium'
        ]
        
        text_lower = text.lower()
        found_areas = []
        
        for area in research_keywords:
            if area in text_lower:
                found_areas.append(area)
        
        return found_areas
    
    def _generate_recommendation_reason(self, scores: Dict[str, float]) -> str:
        """Generate human-readable recommendation reason"""
        reasons = []
        
        if scores.get("content_similarity", 0) > 0.7:
            reasons.append("High content similarity")
        elif scores.get("content_similarity", 0) > 0.5:
            reasons.append("Good content similarity")
        
        if scores.get("publication_history", 0) > 0.7:
            reasons.append("Strong publication record")
        
        if scores.get("citation_metrics", 0) > 0.7:
            reasons.append("High citation impact")
        
        if scores.get("research_interests", 0) > 0.5:
            reasons.append("Matching research interests")
        
        if scores.get("collaborations", 0) > 0.5:
            reasons.append("Active collaboration network")
        
        if not reasons:
            reasons.append("General expertise match")
        
        return "; ".join(reasons)
    
    def get_ranking_explanation(self, reviewer_info: Dict) -> str:
        """Get detailed explanation of ranking"""
        scores = reviewer_info.get("component_scores", {})
        
        explanation = f"""
        **Ranking Breakdown for {reviewer_info['author_name']}:**
        
        - **Content Similarity**: {scores.get('content_similarity', 0):.3f} (Weight: {self.weights['content_similarity']})
        - **Publication History**: {scores.get('publication_history', 0):.3f} (Weight: {self.weights['publication_history']})
        - **Citation Metrics**: {scores.get('citation_metrics', 0):.3f} (Weight: {self.weights['citation_metrics']})
        - **Research Interests**: {scores.get('research_interests', 0):.3f} (Weight: {self.weights['research_interests']})
        - **Collaborations**: {scores.get('collaborations', 0):.3f} (Weight: {self.weights['collaborations']})
        - **Institutional Affiliation**: {scores.get('institutional_affiliation', 0):.3f} (Weight: {self.weights['institutional_affiliation']})
        
        **Final Score**: {reviewer_info['final_score']:.3f}
        **Recommendation**: {reviewer_info['recommendation_reason']}
        """
        
        return explanation
    
    def update_weights(self, new_weights: Dict[str, float]):
        """Update ranking weights"""
        self.weights.update(new_weights)
        
        # Normalize weights to sum to 1
        total_weight = sum(self.weights.values())
        if total_weight > 0:
            for key in self.weights:
                self.weights[key] /= total_weight
    
    def get_default_weights(self) -> Dict[str, float]:
        """Get default weight configuration"""
        return self.weights.copy()
    
    def analyze_reviewer_diversity(self, ranked_reviewers: List[Dict]) -> Dict:
        """Analyze diversity of recommended reviewers"""
        if not ranked_reviewers:
            return {}
        
        institutions = set()
        research_areas = set()
        collaboration_networks = set()
        
        for reviewer in ranked_reviewers:
            author_data = reviewer.get("author_data", {})
            
            institutions.update(author_data.get("institutions", []))
            research_areas.update(author_data.get("research_areas", []))
            collaboration_networks.update(author_data.get("collaborations", []))
        
        return {
            "institutional_diversity": len(institutions),
            "research_area_diversity": len(research_areas),
            "collaboration_diversity": len(collaboration_networks),
            "unique_institutions": list(institutions),
            "unique_research_areas": list(research_areas)
        }
