import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any
import pickle
import json
from collections import defaultdict
import streamlit as st
from src.pdf_parsers import PDFParserManager
from src.text_processor import TextProcessor

class DatasetManager:
    """
    Manages the dataset of authors and their publications
    """
    
    def __init__(self, dataset_path: str = "Dataset"):
        self.dataset_path = Path(dataset_path)
        self.authors_data = {}
        self.processed_data = None
        self.pdf_manager = PDFParserManager()
        self.text_processor = TextProcessor()
        
        # Cache file for processed data
        self.cache_file = "processed_dataset_cache.pkl"
        
    def load_dataset(self, force_reload: bool = False) -> Dict:
        """
        Load and process the dataset
        
        Args:
            force_reload: Force reload even if cache exists
            
        Returns:
            Dictionary containing processed author data
        """
        # Check if cache exists and is valid
        if not force_reload and os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'rb') as f:
                    self.processed_data = pickle.load(f)
                st.success(f"Loaded cached dataset with {len(self.processed_data)} authors")
                return self.processed_data
            except:
                st.warning("Cache file corrupted, reprocessing dataset...")
        
        # Process dataset
        st.info("Processing dataset... This may take a few minutes.")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        self.processed_data = {}
        author_dirs = [d for d in self.dataset_path.iterdir() if d.is_dir()]
        total_authors = len(author_dirs)
        
        for i, author_dir in enumerate(author_dirs):
            author_name = author_dir.name
            status_text.text(f"Processing {author_name}...")
            
            try:
                author_data = self._process_author_directory(author_dir)
                if author_data:
                    self.processed_data[author_name] = author_data
            except Exception as e:
                st.warning(f"Error processing {author_name}: {str(e)}")
            
            progress_bar.progress((i + 1) / total_authors)
        
        # Save to cache
        try:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.processed_data, f)
            st.success("Dataset processed and cached successfully!")
        except Exception as e:
            st.warning(f"Could not save cache: {str(e)}")
        
        status_text.text("Dataset processing complete!")
        progress_bar.empty()
        status_text.empty()
        
        return self.processed_data
    
    def _process_author_directory(self, author_dir: Path) -> Dict:
        """Process a single author's directory"""
        author_name = author_dir.name
        pdf_files = list(author_dir.glob("*.pdf")) + list(author_dir.glob("*.PDF"))
        
        if not pdf_files:
            return None
        
        author_data = {
            "name": author_name,
            "publications": [],
            "total_publications": len(pdf_files),
            "research_areas": set(),
            "keywords": [],
            "text_content": "",
            "publication_years": [],
            "collaborations": set(),
            "institutions": set(),
            "citations_estimate": 0,
            "h_index_estimate": 0
        }
        
        # Process each publication
        for pdf_file in pdf_files:
            try:
                pub_data = self._process_publication(pdf_file, author_name)
                if pub_data:
                    author_data["publications"].append(pub_data)
                    
                    # Aggregate data
                    author_data["research_areas"].update(pub_data.get("research_areas", []))
                    author_data["keywords"].extend(pub_data.get("keywords", []))
                    author_data["text_content"] += " " + pub_data.get("text", "")
                    
                    if pub_data.get("year"):
                        author_data["publication_years"].append(pub_data["year"])
                    
                    if pub_data.get("collaborators"):
                        author_data["collaborations"].update(pub_data["collaborators"])
                    
                    if pub_data.get("institution"):
                        author_data["institutions"].add(pub_data["institution"])
                    
                    # Estimate citations (simplified)
                    author_data["citations_estimate"] += pub_data.get("citation_estimate", 0)
                    
            except Exception as e:
                st.warning(f"Error processing {pdf_file.name}: {str(e)}")
        
        # Post-process aggregated data
        author_data["research_areas"] = list(author_data["research_areas"])
        author_data["collaborations"] = list(author_data["collaborations"])
        author_data["institutions"] = list(author_data["institutions"])
        
        # Calculate top keywords
        keyword_counts = defaultdict(int)
        for keyword in author_data["keywords"]:
            keyword_counts[keyword] += 1
        author_data["top_keywords"] = sorted(keyword_counts.items(), 
                                           key=lambda x: x[1], reverse=True)[:20]
        
        # Estimate h-index (simplified)
        author_data["h_index_estimate"] = self._estimate_h_index(author_data["publications"])
        
        return author_data
    
    def _process_publication(self, pdf_file: Path, author_name: str) -> Dict:
        """Process a single publication PDF"""
        try:
            # Extract text using PyMuPDF (most reliable)
            text, metadata = self.pdf_manager.parse_pdf(str(pdf_file), "PyMuPDF (fitz)")
            
            if not text.strip():
                return None
            
            # Clean and process text
            cleaned_text = self.text_processor.clean_text(text)
            
            # Extract features
            keywords = self.text_processor.extract_keywords(cleaned_text, top_n=20)
            research_areas = self.text_processor.extract_research_areas(cleaned_text)
            entities = self.text_processor.extract_named_entities(cleaned_text)
            stats = self.text_processor.get_text_statistics(cleaned_text)
            
            # Extract publication info
            publication_data = {
                "filename": pdf_file.name,
                "title": self._extract_title(text, pdf_file.name),
                "text": cleaned_text,
                "keywords": [kw[0] for kw in keywords],
                "keyword_scores": dict(keywords),
                "research_areas": research_areas,
                "entities": entities,
                "stats": stats,
                "year": self._extract_year(text, metadata),
                "authors": self._extract_authors(text),
                "collaborators": self._extract_collaborators(text, author_name),
                "institution": self._extract_institution(text),
                "abstract": self._extract_abstract(text),
                "citation_estimate": self._estimate_citations(text, stats),
                "metadata": metadata
            }
            
            return publication_data
            
        except Exception as e:
            st.warning(f"Error processing {pdf_file.name}: {str(e)}")
            return None
    
    def _extract_title(self, text: str, filename: str) -> str:
        """Extract title from text or filename"""
        lines = text.split('\n')
        for line in lines[:10]:  # Check first 10 lines
            line = line.strip()
            if len(line) > 10 and len(line) < 200:  # Reasonable title length
                return line
        
        # Fallback to filename
        return filename.replace('.pdf', '').replace('.PDF', '')
    
    def _extract_year(self, text: str, metadata: Dict) -> int:
        """Extract publication year"""
        # Check metadata first
        if metadata.get("creation_date"):
            try:
                year = int(metadata["creation_date"][:4])
                if 1900 <= year <= 2024:
                    return year
            except:
                pass
        
        # Search in text
        import re
        year_pattern = r'\b(19|20)\d{2}\b'
        years = re.findall(year_pattern, text)
        
        if years:
            # Return the most recent year found
            return max([int(year) for year in years])
        
        return 2020  # Default year
    
    def _extract_authors(self, text: str) -> List[str]:
        """Extract author names from text"""
        # Simple heuristic - look for patterns like "Author1, Author2, and Author3"
        import re
        
        # Look for common author patterns
        patterns = [
            r'([A-Z][a-z]+ [A-Z][a-z]+(?:, [A-Z][a-z]+ [A-Z][a-z]+)*)',
            r'([A-Z]\. [A-Z][a-z]+(?:, [A-Z]\. [A-Z][a-z]+)*)'
        ]
        
        authors = []
        for pattern in patterns:
            matches = re.findall(pattern, text[:2000])  # Search first 2000 chars
            for match in matches:
                if len(match) > 5:  # Reasonable author name length
                    authors.append(match.strip())
        
        return authors[:10]  # Limit to 10 authors
    
    def _extract_collaborators(self, text: str, main_author: str) -> List[str]:
        """Extract collaborator names"""
        authors = self._extract_authors(text)
        collaborators = [author for author in authors if author != main_author]
        return collaborators
    
    def _extract_institution(self, text: str) -> str:
        """Extract institution name"""
        # Look for common institution keywords
        institution_keywords = [
            'university', 'college', 'institute', 'laboratory', 'center', 'centre',
            'department', 'school', 'faculty', 'research', 'academy'
        ]
        
        lines = text.split('\n')
        for line in lines[:20]:  # Check first 20 lines
            line = line.lower()
            for keyword in institution_keywords:
                if keyword in line:
                    return line.strip()
        
        return "Unknown Institution"
    
    def _extract_abstract(self, text: str) -> str:
        """Extract abstract from text"""
        # Look for abstract section
        abstract_keywords = ['abstract', 'summary', 'overview']
        
        lines = text.split('\n')
        abstract_start = -1
        
        for i, line in enumerate(lines):
            line_lower = line.lower().strip()
            if any(keyword in line_lower for keyword in abstract_keywords):
                abstract_start = i
                break
        
        if abstract_start >= 0:
            # Extract next few lines as abstract
            abstract_lines = lines[abstract_start:abstract_start + 10]
            abstract = ' '.join(abstract_lines)
            return abstract[:500]  # Limit length
        
        return ""
    
    def _estimate_citations(self, text: str, stats: Dict) -> int:
        """Estimate citation count based on text features"""
        # Simple heuristic based on text length and complexity
        word_count = stats.get("total_words", 0)
        readability = stats.get("readability_score", 0)
        
        # Base citation estimate
        base_citations = min(word_count // 100, 50)  # Max 50 citations
        
        # Adjust based on readability (more complex = more citations)
        if readability > 0:
            complexity_factor = max(0.5, min(2.0, (100 - readability) / 50))
            base_citations = int(base_citations * complexity_factor)
        
        return max(1, base_citations)
    
    def _estimate_h_index(self, publications: List[Dict]) -> int:
        """Estimate h-index based on publication citations"""
        citations = [pub.get("citation_estimate", 0) for pub in publications]
        citations.sort(reverse=True)
        
        h_index = 0
        for i, citation_count in enumerate(citations):
            if citation_count >= i + 1:
                h_index = i + 1
            else:
                break
        
        return h_index
    
    def get_author_list(self) -> List[str]:
        """Get list of all author names"""
        if not self.processed_data:
            self.load_dataset()
        return list(self.processed_data.keys())
    
    def get_author_data(self, author_name: str) -> Dict:
        """Get data for a specific author"""
        if not self.processed_data:
            self.load_dataset()
        return self.processed_data.get(author_name, {})
    
    def search_authors_by_keywords(self, keywords: List[str], top_k: int = 10) -> List[Tuple[str, float]]:
        """Search authors by keywords"""
        if not self.processed_data:
            self.load_dataset()
        
        keyword_scores = []
        keywords_lower = [kw.lower() for kw in keywords]
        
        for author_name, author_data in self.processed_data.items():
            score = 0
            author_keywords = [kw.lower() for kw in author_data.get("keywords", [])]
            
            for query_kw in keywords_lower:
                for author_kw in author_keywords:
                    if query_kw in author_kw or author_kw in query_kw:
                        score += 1
            
            if score > 0:
                keyword_scores.append((author_name, score))
        
        # Sort by score and return top_k
        keyword_scores.sort(key=lambda x: x[1], reverse=True)
        return keyword_scores[:top_k]
    
    def get_dataset_statistics(self) -> Dict:
        """Get overall dataset statistics"""
        if not self.processed_data:
            self.load_dataset()
        
        total_authors = len(self.processed_data)
        total_publications = sum(author_data.get("total_publications", 0) 
                               for author_data in self.processed_data.values())
        
        all_research_areas = set()
        all_institutions = set()
        
        for author_data in self.processed_data.values():
            all_research_areas.update(author_data.get("research_areas", []))
            all_institutions.update(author_data.get("institutions", []))
        
        return {
            "total_authors": total_authors,
            "total_publications": total_publications,
            "unique_research_areas": len(all_research_areas),
            "unique_institutions": len(all_institutions),
            "avg_publications_per_author": total_publications / total_authors if total_authors > 0 else 0
        }
