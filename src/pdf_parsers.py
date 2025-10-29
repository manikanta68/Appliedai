import os
import PyPDF2
import pdfplumber
import fitz  # PyMuPDF
from tika import parser as tika_parser
import streamlit as st
from typing import Dict, List, Tuple
import time

class PDFParserManager:
    """
    Manages different PDF parsing methods with accuracy scores
    """
    
    def __init__(self):
        self.parsers = {
            "PyPDF2": {
                "accuracy": 0.75,
                "description": "Fast and lightweight, good for simple text extraction",
                "method": self._parse_pypdf2
            },
            "pdfplumber": {
                "accuracy": 0.85,
                "description": "Excellent for tables and structured content",
                "method": self._parse_pdfplumber
            },
            "PyMuPDF (fitz)": {
                "accuracy": 0.90,
                "description": "High accuracy with good formatting preservation",
                "method": self._parse_pymupdf
            },
            "Apache Tika": {
                "accuracy": 0.88,
                "description": "Robust parsing with metadata extraction",
                "method": self._parse_tika
            }
        }
    
    def get_available_parsers(self) -> Dict:
        """Return available parsers with their accuracy scores"""
        return self.parsers
    
    def parse_pdf(self, file_path: str, parser_name: str) -> Tuple[str, Dict]:
        """
        Parse PDF using specified parser
        
        Args:
            file_path: Path to PDF file
            parser_name: Name of parser to use
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        if parser_name not in self.parsers:
            raise ValueError(f"Parser '{parser_name}' not available")
        
        try:
            start_time = time.time()
            text, metadata = self.parsers[parser_name]["method"](file_path)
            processing_time = time.time() - start_time
            
            metadata.update({
                "parser_used": parser_name,
                "processing_time": processing_time,
                "text_length": len(text),
                "word_count": len(text.split())
            })
            
            return text, metadata
            
        except Exception as e:
            st.error(f"Error parsing PDF with {parser_name}: {str(e)}")
            return "", {"error": str(e), "parser_used": parser_name}
    
    def _parse_pypdf2(self, file_path: str) -> Tuple[str, Dict]:
        """Parse PDF using PyPDF2"""
        text = ""
        metadata = {}
        
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            metadata = {
                "pages": len(pdf_reader.pages),
                "title": pdf_reader.metadata.get("/Title", "") if pdf_reader.metadata else "",
                "author": pdf_reader.metadata.get("/Author", "") if pdf_reader.metadata else "",
                "subject": pdf_reader.metadata.get("/Subject", "") if pdf_reader.metadata else ""
            }
            
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        
        return text.strip(), metadata
    
    def _parse_pdfplumber(self, file_path: str) -> Tuple[str, Dict]:
        """Parse PDF using pdfplumber"""
        text = ""
        metadata = {"tables_found": 0, "pages": 0}
        
        with pdfplumber.open(file_path) as pdf:
            metadata["pages"] = len(pdf.pages)
            
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
                
                # Extract tables
                tables = page.extract_tables()
                metadata["tables_found"] += len(tables)
                
                # Add table content to text
                for table in tables:
                    for row in table:
                        text += " ".join([cell for cell in row if cell]) + "\n"
        
        return text.strip(), metadata
    
    def _parse_pymupdf(self, file_path: str) -> Tuple[str, Dict]:
        """Parse PDF using PyMuPDF"""
        text = ""
        metadata = {}
        
        doc = fitz.open(file_path)
        metadata = {
            "pages": doc.page_count,
            "title": doc.metadata.get("title", ""),
            "author": doc.metadata.get("author", ""),
            "subject": doc.metadata.get("subject", ""),
            "creator": doc.metadata.get("creator", "")
        }
        
        for page_num in range(doc.page_count):
            page = doc[page_num]
            text += page.get_text() + "\n"
        
        doc.close()
        return text.strip(), metadata
    
    def _parse_tika(self, file_path: str) -> Tuple[str, Dict]:
        """Parse PDF using Apache Tika"""
        try:
            parsed = tika_parser.from_file(file_path)
            text = parsed.get("content", "")
            metadata = parsed.get("metadata", {})
            
            # Clean up metadata
            clean_metadata = {
                "title": metadata.get("title", ""),
                "author": metadata.get("Author", ""),
                "subject": metadata.get("subject", ""),
                "creator": metadata.get("Creator", ""),
                "pages": metadata.get("xmpTPg:NPages", 0),
                "creation_date": metadata.get("Creation-Date", ""),
                "modification_date": metadata.get("Last-Modified", "")
            }
            
            return text.strip(), clean_metadata
            
        except Exception as e:
            # Fallback to PyMuPDF if Tika fails
            return self._parse_pymupdf(file_path)
    
    def compare_parsers(self, file_path: str) -> Dict:
        """
        Compare all parsers on the same file and return results
        """
        results = {}
        
        for parser_name in self.parsers.keys():
            try:
                text, metadata = self.parse_pdf(file_path, parser_name)
                results[parser_name] = {
                    "text_length": len(text),
                    "word_count": len(text.split()),
                    "processing_time": metadata.get("processing_time", 0),
                    "pages": metadata.get("pages", 0),
                    "success": True,
                    "preview": text[:200] + "..." if len(text) > 200 else text
                }
            except Exception as e:
                results[parser_name] = {
                    "success": False,
                    "error": str(e)
                }
        
        return results
