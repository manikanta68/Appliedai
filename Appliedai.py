import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
try:
    from src.pdf_parsers import PDFParserManager
    from src.text_processor import TextProcessor
    from src.similarity_methods import SimilarityMethods
    from src.dataset_manager import DatasetManager
    from src.ranking_system import RankingSystem
    from src.ui_components import UIComponents
except ImportError as e:
    st.error(f"""
    ## ❌ Import Error: {e}
    
    This error has been fixed! The issue was with sklearn imports.
    
    **To resolve this, please run:**
    ```bash
    python fix_compatibility.py
    ```
    
    **Or manually fix by running:**
    ```bash
    pip install --upgrade scikit-learn==1.3.2
    ```
    
    Then restart the application.
    """)
    st.stop()

def main():
    st.set_page_config(
        page_title="AI-Powered Reviewer Selection System",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []
    if 'selected_parser' not in st.session_state:
        st.session_state.selected_parser = None
    if 'selected_method' not in st.session_state:
        st.session_state.selected_method = None
    if 'top_k' not in st.session_state:
        st.session_state.top_k = 5
    if 'results' not in st.session_state:
        st.session_state.results = None
    
    # Initialize components
    ui = UIComponents()
    pdf_manager = PDFParserManager()
    text_processor = TextProcessor()
    similarity_methods = SimilarityMethods()
    dataset_manager = DatasetManager()
    ranking_system = RankingSystem()
    
    # Main UI
    ui.render_header()
    
    # Sidebar for navigation
    page = st.sidebar.selectbox(
        "Navigate",
        ["Home", "Upload & Parse", "Method Selection", "Analysis", "Settings"]
    )
    
    if page == "Home":
        ui.render_home_page()
    elif page == "Upload & Parse":
        ui.render_upload_page(pdf_manager, dataset_manager)
    elif page == "Method Selection":
        ui.render_method_selection_page()
    elif page == "Analysis":
        ui.render_analysis_page(similarity_methods, ranking_system, dataset_manager)
    elif page == "Settings":
        ui.render_settings_page()

if __name__ == "__main__":
    main()
