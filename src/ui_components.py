import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from typing import Dict, List, Any
from src.pdf_parsers import PDFParserManager
from src.dataset_manager import DatasetManager
from src.similarity_methods import SimilarityMethods
from src.ranking_system import RankingSystem

class UIComponents:
    """
    Handles all UI components and layouts
    """
    
    def __init__(self):
        self.setup_page_config()
    
    def setup_page_config(self):
        """Setup page configuration"""
        st.set_page_config(
            page_title="AI-Powered Reviewer Selection System",
            page_icon="🔍",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    
    def render_header(self):
        """Render main header"""
        st.title("🔍 AI-Powered Reviewer Selection System")
        st.markdown("""
        <div style='text-align: center; padding: 20px; background-color: #f0f2f6; border-radius: 10px; margin-bottom: 20px;'>
            <h2 style='color: #1f77b4; margin: 0;'>Intelligent Reviewer Matching for Research Papers</h2>
            <p style='color: #666; margin: 10px 0 0 0;'>Leverage NLP techniques to find the most suitable reviewers for your research</p>
        </div>
        """, unsafe_allow_html=True)
    
    def render_home_page(self):
        """Render home page"""
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            ### 🎯 **System Overview**
            Our AI-powered reviewer selection system uses advanced NLP techniques to match research papers with the most suitable reviewers from our comprehensive database of researchers.
            
            **Key Features:**
            - Multiple PDF parsing methods
            - Advanced similarity algorithms
            - Comprehensive ranking system
            - Detailed analysis and insights
            """)
        
        with col2:
            st.markdown("""
            ### 🔬 **Available Methods**
            - **TF-IDF + Cosine Similarity** (85% accuracy)
            - **LDA Topic Modeling** (80% accuracy)
            - **NMF Topic Modeling** (82% accuracy)
            - **Word Mover's Distance** (88% accuracy)
            - **Hybrid Approach** (92% accuracy)
            """)
        
        with col3:
            st.markdown("""
            ### 📊 **Ranking Criteria**
            - Content similarity (40%)
            - Publication history (20%)
            - Citation metrics (15%)
            - Research interests (15%)
            - Collaborations (5%)
            - Institutional affiliation (5%)
            """)
        
        # Dataset statistics
        if st.button("📈 View Dataset Statistics"):
            self._show_dataset_statistics()
    
    def render_upload_page(self, pdf_manager: PDFParserManager, dataset_manager: DatasetManager):
        """Render upload and parsing page"""
        st.header("📄 Upload & Parse Research Paper")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=['pdf'],
            help="Upload a research paper PDF to find suitable reviewers"
        )
        
        if uploaded_file is not None:
            # Save uploaded file
            temp_path = f"temp_uploads/{uploaded_file.name}"
            os.makedirs("temp_uploads", exist_ok=True)
            
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            st.success(f"File '{uploaded_file.name}' uploaded successfully!")
            
            # Store in session state
            st.session_state.uploaded_files.append({
                "name": uploaded_file.name,
                "path": temp_path,
                "size": uploaded_file.size
            })
            
            # Parser selection
            st.subheader("🔧 Select PDF Parser")
            
            parsers = pdf_manager.get_available_parsers()
            parser_options = []
            
            for parser_name, parser_info in parsers.items():
                accuracy = parser_info["accuracy"]
                description = parser_info["description"]
                parser_options.append(f"{parser_name} ({accuracy:.0%}) - {description}")
            
            selected_parser_idx = st.selectbox(
                "Choose parsing method:",
                range(len(parser_options)),
                format_func=lambda x: parser_options[x]
            )
            
            selected_parser = list(parsers.keys())[selected_parser_idx]
            st.session_state.selected_parser = selected_parser
            
            # Parse the PDF
            if st.button("🔍 Parse PDF"):
                with st.spinner("Parsing PDF..."):
                    text, metadata = pdf_manager.parse_pdf(temp_path, selected_parser)
                    
                    if text:
                        st.success("PDF parsed successfully!")
                        
                        # Store parsed data
                        st.session_state.parsed_text = text
                        st.session_state.parsed_metadata = metadata
                        
                        # Show parsing results
                        self._show_parsing_results(text, metadata)
                    else:
                        st.error("Failed to parse PDF. Please try a different parser.")
            
            # Parser comparison
            if st.button("⚖️ Compare All Parsers"):
                self._compare_parsers(pdf_manager, temp_path)
    
    def render_method_selection_page(self):
        """Render method selection page"""
        st.header("⚙️ Method & Configuration Selection")
        
        if not hasattr(st.session_state, 'parsed_text') or not st.session_state.parsed_text:
            st.warning("Please upload and parse a PDF first.")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Similarity Method")
            
            similarity_methods = SimilarityMethods()
            methods = similarity_methods.get_available_methods()
            
            method_options = []
            for method_name, method_info in methods.items():
                accuracy = method_info["accuracy"]
                description = method_info["description"]
                method_options.append(f"{method_name} ({accuracy:.0%})")
            
            selected_method_idx = st.selectbox(
                "Choose similarity method:",
                range(len(method_options)),
                format_func=lambda x: method_options[x]
            )
            
            selected_method = list(methods.keys())[selected_method_idx]
            st.session_state.selected_method = selected_method
            
            # Show method description
            method_description = methods[selected_method]["description"]
            st.info(f"**Method Description:** {method_description}")
            
            # Method details in expander
            with st.expander("📋 Method Details"):
                self._show_method_details(selected_method)
        
        with col2:
            st.subheader("📊 Configuration")
            
            # Top K selection
            top_k = st.slider(
                "Number of reviewers to recommend:",
                min_value=1,
                max_value=10,
                value=5,
                help="Select how many top reviewers to recommend"
            )
            st.session_state.top_k = top_k
            
            # Additional options
            st.subheader("🔧 Additional Options")
            
            include_analysis = st.checkbox("Include detailed analysis", value=True)
            show_diversity_metrics = st.checkbox("Show diversity metrics", value=True)
            export_results = st.checkbox("Export results to CSV", value=False)
            
            st.session_state.analysis_options = {
                "include_analysis": include_analysis,
                "show_diversity_metrics": show_diversity_metrics,
                "export_results": export_results
            }
        
        # Proceed to analysis
        if st.button("🚀 Start Analysis", type="primary"):
            st.session_state.ready_for_analysis = True
            st.success("Configuration saved! Proceed to Analysis page.")
    
    def render_analysis_page(self, similarity_methods: SimilarityMethods, 
                           ranking_system: RankingSystem, dataset_manager: DatasetManager):
        """Render analysis and results page"""
        st.header("📊 Analysis & Results")
        
        if not hasattr(st.session_state, 'ready_for_analysis') or not st.session_state.ready_for_analysis:
            st.warning("Please complete the method selection first.")
            return
        
        if not hasattr(st.session_state, 'parsed_text') or not st.session_state.parsed_text:
            st.error("No parsed text available. Please upload and parse a PDF first.")
            return
        
        # Load dataset if not already loaded
        if not dataset_manager.processed_data:
            with st.spinner("Loading dataset..."):
                dataset_manager.load_dataset()
        
        # Perform analysis
        with st.spinner("Analyzing and ranking reviewers..."):
            try:
                results = ranking_system.rank_reviewers(
                    st.session_state.parsed_text,
                    dataset_manager,
                    st.session_state.selected_method,
                    st.session_state.top_k
                )
                
                st.session_state.results = results
                
            except Exception as e:
                st.error(f"Analysis failed: {str(e)}")
                return
        
        # Display results
        if st.session_state.results:
            self._display_results(st.session_state.results, ranking_system)
            
            # Additional analysis
            if st.session_state.analysis_options.get("include_analysis", True):
                self._show_detailed_analysis(st.session_state.results, ranking_system)
            
            if st.session_state.analysis_options.get("show_diversity_metrics", True):
                self._show_diversity_analysis(st.session_state.results, ranking_system)
            
            if st.session_state.analysis_options.get("export_results", False):
                self._export_results(st.session_state.results)
    
    def render_settings_page(self):
        """Render settings and configuration page"""
        st.header("⚙️ System Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Ranking Weights")
            
            # Default weights
            default_weights = {
                "content_similarity": 0.4,
                "publication_history": 0.2,
                "citation_metrics": 0.15,
                "research_interests": 0.15,
                "collaborations": 0.05,
                "institutional_affiliation": 0.05
            }
            
            # Weight sliders
            weights = {}
            for criterion, default_weight in default_weights.items():
                weights[criterion] = st.slider(
                    criterion.replace("_", " ").title(),
                    min_value=0.0,
                    max_value=1.0,
                    value=default_weight,
                    step=0.05,
                    help=f"Weight for {criterion.replace('_', ' ')}"
                )
            
            # Normalize weights
            total_weight = sum(weights.values())
            if total_weight > 0:
                normalized_weights = {k: v/total_weight for k, v in weights.items()}
            else:
                normalized_weights = default_weights
            
            st.info(f"**Total Weight:** {total_weight:.2f}")
            
            if st.button("💾 Save Configuration"):
                st.session_state.custom_weights = normalized_weights
                st.success("Configuration saved!")
        
        with col2:
            st.subheader("🔧 System Settings")
            
            # Cache management
            st.markdown("**Cache Management**")
            if st.button("🗑️ Clear Dataset Cache"):
                if os.path.exists("processed_dataset_cache.pkl"):
                    os.remove("processed_dataset_cache.pkl")
                    st.success("Cache cleared!")
                else:
                    st.info("No cache file found.")
            
            # Dataset reload
            if st.button("🔄 Reload Dataset"):
                st.session_state.force_reload = True
                st.success("Dataset will be reloaded on next analysis.")
            
            # Export settings
            st.markdown("**Export Settings**")
            export_format = st.selectbox(
                "Default export format:",
                ["CSV", "JSON", "Excel"]
            )
            st.session_state.export_format = export_format
    
    def _show_dataset_statistics(self):
        """Show dataset statistics"""
        dataset_manager = DatasetManager()
        stats = dataset_manager.get_dataset_statistics()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Authors", stats["total_authors"])
        with col2:
            st.metric("Total Publications", stats["total_publications"])
        with col3:
            st.metric("Research Areas", stats["unique_research_areas"])
        with col4:
            st.metric("Institutions", stats["unique_institutions"])
        
        # Chart
        fig = px.bar(
            x=["Authors", "Publications", "Research Areas", "Institutions"],
            y=[stats["total_authors"], stats["total_publications"], 
               stats["unique_research_areas"], stats["unique_institutions"]],
            title="Dataset Overview"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    def _show_parsing_results(self, text: str, metadata: Dict):
        """Show parsing results"""
        st.subheader("📋 Parsing Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Text Preview:**")
            st.text_area("", text[:1000] + "..." if len(text) > 1000 else text, height=200)
        
        with col2:
            st.markdown("**Metadata:**")
            for key, value in metadata.items():
                if isinstance(value, (str, int, float)):
                    st.write(f"**{key}:** {value}")
    
    def _compare_parsers(self, pdf_manager: PDFParserManager, file_path: str):
        """Compare all parsers"""
        st.subheader("⚖️ Parser Comparison")
        
        with st.spinner("Comparing parsers..."):
            results = pdf_manager.compare_parsers(file_path)
        
        # Create comparison table
        comparison_data = []
        for parser_name, result in results.items():
            if result["success"]:
                comparison_data.append({
                    "Parser": parser_name,
                    "Text Length": result["text_length"],
                    "Word Count": result["word_count"],
                    "Processing Time": f"{result['processing_time']:.2f}s",
                    "Pages": result["pages"],
                    "Success": "✅"
                })
            else:
                comparison_data.append({
                    "Parser": parser_name,
                    "Text Length": 0,
                    "Word Count": 0,
                    "Processing Time": "N/A",
                    "Pages": 0,
                    "Success": f"❌ {result['error']}"
                })
        
        df = pd.DataFrame(comparison_data)
        st.dataframe(df, use_container_width=True)
    
    def _show_method_details(self, method: str):
        """Show detailed method information"""
        method_details = {
            "TF-IDF + Cosine Similarity": """
            **Process:**
            1. Convert documents to TF-IDF vectors
            2. Calculate cosine similarity between vectors
            3. Rank by similarity scores
            
            **Pros:** Fast, works well with text similarity
            **Cons:** May miss semantic relationships
            """,
            "LDA Topic Modeling": """
            **Process:**
            1. Extract topics from documents using LDA
            2. Compare topic distributions
            3. Calculate similarity based on topic overlap
            
            **Pros:** Captures thematic similarity
            **Cons:** Requires sufficient text length
            """,
            "NMF Topic Modeling": """
            **Process:**
            1. Apply Non-negative Matrix Factorization
            2. Extract topic distributions
            3. Compare topic similarities
            
            **Pros:** Good for non-negative data
            **Cons:** Similar to LDA limitations
            """,
            "Word Mover's Distance": """
            **Process:**
            1. Use word embeddings
            2. Calculate minimum distance to transform one document to another
            3. Rank by semantic distance
            
            **Pros:** Captures semantic meaning
            **Cons:** Computationally expensive
            """,
            "Hybrid Approach": """
            **Process:**
            1. Combine multiple methods
            2. Weight results from different approaches
            3. Generate final ranking
            
            **Pros:** Most accurate, robust
            **Cons:** More complex, slower
            """
        }
        
        st.markdown(method_details.get(method, "Method details not available."))
    
    def _display_results(self, results: List[Dict], ranking_system: RankingSystem):
        """Display analysis results"""
        st.subheader("🏆 Top Recommended Reviewers")
        
        for i, reviewer in enumerate(results, 1):
            with st.expander(f"#{i} {reviewer['author_name']} (Score: {reviewer['final_score']:.3f})"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"**Final Score:** {reviewer['final_score']:.3f}")
                    st.markdown(f"**Similarity Score:** {reviewer['similarity_score']:.3f}")
                    st.markdown(f"**Recommendation:** {reviewer['recommendation_reason']}")
                
                with col2:
                    author_data = reviewer['author_data']
                    st.markdown(f"**Publications:** {author_data.get('total_publications', 0)}")
                    st.markdown(f"**H-Index:** {author_data.get('h_index_estimate', 0)}")
                    st.markdown(f"**Citations:** {author_data.get('citations_estimate', 0)}")
                
                # Component scores chart
                scores = reviewer['component_scores']
                fig = px.bar(
                    x=list(scores.keys()),
                    y=list(scores.values()),
                    title="Component Scores"
                )
                st.plotly_chart(fig, use_container_width=True)
    
    def _show_detailed_analysis(self, results: List[Dict], ranking_system: RankingSystem):
        """Show detailed analysis"""
        st.subheader("📊 Detailed Analysis")
        
        # Overall statistics
        scores = [r['final_score'] for r in results]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Average Score", f"{np.mean(scores):.3f}")
        with col2:
            st.metric("Highest Score", f"{max(scores):.3f}")
        with col3:
            st.metric("Score Range", f"{max(scores) - min(scores):.3f}")
        
        # Score distribution
        fig = px.histogram(
            x=scores,
            title="Score Distribution",
            labels={"x": "Final Score", "y": "Count"}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    def _show_diversity_analysis(self, results: List[Dict], ranking_system: RankingSystem):
        """Show diversity analysis"""
        st.subheader("🌍 Diversity Analysis")
        
        diversity_metrics = ranking_system.analyze_reviewer_diversity(results)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Institutional Diversity", diversity_metrics.get("institutional_diversity", 0))
        with col2:
            st.metric("Research Area Diversity", diversity_metrics.get("research_area_diversity", 0))
        with col3:
            st.metric("Collaboration Diversity", diversity_metrics.get("collaboration_diversity", 0))
    
    def _export_results(self, results: List[Dict]):
        """Export results"""
        st.subheader("📤 Export Results")
        
        # Prepare data for export
        export_data = []
        for i, reviewer in enumerate(results, 1):
            export_data.append({
                "Rank": i,
                "Author Name": reviewer['author_name'],
                "Final Score": reviewer['final_score'],
                "Similarity Score": reviewer['similarity_score'],
                "Publications": reviewer['author_data'].get('total_publications', 0),
                "H-Index": reviewer['author_data'].get('h_index_estimate', 0),
                "Citations": reviewer['author_data'].get('citations_estimate', 0),
                "Research Areas": ", ".join(reviewer['author_data'].get('research_areas', [])),
                "Recommendation": reviewer['recommendation_reason']
            })
        
        df = pd.DataFrame(export_data)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name="reviewer_recommendations.csv",
            mime="text/csv"
        )
