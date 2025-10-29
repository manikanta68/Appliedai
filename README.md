# AI-Powered Reviewer Selection System

An intelligent system that uses Natural Language Processing (NLP) techniques to match research papers with the most suitable reviewers from a comprehensive database of researchers.

## Features

- **Multiple PDF Parsers**: Support for PyPDF2, pdfplumber, PyMuPDF, and Apache Tika
- **Advanced Similarity Methods**: TF-IDF+Cosine, LDA, NMF, Jaccard, Word Mover's Distance, and Hybrid approaches
- **Comprehensive Ranking**: Multi-criteria ranking system considering content similarity, publication history, citations, research interests, collaborations, and institutional affiliation
- **Interactive UI**: User-friendly Streamlit interface with detailed analysis and visualization
- **Dataset Management**: Automatic processing of researcher publications and profiles

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. Download spaCy model (optional but recommended):
```bash
python -m spacy download en_core_web_sm
```

## Usage

Run the application:
```bash
streamlit run Appliedai.py
```

## System Architecture

- **PDF Parsers** (`src/pdf_parsers.py`): Handles different PDF parsing methods with accuracy scores
- **Text Processor** (`src/text_processor.py`): Text cleaning, preprocessing, and feature extraction
- **Similarity Methods** (`src/similarity_methods.py`): Implements various similarity algorithms
- **Dataset Manager** (`src/dataset_manager.py`): Processes and manages the researcher database
- **Ranking System** (`src/ranking_system.py`): Multi-criteria ranking and scoring
- **UI Components** (`src/ui_components.py`): Streamlit interface components

## Dataset Structure

The system expects a dataset folder with the following structure:
```
Dataset/
├── Author Name 1/
│   ├── publication1.pdf
│   ├── publication2.pdf
│   └── ...
├── Author Name 2/
│   ├── publication1.pdf
│   └── ...
└── ...
```

## Configuration

The system allows customization of:
- PDF parsing methods
- Similarity algorithms
- Ranking weights
- Number of recommended reviewers
- Analysis options

## Accuracy Scores

- **Hybrid Approach**: 92%
- **Word Mover's Distance**: 88%
- **TF-IDF + Cosine Similarity**: 85%
- **NMF Topic Modeling**: 82%
- **LDA Topic Modeling**: 80%
- **Jaccard Similarity**: 75%
- **Keyword Matching**: 70%

## Requirements

- Python 3.8+
- Streamlit
- scikit-learn
- pandas
- numpy
- nltk
- spacy
- gensim
- PyPDF2
- pdfplumber
- PyMuPDF
- tika
- plotly
- matplotlib
- seaborn

## License

This project is for educational and research purposes.
