# 📄 LLM Document Processing System

A comprehensive system for processing insurance documents using Large Language Models (LLMs) to extract, analyze, and query information from policy documents, contracts, and claims.

## 🎯 Project Overview

This system is designed to handle natural language queries about insurance claims and automatically retrieve relevant information from policy documents. For example:

**Query:** "46-year-old male, knee surgery in Pune, 3-month-old insurance policy"

**Response:** Structured decision with approval status, amount, and justification based on policy clauses.

## 🏗️ System Architecture

### Phase 1: Document Ingestion & Indexing ✅
- **Document Processing**: PDF and Word document parsing
- **Text Extraction**: Advanced text extraction with table support
- **Text Cleaning**: Normalization and preprocessing
- **Metadata Extraction**: File information and processing stats

### Phase 2: Intelligent Chunking (Next)
- **Semantic Chunking**: Split documents into logical sections
- **Legal Clause Detection**: Identify policy clauses and rules
- **Context Preservation**: Maintain document structure

### Phase 3: Vector Embeddings & Storage (Planned)
- **Embedding Generation**: Convert text chunks to vectors
- **Vector Database**: Store embeddings for similarity search
- **Indexing**: Optimize for fast retrieval

### Phase 4: Query Processing & Retrieval (Planned)
- **Query Parsing**: Extract key information from natural language
- **Semantic Search**: Find relevant document chunks
- **Decision Logic**: Apply policy rules and constraints

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Interactive Web Interface

```bash
streamlit run src/streamlit_app.py
```

This will open a web interface where you can:
- Upload PDF and Word documents
- Process documents with real-time progress tracking
- View processing statistics and document previews
- Download processed text

### 3. Test the Pipeline

```bash
python src/test_ingestion.py
```

This will create sample documents and demonstrate the processing pipeline.

## 📁 Project Structure

```
hackrx/
├── src/
│   ├── __init__.py
│   ├── document_ingestion.py      # Main ingestion pipeline
│   ├── test_ingestion.py          # Test script
│   └── streamlit_app.py           # Web interface
├── sample_documents/              # Test documents
├── logs/                          # Processing logs
├── requirements.txt               # Dependencies
└── README.md                     # This file
```

## 🔧 Core Components

### DocumentIngestionPipeline

The main class that handles document processing:

```python
from src.document_ingestion import DocumentIngestionPipeline

# Initialize pipeline
pipeline = DocumentIngestionPipeline()

# Process a single document
processed_doc = pipeline.process_document("path/to/document.pdf")

# Process all documents in a directory
processed_docs = pipeline.process_directory("path/to/documents/")

# Get processing statistics
stats = pipeline.get_processing_stats()
```

### Features

- **Multi-format Support**: PDF, DOCX, DOC files
- **Advanced Text Extraction**: 
  - PyMuPDF for primary PDF processing
  - pdfplumber for table extraction
  - python-docx for Word documents
- **Text Cleaning**: Normalization, whitespace handling, special character removal
- **Metadata Extraction**: File info, timestamps, processing statistics
- **Batch Processing**: Handle multiple files efficiently
- **Error Handling**: Robust error handling with detailed logging
- **Progress Tracking**: Real-time progress bars and status updates

## 📊 Processing Statistics

The system tracks comprehensive processing statistics:

- **File Count**: Total documents processed
- **Text Length**: Characters extracted from documents
- **Processing Time**: Time taken for each document
- **File Types**: Breakdown by document format
- **Success Rate**: Processing success/failure rates

## 🎮 Interactive Features

### Web Interface (Streamlit)

1. **Document Upload**: Drag-and-drop file upload
2. **Real-time Processing**: Progress bars and status updates
3. **Processing Statistics**: Visual metrics and charts
4. **Document Preview**: View extracted text and metadata
5. **Download Results**: Export processed text

### Command Line Testing

```bash
# Test the pipeline
python src/test_ingestion.py

# Run web interface
streamlit run src/streamlit_app.py
```

## 🔍 Sample Output

### Processed Document Structure

```python
ProcessedDocument(
    text="INSURANCE POLICY DOCUMENT\n\nPolicy Number: POL-2024-001...",
    metadata=DocumentMetadata(
        filename="sample_policy.pdf",
        file_type="pdf",
        file_size=245760,
        page_count=5,
        extracted_text_length=15420,
        processing_time=2.34
    )
)
```

### Processing Statistics

```python
{
    'total_files_processed': 3,
    'total_text_length': 45678,
    'average_text_length': 15226.0,
    'total_processing_time': 7.23,
    'average_processing_time': 2.41,
    'file_types': {'pdf': 2, 'word': 1}
}
```

## 🛠️ Technology Stack

### Core Libraries
- **LangChain**: Document processing orchestration
- **PyMuPDF**: PDF text extraction
- **python-docx**: Word document processing
- **pdfplumber**: Table extraction from PDFs
- **tiktoken**: Token counting and text processing

### Web Interface
- **Streamlit**: Interactive web application
- **Pandas**: Data manipulation and statistics
- **Loguru**: Advanced logging

### Vector Processing (Next Phase)
- **Sentence Transformers**: Text embeddings
- **FAISS**: Vector similarity search
- **Chroma/Pinecone**: Vector database storage

## 🔄 Next Steps

### Phase 2: Intelligent Chunking
- Implement semantic chunking algorithms
- Add legal clause detection
- Create context-aware text splitting

### Phase 3: Vector Embeddings
- Generate embeddings for text chunks
- Set up vector database
- Implement similarity search

### Phase 4: Query Processing
- Natural language query parsing
- Semantic search implementation
- Decision logic and rule application

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License.

## 🆘 Support

For issues and questions:
1. Check the logs in the `logs/` directory
2. Review the test script for examples
3. Open an issue with detailed error information

---

**Built with ❤️ for insurance document processing** 