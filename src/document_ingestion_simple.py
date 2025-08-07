"""
Simplified Document Ingestion Pipeline
Handles loading, parsing, and preprocessing of documents without complex dependencies
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime

from docx import Document
import pdfplumber
from loguru import logger
from tqdm import tqdm


@dataclass
class DocumentMetadata:
    """Metadata extracted from documents"""
    filename: str
    file_type: str
    file_size: int
    page_count: int
    created_date: Optional[datetime] = None
    modified_date: Optional[datetime] = None
    extracted_text_length: int = 0
    processing_time: float = 0.0


@dataclass
class ProcessedDocument:
    """Processed document with text and metadata"""
    text: str
    metadata: DocumentMetadata
    raw_pages: List[Dict[str, Any]] = None


class SimpleDocumentIngestionPipeline:
    """
    Simplified document ingestion pipeline without PyMuPDF
    """
    
    def __init__(self, supported_formats: List[str] = None):
        """
        Initialize the document ingestion pipeline
        
        Args:
            supported_formats: List of supported file extensions
        """
        self.supported_formats = supported_formats or ['.pdf', '.docx', '.doc', '.txt']
        self.processed_documents = []
        
        # Initialize loggers
        os.makedirs("logs", exist_ok=True)
        logger.add("logs/document_ingestion.log", rotation="10 MB")
        
    def is_supported_format(self, file_path: str) -> bool:
        """Check if file format is supported"""
        return Path(file_path).suffix.lower() in self.supported_formats
    
    def extract_pdf_text(self, file_path: str) -> ProcessedDocument:
        """
        Extract text from PDF using pdfplumber only
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            ProcessedDocument with extracted text and metadata
        """
        logger.info(f"Processing PDF: {file_path}")
        
        # Get file metadata
        file_stat = os.stat(file_path)
        metadata = DocumentMetadata(
            filename=Path(file_path).name,
            file_type='pdf',
            file_size=file_stat.st_size,
            page_count=0,
            created_date=datetime.fromtimestamp(file_stat.st_ctime),
            modified_date=datetime.fromtimestamp(file_stat.st_mtime)
        )
        
        # Extract text using pdfplumber
        pages_text = []
        raw_pages = []
        
        try:
            with pdfplumber.open(file_path) as pdf:
                metadata.page_count = len(pdf.pages)
                
                for page_num in tqdm(range(len(pdf.pages)), desc="Extracting PDF pages"):
                    page = pdf.pages[page_num]
                    
                    # Extract text
                    text = page.extract_text() or ""
                    
                    # Extract tables
                    tables = page.extract_tables()
                    if tables:
                        table_text = "\n".join([
                            " | ".join([str(cell) if cell else "" for cell in row])
                            for table in tables
                            for row in table
                        ])
                        text += f"\n\nTables:\n{table_text}"
                    
                    pages_text.append(text)
                    raw_pages.append({
                        'page_num': page_num,
                        'text': text,
                        'bbox': page.bbox if hasattr(page, 'bbox') else None
                    })
        except Exception as e:
            logger.error(f"Error processing PDF {file_path}: {e}")
            # Return empty document if PDF processing fails
            pages_text = [f"Error processing PDF: {e}"]
            raw_pages = [{'page_num': 0, 'text': pages_text[0], 'bbox': None}]
        
        # Combine all pages
        full_text = "\n\n".join(pages_text)
        metadata.extracted_text_length = len(full_text)
        
        return ProcessedDocument(
            text=full_text,
            metadata=metadata,
            raw_pages=raw_pages
        )
    
    def extract_word_text(self, file_path: str) -> ProcessedDocument:
        """
        Extract text from Word documents
        
        Args:
            file_path: Path to Word file
            
        Returns:
            ProcessedDocument with extracted text and metadata
        """
        logger.info(f"Processing Word document: {file_path}")
        
        # Get file metadata
        file_stat = os.stat(file_path)
        metadata = DocumentMetadata(
            filename=Path(file_path).name,
            file_type='word',
            file_size=file_stat.st_size,
            page_count=0,
            created_date=datetime.fromtimestamp(file_stat.st_ctime),
            modified_date=datetime.fromtimestamp(file_stat.st_mtime)
        )
        
        # Extract text using python-docx
        doc = Document(file_path)
        
        # Extract paragraphs
        paragraphs = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                paragraphs.append(paragraph.text)
        
        # Extract tables
        tables_text = []
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    row_text.append(cell.text.strip())
                tables_text.append(" | ".join(row_text))
        
        # Combine all text
        full_text = "\n\n".join(paragraphs)
        if tables_text:
            full_text += "\n\nTables:\n" + "\n".join(tables_text)
        
        metadata.extracted_text_length = len(full_text)
        metadata.page_count = len(doc.paragraphs) // 20  # Rough estimate
        
        return ProcessedDocument(
            text=full_text,
            metadata=metadata
        )
    
    def extract_text_file(self, file_path: str) -> ProcessedDocument:
        """
        Extract text from plain text files
        
        Args:
            file_path: Path to text file
            
        Returns:
            ProcessedDocument with extracted text and metadata
        """
        logger.info(f"Processing text file: {file_path}")
        
        # Get file metadata
        file_stat = os.stat(file_path)
        metadata = DocumentMetadata(
            filename=Path(file_path).name,
            file_type='text',
            file_size=file_stat.st_size,
            page_count=1,
            created_date=datetime.fromtimestamp(file_stat.st_ctime),
            modified_date=datetime.fromtimestamp(file_stat.st_mtime)
        )
        
        # Read text file
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                text = f.read()
        
        metadata.extracted_text_length = len(text)
        
        return ProcessedDocument(
            text=text,
            metadata=metadata
        )
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s\.\,\;\:\!\?\-\(\)\[\]\{\}]', '', text)
        
        # Normalize line breaks
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # Remove page numbers and headers/footers
        text = re.sub(r'Page \d+ of \d+', '', text)
        text = re.sub(r'^\d+$', '', text, flags=re.MULTILINE)
        
        return text.strip()
    
    def process_document(self, file_path: str) -> ProcessedDocument:
        """
        Main method to process a document
        
        Args:
            file_path: Path to document file
            
        Returns:
            ProcessedDocument with cleaned text and metadata
        """
        import time
        start_time = time.time()
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if not self.is_supported_format(file_path):
            raise ValueError(f"Unsupported file format: {Path(file_path).suffix}")
        
        # Process based on file type
        file_extension = Path(file_path).suffix.lower()
        
        if file_extension == '.pdf':
            processed_doc = self.extract_pdf_text(file_path)
        elif file_extension in ['.docx', '.doc']:
            processed_doc = self.extract_word_text(file_path)
        elif file_extension == '.txt':
            processed_doc = self.extract_text_file(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        # Clean the extracted text
        processed_doc.text = self.clean_text(processed_doc.text)
        processed_doc.metadata.processing_time = time.time() - start_time
        
        # Store processed document
        self.processed_documents.append(processed_doc)
        
        logger.info(f"Successfully processed {file_path}")
        logger.info(f"Extracted {len(processed_doc.text)} characters")
        logger.info(f"Processing time: {processed_doc.metadata.processing_time:.2f}s")
        
        return processed_doc
    
    def process_directory(self, directory_path: str) -> List[ProcessedDocument]:
        """
        Process all supported documents in a directory
        
        Args:
            directory_path: Path to directory containing documents
            
        Returns:
            List of processed documents
        """
        directory = Path(directory_path)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        supported_files = [
            f for f in directory.rglob("*")
            if f.is_file() and self.is_supported_format(str(f))
        ]
        
        logger.info(f"Found {len(supported_files)} supported files in {directory_path}")
        
        processed_docs = []
        for file_path in tqdm(supported_files, desc="Processing documents"):
            try:
                processed_doc = self.process_document(str(file_path))
                processed_docs.append(processed_doc)
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                continue
        
        return processed_docs
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        if not self.processed_documents:
            return {}
        
        total_files = len(self.processed_documents)
        total_text_length = sum(len(doc.text) for doc in self.processed_documents)
        total_processing_time = sum(doc.metadata.processing_time for doc in self.processed_documents)
        
        file_types = {}
        for doc in self.processed_documents:
            file_type = doc.metadata.file_type
            file_types[file_type] = file_types.get(file_type, 0) + 1
        
        return {
            'total_files_processed': total_files,
            'total_text_length': total_text_length,
            'average_text_length': total_text_length / total_files if total_files > 0 else 0,
            'total_processing_time': total_processing_time,
            'average_processing_time': total_processing_time / total_files if total_files > 0 else 0,
            'file_types': file_types
        }


# Example usage and testing
if __name__ == "__main__":
    # Create logs directory
    os.makedirs("logs", exist_ok=True)
    
    # Initialize pipeline
    pipeline = SimpleDocumentIngestionPipeline()
    
    # Test with a sample document (if available)
    test_file = "sample_documents/sample_policy.txt"
    if os.path.exists(test_file):
        try:
            processed_doc = pipeline.process_document(test_file)
            print(f"Successfully processed: {processed_doc.metadata.filename}")
            print(f"Text length: {len(processed_doc.text)} characters")
            print(f"Processing time: {processed_doc.metadata.processing_time:.2f}s")
        except Exception as e:
            print(f"Error processing test file: {e}")
    else:
        print("No test file found. Create a 'sample_documents' folder with test files.") 