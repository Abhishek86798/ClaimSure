"""
Intelligent Chunking System for Document Processing
Production-ready implementation with comprehensive debugging
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import hashlib

from loguru import logger
from tqdm import tqdm


@dataclass
class ChunkMetadata:
    """Metadata for each text chunk"""
    chunk_id: str
    chunk_index: int
    start_position: int
    end_position: int
    chunk_type: str  # 'paragraph', 'section', 'clause', 'table', 'header'
    parent_document: str
    parent_chunk_id: Optional[str] = None
    confidence_score: float = 1.0
    extracted_entities: Dict[str, Any] = None
    processing_time: float = 0.0


@dataclass
class TextChunk:
    """A processed text chunk with metadata"""
    text: str
    metadata: ChunkMetadata
    embeddings: Optional[List[float]] = None
    similarity_scores: Optional[Dict[str, float]] = None


@dataclass
class ChunkingResult:
    """Result of chunking operation"""
    chunks: List[TextChunk]
    total_chunks: int
    chunk_types: Dict[str, int]
    processing_time: float
    debug_info: Dict[str, Any]


class IntelligentChunker:
    """
    Production-ready intelligent chunking system
    """
    
    def __init__(self, 
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200,
                 debug_mode: bool = True,
                 log_level: str = "INFO"):
        """
        Initialize the intelligent chunker
        
        Args:
            chunk_size: Maximum size of each chunk in characters
            chunk_overlap: Overlap between chunks in characters
            debug_mode: Enable detailed debugging information
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.debug_mode = debug_mode
        self.chunking_results = []
        
        # Configure logging
        self._setup_logging(log_level)
        
        # Legal document patterns
        self.legal_patterns = {
            'clause_start': r'^\d+\.\s*[A-Z][^.]*\.',
            'section_header': r'^[A-Z][A-Z\s]+:$',
            'policy_number': r'Policy\s+Number:\s*([A-Z0-9-]+)',
            'amount_pattern': r'₹\s*[\d,]+',
            'date_pattern': r'\d{1,2}/\d{1,2}/\d{4}',
            'table_pattern': r'\|.*\|',
            'bullet_points': r'^\s*[-•*]\s+',
            'numbered_list': r'^\s*\d+\.\s+'
        }
        
        # Insurance-specific patterns
        self.insurance_patterns = {
            'coverage_section': r'COVERAGE\s+DETAILS?',
            'exclusions_section': r'EXCLUSIONS?',
            'claim_processing': r'CLAIM\s+PROCESSING',
            'policy_type': r'Policy\s+Type:\s*([^,\n]+)',
            'coverage_period': r'Coverage\s+Period:\s*([^,\n]+)',
            'hospitalization': r'Hospitalization\s+Coverage',
            'surgery_coverage': r'Surgery\s+Coverage',
            'room_board': r'Room\s+and\s+Board',
            'icu_charges': r'ICU\s+Charges'
        }
        
        logger.info(f"IntelligentChunker initialized with chunk_size={chunk_size}, overlap={chunk_overlap}")
    
    def _setup_logging(self, log_level: str):
        """Setup comprehensive logging"""
        # Create logs directory
        os.makedirs("logs", exist_ok=True)
        
        # Configure loguru logger
        logger.remove()  # Remove default handler
        
        # Add console handler
        logger.add(
            lambda msg: print(msg, end=""),
            level=log_level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
        )
        
        # Add file handler for chunking logs
        logger.add(
            "logs/intelligent_chunking.log",
            level=log_level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="30 days"
        )
        
        # Add debug file handler if debug mode is enabled
        if self.debug_mode:
            logger.add(
                "logs/chunking_debug.log",
                level="DEBUG",
                format="{time:YYYY-MM-DD HH:mm:ss} | DEBUG | {name}:{function}:{line} - {message}",
                rotation="5 MB",
                retention="7 days"
            )
    
    def _generate_chunk_id(self, document_name: str, chunk_index: int) -> str:
        """Generate unique chunk ID"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{document_name}_{chunk_index}_{timestamp}"
    
    def _detect_chunk_type(self, text: str) -> str:
        """
        Detect the type of chunk based on content patterns
        
        Args:
            text: Text content to analyze
            
        Returns:
            Chunk type: 'paragraph', 'section', 'clause', 'table', 'header'
        """
        text_clean = text.strip()
        
        # Check for table structure
        if re.search(self.legal_patterns['table_pattern'], text_clean, re.MULTILINE):
            return 'table'
        
        # Check for section headers
        if re.search(self.legal_patterns['section_header'], text_clean):
            return 'header'
        
        # Check for legal clauses
        if re.search(self.legal_patterns['clause_start'], text_clean):
            return 'clause'
        
        # Check for bullet points or numbered lists
        if re.search(self.legal_patterns['bullet_points'], text_clean, re.MULTILINE) or \
           re.search(self.legal_patterns['numbered_list'], text_clean, re.MULTILINE):
            return 'list'
        
        # Default to paragraph
        return 'paragraph'
    
    def _extract_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract key entities from text chunk
        
        Args:
            text: Text content to analyze
            
        Returns:
            Dictionary of extracted entities
        """
        entities = {
            'policy_numbers': [],
            'amounts': [],
            'dates': [],
            'insurance_terms': [],
            'coverage_types': []
        }
        
        # Extract policy numbers
        policy_matches = re.findall(self.legal_patterns['policy_number'], text, re.IGNORECASE)
        entities['policy_numbers'] = policy_matches
        
        # Extract amounts
        amount_matches = re.findall(self.legal_patterns['amount_pattern'], text)
        entities['amounts'] = amount_matches
        
        # Extract dates
        date_matches = re.findall(self.legal_patterns['date_pattern'], text)
        entities['dates'] = date_matches
        
        # Extract insurance-specific terms
        for pattern_name, pattern in self.insurance_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                entities['insurance_terms'].append(pattern_name)
        
        # Detect coverage types
        coverage_keywords = ['hospitalization', 'surgery', 'icu', 'room', 'medicine', 'lab']
        for keyword in coverage_keywords:
            if keyword.lower() in text.lower():
                entities['coverage_types'].append(keyword)
        
        return entities
    
    def _calculate_confidence_score(self, text: str, chunk_type: str) -> float:
        """
        Calculate confidence score for chunk quality
        
        Args:
            text: Text content
            chunk_type: Type of chunk
            
        Returns:
            Confidence score between 0 and 1
        """
        score = 1.0
        
        # Penalize very short chunks
        if len(text.strip()) < 50:
            score *= 0.7
        
        # Penalize chunks with too many special characters
        special_char_ratio = len(re.findall(r'[^\w\s]', text)) / len(text) if text else 0
        if special_char_ratio > 0.3:
            score *= 0.8
        
        # Bonus for chunks with structured content
        if chunk_type in ['table', 'clause', 'list']:
            score *= 1.1
        
        # Bonus for chunks with insurance-specific content
        if any(term in text.lower() for term in ['policy', 'claim', 'coverage', 'hospital']):
            score *= 1.05
        
        return min(score, 1.0)
    
    def _split_by_semantic_boundaries(self, text: str) -> List[Tuple[str, int, int]]:
        """
        Split text by semantic boundaries (paragraphs, sections, etc.)
        
        Args:
            text: Text to split
            
        Returns:
            List of (chunk_text, start_pos, end_pos) tuples
        """
        chunks = []
        
        # Split by double newlines (paragraphs)
        paragraphs = re.split(r'\n\s*\n', text)
        
        current_pos = 0
        for paragraph in paragraphs:
            if paragraph.strip():
                start_pos = current_pos
                end_pos = current_pos + len(paragraph)
                chunks.append((paragraph.strip(), start_pos, end_pos))
                current_pos = end_pos + 2  # +2 for the double newline
        
        return chunks
    
    def _merge_small_chunks(self, chunks: List[Tuple[str, int, int]]) -> List[Tuple[str, int, int]]:
        """
        Merge small chunks to meet minimum size requirements
        
        Args:
            chunks: List of (text, start, end) tuples
            
        Returns:
            Merged chunks
        """
        if not chunks:
            return chunks
        
        merged_chunks = []
        current_chunk = list(chunks[0])
        
        for chunk_text, start_pos, end_pos in chunks[1:]:
            # If current chunk is too small, merge with next
            if len(current_chunk[0]) < self.chunk_size // 2:
                current_chunk[0] += "\n\n" + chunk_text
                current_chunk[2] = end_pos
            else:
                # Save current chunk and start new one
                merged_chunks.append(tuple(current_chunk))
                current_chunk = [chunk_text, start_pos, end_pos]
        
        # Add the last chunk
        merged_chunks.append(tuple(current_chunk))
        
        return merged_chunks
    
    def chunk_document(self, document_text: str, document_name: str) -> ChunkingResult:
        """
        Main method to chunk a document intelligently
        
        Args:
            document_text: Text content of the document
            document_name: Name of the document
            
        Returns:
            ChunkingResult with all chunks and metadata
        """
        start_time = datetime.now()
        
        logger.info(f"Starting intelligent chunking for document: {document_name}")
        logger.debug(f"Document length: {len(document_text)} characters")
        
        # Step 1: Split by semantic boundaries
        semantic_chunks = self._split_by_semantic_boundaries(document_text)
        logger.debug(f"Found {len(semantic_chunks)} semantic chunks")
        
        # Step 2: Merge small chunks
        merged_chunks = self._merge_small_chunks(semantic_chunks)
        logger.debug(f"After merging: {len(merged_chunks)} chunks")
        
        # Step 3: Process each chunk
        processed_chunks = []
        chunk_types = {}
        
        for chunk_index, (chunk_text, start_pos, end_pos) in enumerate(merged_chunks):
            chunk_start_time = datetime.now()
            
            # Generate chunk ID
            chunk_id = self._generate_chunk_id(document_name, chunk_index)
            
            # Detect chunk type
            chunk_type = self._detect_chunk_type(chunk_text)
            chunk_types[chunk_type] = chunk_types.get(chunk_type, 0) + 1
            
            # Extract entities
            entities = self._extract_entities(chunk_text)
            
            # Calculate confidence score
            confidence_score = self._calculate_confidence_score(chunk_text, chunk_type)
            
            # Calculate processing time
            chunk_processing_time = (datetime.now() - chunk_start_time).total_seconds()
            
            # Create chunk metadata
            metadata = ChunkMetadata(
                chunk_id=chunk_id,
                chunk_index=chunk_index,
                start_position=start_pos,
                end_position=end_pos,
                chunk_type=chunk_type,
                parent_document=document_name,
                confidence_score=confidence_score,
                extracted_entities=entities,
                processing_time=chunk_processing_time
            )
            
            # Create text chunk
            text_chunk = TextChunk(
                text=chunk_text,
                metadata=metadata
            )
            
            processed_chunks.append(text_chunk)
            
            # Log chunk details in debug mode
            if self.debug_mode:
                logger.debug(f"Chunk {chunk_id}: type={chunk_type}, size={len(chunk_text)}, "
                           f"confidence={confidence_score:.2f}, entities={len(entities['insurance_terms'])}")
        
        # Calculate total processing time
        total_processing_time = (datetime.now() - start_time).total_seconds()
        
        # Create debug information
        debug_info = {
            'original_text_length': len(document_text),
            'semantic_chunks_count': len(semantic_chunks),
            'final_chunks_count': len(processed_chunks),
            'chunk_size_stats': {
                'min': min(len(chunk.text) for chunk in processed_chunks) if processed_chunks else 0,
                'max': max(len(chunk.text) for chunk in processed_chunks) if processed_chunks else 0,
                'avg': sum(len(chunk.text) for chunk in processed_chunks) / len(processed_chunks) if processed_chunks else 0
            },
            'confidence_stats': {
                'min': min(chunk.metadata.confidence_score for chunk in processed_chunks) if processed_chunks else 0,
                'max': max(chunk.metadata.confidence_score for chunk in processed_chunks) if processed_chunks else 0,
                'avg': sum(chunk.metadata.confidence_score for chunk in processed_chunks) / len(processed_chunks) if processed_chunks else 0
            },
            'entity_extraction_stats': {
                'total_entities': sum(len(chunk.metadata.extracted_entities['insurance_terms']) for chunk in processed_chunks),
                'chunks_with_entities': sum(1 for chunk in processed_chunks if chunk.metadata.extracted_entities['insurance_terms'])
            }
        }
        
        # Create result
        result = ChunkingResult(
            chunks=processed_chunks,
            total_chunks=len(processed_chunks),
            chunk_types=chunk_types,
            processing_time=total_processing_time,
            debug_info=debug_info
        )
        
        # Store result for later analysis
        self.chunking_results.append(result)
        
        logger.info(f"Chunking completed: {len(processed_chunks)} chunks in {total_processing_time:.3f}s")
        logger.info(f"Chunk types: {chunk_types}")
        
        return result
    
    def get_chunking_statistics(self) -> Dict[str, Any]:
        """Get comprehensive chunking statistics"""
        if not self.chunking_results:
            return {}
        
        total_documents = len(self.chunking_results)
        total_chunks = sum(result.total_chunks for result in self.chunking_results)
        total_processing_time = sum(result.processing_time for result in self.chunking_results)
        
        # Aggregate chunk types
        all_chunk_types = {}
        for result in self.chunking_results:
            for chunk_type, count in result.chunk_types.items():
                all_chunk_types[chunk_type] = all_chunk_types.get(chunk_type, 0) + count
        
        # Calculate average confidence scores
        all_confidence_scores = []
        for result in self.chunking_results:
            for chunk in result.chunks:
                all_confidence_scores.append(chunk.metadata.confidence_score)
        
        avg_confidence = sum(all_confidence_scores) / len(all_confidence_scores) if all_confidence_scores else 0
        
        return {
            'total_documents_processed': total_documents,
            'total_chunks_generated': total_chunks,
            'average_chunks_per_document': total_chunks / total_documents if total_documents > 0 else 0,
            'total_processing_time': total_processing_time,
            'average_processing_time_per_document': total_processing_time / total_documents if total_documents > 0 else 0,
            'chunk_type_distribution': all_chunk_types,
            'average_confidence_score': avg_confidence,
            'min_confidence_score': min(all_confidence_scores) if all_confidence_scores else 0,
            'max_confidence_score': max(all_confidence_scores) if all_confidence_scores else 0
        }
    
    def export_chunks_to_json(self, output_file: str, result: ChunkingResult):
        """Export chunks to JSON for debugging and analysis"""
        export_data = {
            'document_name': result.chunks[0].metadata.parent_document if result.chunks else '',
            'chunking_metadata': {
                'total_chunks': result.total_chunks,
                'processing_time': result.processing_time,
                'chunk_types': result.chunk_types,
                'debug_info': result.debug_info
            },
            'chunks': []
        }
        
        for chunk in result.chunks:
            chunk_data = {
                'chunk_id': chunk.metadata.chunk_id,
                'chunk_index': chunk.metadata.chunk_index,
                'chunk_type': chunk.metadata.chunk_type,
                'text': chunk.text,
                'start_position': chunk.metadata.start_position,
                'end_position': chunk.metadata.end_position,
                'confidence_score': chunk.metadata.confidence_score,
                'extracted_entities': chunk.metadata.extracted_entities,
                'processing_time': chunk.metadata.processing_time
            }
            export_data['chunks'].append(chunk_data)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Chunks exported to: {output_file}")


# Example usage and testing
if __name__ == "__main__":
    # Initialize chunker
    chunker = IntelligentChunker(debug_mode=True)
    
    # Test with sample document
    sample_text = """
    INSURANCE POLICY DOCUMENT
    
    Policy Number: POL-2024-001
    Policy Type: Health Insurance
    Coverage Period: January 1, 2024 - December 31, 2024
    
    COVERAGE DETAILS:
    
    1. Hospitalization Coverage:
       - Room and Board: Up to ₹5,000 per day
       - ICU Charges: Up to ₹10,000 per day
       - Surgery Coverage: Up to ₹2,00,000 per surgery
    
    EXCLUSIONS:
    - Cosmetic surgery
    - Dental treatment (except accidental)
    - Pre-existing conditions (waiting period: 2 years)
    
    CLAIM PROCESSING:
    - Submit within 30 days of discharge
    - Required documents: Hospital bills, discharge summary
    - Processing time: 7-15 working days
    """
    
    # Process document
    result = chunker.chunk_document(sample_text, "sample_policy.txt")
    
    # Export results
    chunker.export_chunks_to_json("debug_chunks.json", result)
    
    # Print statistics
    stats = chunker.get_chunking_statistics()
    print(f"Chunking Statistics: {stats}") 