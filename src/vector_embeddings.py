"""
Vector Embeddings System for Document Processing
Production-ready implementation with FAISS integration and comprehensive debugging
"""

import os
import json
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import hashlib

from loguru import logger
from tqdm import tqdm

# Import sentence transformers for embeddings
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers not available. Install with: pip install sentence-transformers")

# Import FAISS for vector similarity search
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("FAISS not available. Install with: pip install faiss-cpu")


@dataclass
class EmbeddingMetadata:
    """Metadata for vector embeddings"""
    embedding_id: str
    chunk_id: str
    document_name: str
    chunk_type: str
    embedding_dimension: int
    embedding_model: str
    confidence_score: float
    processing_time: float
    similarity_scores: Optional[Dict[str, float]] = None


@dataclass
class VectorEmbedding:
    """A vector embedding with metadata"""
    embedding: np.ndarray
    metadata: EmbeddingMetadata
    original_text: str


@dataclass
class EmbeddingResult:
    """Result of embedding generation"""
    embeddings: List[VectorEmbedding]
    total_embeddings: int
    embedding_dimension: int
    processing_time: float
    model_info: Dict[str, Any]
    debug_info: Dict[str, Any]


@dataclass
class SearchResult:
    """Result of vector similarity search"""
    query: str
    results: List[Tuple[VectorEmbedding, float]]  # (embedding, similarity_score)
    total_results: int
    search_time: float
    query_embedding: Optional[np.ndarray] = None


class VectorEmbeddingSystem:
    """
    Production-ready vector embedding system with FAISS integration
    """
    
    def __init__(self, 
                 model_name: str = "all-MiniLM-L6-v2",
                 embedding_dimension: int = 384,
                 debug_mode: bool = True,
                 log_level: str = "INFO"):
        """
        Initialize the vector embedding system
        
        Args:
            model_name: Sentence transformer model name
            embedding_dimension: Dimension of embeddings
            debug_mode: Enable detailed debugging information
            log_level: Logging level
        """
        self.model_name = model_name
        self.embedding_dimension = embedding_dimension
        self.debug_mode = debug_mode
        self.embedding_results = []
        
        # Configure logging
        self._setup_logging(log_level)
        
        # Initialize embedding model
        self.model = self._initialize_model()
        
        # Initialize FAISS index
        self.faiss_index = None
        self.embeddings_list = []
        
        logger.info(f"VectorEmbeddingSystem initialized with model: {model_name}")
    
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
        
        # Add file handler for embedding logs
        logger.add(
            "logs/vector_embeddings.log",
            level=log_level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="30 days"
        )
        
        # Add debug file handler if debug mode is enabled
        if self.debug_mode:
            logger.add(
                "logs/embeddings_debug.log",
                level="DEBUG",
                format="{time:YYYY-MM-DD HH:mm:ss} | DEBUG | {name}:{function}:{line} - {message}",
                rotation="5 MB",
                retention="7 days"
            )
    
    def _initialize_model(self) -> Optional[SentenceTransformer]:
        """Initialize the sentence transformer model"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.error("sentence-transformers not available. Please install: pip install sentence-transformers")
            return None
        
        try:
            logger.info(f"Loading sentence transformer model: {self.model_name}")
            model = SentenceTransformer(self.model_name)
            
            # Test the model
            test_text = "This is a test sentence."
            test_embedding = model.encode([test_text])
            
            logger.info(f"Model loaded successfully. Embedding dimension: {test_embedding.shape[1]}")
            self.embedding_dimension = test_embedding.shape[1]
            
            return model
            
        except Exception as e:
            logger.error(f"Error loading model {self.model_name}: {e}")
            return None
    
    def _generate_embedding_id(self, chunk_id: str) -> str:
        """Generate unique embedding ID"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"emb_{chunk_id}_{timestamp}"
    
    def _calculate_embedding_quality(self, embedding: np.ndarray, text: str) -> float:
        """
        Calculate quality score for embedding
        
        Args:
            embedding: Vector embedding
            text: Original text
            
        Returns:
            Quality score between 0 and 1
        """
        score = 1.0
        
        # Check for zero or near-zero embeddings
        if np.allclose(embedding, 0, atol=1e-6):
            score *= 0.1
        
        # Check for very short text
        if len(text.strip()) < 10:
            score *= 0.5
        
        # Check for repetitive text
        words = text.split()
        if len(words) > 0:
            unique_words = len(set(words))
            repetition_ratio = unique_words / len(words)
            if repetition_ratio < 0.3:
                score *= 0.7
        
        # Check embedding norm
        norm = np.linalg.norm(embedding)
        if norm < 0.1 or norm > 10.0:
            score *= 0.8
        
        return min(score, 1.0)
    
    def generate_embeddings(self, text_chunks: List[Any]) -> EmbeddingResult:
        """
        Generate embeddings for text chunks
        
        Args:
            text_chunks: List of text chunks (from intelligent chunking)
            
        Returns:
            EmbeddingResult with all embeddings and metadata
        """
        if not self.model:
            raise ValueError("Embedding model not initialized")
        
        start_time = datetime.now()
        
        logger.info(f"Starting embedding generation for {len(text_chunks)} chunks")
        logger.debug(f"Model: {self.model_name}, Dimension: {self.embedding_dimension}")
        
        embeddings = []
        texts = []
        chunk_metadata = []
        
        # Prepare texts and metadata
        for chunk in text_chunks:
            texts.append(chunk.text)
            chunk_metadata.append(chunk.metadata)
        
        # Generate embeddings in batches
        batch_size = 32
        all_embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(batch_texts, show_progress_bar=False)
            all_embeddings.extend(batch_embeddings)
        
        # Process each embedding
        for i, (embedding, chunk) in enumerate(zip(all_embeddings, text_chunks)):
            embedding_start_time = datetime.now()
            
            # Generate embedding ID
            embedding_id = self._generate_embedding_id(chunk.metadata.chunk_id)
            
            # Calculate quality score
            quality_score = self._calculate_embedding_quality(embedding, chunk.text)
            
            # Calculate processing time
            embedding_processing_time = (datetime.now() - embedding_start_time).total_seconds()
            
            # Create embedding metadata
            metadata = EmbeddingMetadata(
                embedding_id=embedding_id,
                chunk_id=chunk.metadata.chunk_id,
                document_name=chunk.metadata.parent_document,
                chunk_type=chunk.metadata.chunk_type,
                embedding_dimension=embedding.shape[0],
                embedding_model=self.model_name,
                confidence_score=quality_score,
                processing_time=embedding_processing_time
            )
            
            # Create vector embedding
            vector_embedding = VectorEmbedding(
                embedding=embedding,
                metadata=metadata,
                original_text=chunk.text
            )
            
            embeddings.append(vector_embedding)
            
            # Log embedding details in debug mode
            if self.debug_mode:
                logger.debug(f"Embedding {embedding_id}: dimension={embedding.shape[0]}, "
                           f"quality={quality_score:.3f}, text_length={len(chunk.text)}")
        
        # Calculate total processing time
        total_processing_time = (datetime.now() - start_time).total_seconds()
        
        # Create model info
        model_info = {
            'model_name': self.model_name,
            'embedding_dimension': self.embedding_dimension,
            'total_parameters': sum(p.numel() for p in self.model.parameters()) if hasattr(self.model, 'parameters') else 'Unknown'
        }
        
        # Create debug information
        debug_info = {
            'total_chunks_processed': len(text_chunks),
            'total_embeddings_generated': len(embeddings),
            'embedding_dimension': self.embedding_dimension,
            'batch_size_used': batch_size,
            'quality_stats': {
                'min': min(emb.metadata.confidence_score for emb in embeddings) if embeddings else 0,
                'max': max(emb.metadata.confidence_score for emb in embeddings) if embeddings else 0,
                'avg': sum(emb.metadata.confidence_score for emb in embeddings) / len(embeddings) if embeddings else 0
            },
            'text_length_stats': {
                'min': min(len(emb.original_text) for emb in embeddings) if embeddings else 0,
                'max': max(len(emb.original_text) for emb in embeddings) if embeddings else 0,
                'avg': sum(len(emb.original_text) for emb in embeddings) / len(embeddings) if embeddings else 0
            }
        }
        
        # Create result
        result = EmbeddingResult(
            embeddings=embeddings,
            total_embeddings=len(embeddings),
            embedding_dimension=self.embedding_dimension,
            processing_time=total_processing_time,
            model_info=model_info,
            debug_info=debug_info
        )
        
        # Store result for later analysis
        self.embedding_results.append(result)
        
        logger.info(f"Embedding generation completed: {len(embeddings)} embeddings in {total_processing_time:.3f}s")
        
        return result
    
    def build_faiss_index(self, embeddings: List[VectorEmbedding]) -> bool:
        """
        Build FAISS index for similarity search
        
        Args:
            embeddings: List of vector embeddings
            
        Returns:
            True if successful, False otherwise
        """
        if not FAISS_AVAILABLE:
            logger.error("FAISS not available. Please install: pip install faiss-cpu")
            return False
        
        if not embeddings:
            logger.warning("No embeddings provided for index building")
            return False
        
        try:
            logger.info(f"Building FAISS index for {len(embeddings)} embeddings")
            
            # Extract embedding vectors
            embedding_vectors = np.array([emb.embedding for emb in embeddings])
            
            # Create FAISS index
            dimension = embedding_vectors.shape[1]
            self.faiss_index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
            
            # Normalize vectors for cosine similarity
            faiss.normalize_L2(embedding_vectors)
            
            # Add vectors to index
            self.faiss_index.add(embedding_vectors.astype('float32'))
            
            # Store embeddings list for metadata access
            self.embeddings_list = embeddings
            
            logger.info(f"FAISS index built successfully. Index size: {self.faiss_index.ntotal}")
            return True
            
        except Exception as e:
            logger.error(f"Error building FAISS index: {e}")
            return False
    
    def search_similar(self, query: str, top_k: int = 5) -> SearchResult:
        """
        Search for similar embeddings using FAISS
        
        Args:
            query: Search query
            top_k: Number of top results to return
            
        Returns:
            SearchResult with similar embeddings
        """
        if not self.faiss_index or not self.embeddings_list:
            raise ValueError("FAISS index not built. Call build_faiss_index() first.")
        
        if not self.model:
            raise ValueError("Embedding model not initialized")
        
        search_start_time = datetime.now()
        
        logger.info(f"Searching for similar embeddings to: '{query[:50]}...'")
        
        try:
            # Generate query embedding
            query_embedding = self.model.encode([query])
            query_embedding = query_embedding.astype('float32')
            
            # Normalize query embedding
            faiss.normalize_L2(query_embedding)
            
            # Search in FAISS index
            similarities, indices = self.faiss_index.search(query_embedding, top_k)
            
            # Get results
            results = []
            for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
                if idx < len(self.embeddings_list):
                    embedding = self.embeddings_list[idx]
                    results.append((embedding, float(similarity)))
            
            # Calculate search time
            search_time = (datetime.now() - search_start_time).total_seconds()
            
            # Create search result
            search_result = SearchResult(
                query=query,
                results=results,
                total_results=len(results),
                search_time=search_time,
                query_embedding=query_embedding[0]
            )
            
            logger.info(f"Search completed: {len(results)} results in {search_time:.3f}s")
            
            return search_result
            
        except Exception as e:
            logger.error(f"Error in similarity search: {e}")
            raise
    
    def get_embedding_statistics(self) -> Dict[str, Any]:
        """Get comprehensive embedding statistics"""
        if not self.embedding_results:
            return {}
        
        total_documents = len(self.embedding_results)
        total_embeddings = sum(result.total_embeddings for result in self.embedding_results)
        total_processing_time = sum(result.processing_time for result in self.embedding_results)
        
        # Aggregate quality scores
        all_quality_scores = []
        for result in self.embedding_results:
            for embedding in result.embeddings:
                all_quality_scores.append(embedding.metadata.confidence_score)
        
        avg_quality = sum(all_quality_scores) / len(all_quality_scores) if all_quality_scores else 0
        
        # FAISS index info
        faiss_info = {
            'index_built': self.faiss_index is not None,
            'index_size': self.faiss_index.ntotal if self.faiss_index else 0,
            'index_dimension': self.faiss_index.d if self.faiss_index else 0
        }
        
        return {
            'total_documents_processed': total_documents,
            'total_embeddings_generated': total_embeddings,
            'average_embeddings_per_document': total_embeddings / total_documents if total_documents > 0 else 0,
            'total_processing_time': total_processing_time,
            'average_processing_time_per_document': total_processing_time / total_documents if total_documents > 0 else 0,
            'average_quality_score': avg_quality,
            'min_quality_score': min(all_quality_scores) if all_quality_scores else 0,
            'max_quality_score': max(all_quality_scores) if all_quality_scores else 0,
            'embedding_dimension': self.embedding_dimension,
            'model_name': self.model_name,
            'faiss_index_info': faiss_info
        }
    
    def export_embeddings_to_json(self, output_file: str, result: EmbeddingResult):
        """Export embeddings to JSON for debugging and analysis"""
        export_data = {
            'model_info': result.model_info,
            'processing_metadata': {
                'total_embeddings': result.total_embeddings,
                'embedding_dimension': result.embedding_dimension,
                'processing_time': result.processing_time,
                'debug_info': result.debug_info
            },
            'embeddings': []
        }
        
        for embedding in result.embeddings:
            # Convert numpy array to list for JSON serialization
            embedding_data = {
                'embedding_id': embedding.metadata.embedding_id,
                'chunk_id': embedding.metadata.chunk_id,
                'document_name': embedding.metadata.document_name,
                'chunk_type': embedding.metadata.chunk_type,
                'embedding_dimension': embedding.metadata.embedding_dimension,
                'embedding_model': embedding.metadata.embedding_model,
                'confidence_score': embedding.metadata.confidence_score,
                'processing_time': embedding.metadata.processing_time,
                'embedding_vector': embedding.embedding.tolist(),
                'original_text': embedding.original_text,
                'text_length': len(embedding.original_text)
            }
            export_data['embeddings'].append(embedding_data)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Embeddings exported to: {output_file}")
    
    def save_faiss_index(self, filepath: str):
        """Save FAISS index to disk"""
        if not self.faiss_index:
            logger.warning("No FAISS index to save")
            return
        
        try:
            faiss.write_index(self.faiss_index, filepath)
            logger.info(f"FAISS index saved to: {filepath}")
        except Exception as e:
            logger.error(f"Error saving FAISS index: {e}")
    
    def load_faiss_index(self, filepath: str):
        """Load FAISS index from disk"""
        try:
            self.faiss_index = faiss.read_index(filepath)
            logger.info(f"FAISS index loaded from: {filepath}")
        except Exception as e:
            logger.error(f"Error loading FAISS index: {e}")


# Example usage and testing
if __name__ == "__main__":
    # Initialize embedding system
    embedding_system = VectorEmbeddingSystem(debug_mode=True)
    
    # Test with sample chunks
    from intelligent_chunking import TextChunk, ChunkMetadata
    
    # Create sample chunks
    sample_chunks = [
        TextChunk(
            text="INSURANCE POLICY DOCUMENT Policy Number: POL-2024-001",
            metadata=ChunkMetadata(
                chunk_id="chunk_1",
                chunk_index=0,
                start_position=0,
                end_position=50,
                chunk_type="header",
                parent_document="test_policy.txt"
            )
        ),
        TextChunk(
            text="Hospitalization Coverage: Room and Board: Up to ₹5,000 per day",
            metadata=ChunkMetadata(
                chunk_id="chunk_2",
                chunk_index=1,
                start_position=51,
                end_position=100,
                chunk_type="clause",
                parent_document="test_policy.txt"
            )
        )
    ]
    
    # Generate embeddings
    result = embedding_system.generate_embeddings(sample_chunks)
    
    # Build FAISS index
    embedding_system.build_faiss_index(result.embeddings)
    
    # Test similarity search
    search_result = embedding_system.search_similar("hospitalization coverage", top_k=2)
    
    # Export results
    embedding_system.export_embeddings_to_json("test_embeddings.json", result)
    
    # Print statistics
    stats = embedding_system.get_embedding_statistics()
    print(f"Embedding Statistics: {stats}") 