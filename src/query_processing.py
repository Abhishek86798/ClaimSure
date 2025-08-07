"""
Query Processing System for Document Processing
Production-ready implementation with advanced query understanding and reranking
"""

import os
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import numpy as np

from loguru import logger
from tqdm import tqdm

# Import sentence transformers for embeddings and reranking
try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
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
class QueryEntity:
    """Extracted entities from user query"""
    query_type: str  # 'coverage', 'exclusion', 'claim', 'policy_info', 'general'
    insurance_terms: List[str]
    damage_types: List[str]
    locations: List[str]
    amounts: List[str]
    time_periods: List[str]
    policy_numbers: List[str]
    confidence_score: float


@dataclass
class RetrievedClause:
    """A retrieved clause with metadata"""
    chunk_id: str
    document_name: str
    chunk_type: str
    text: str
    similarity_score: float
    rerank_score: Optional[float] = None
    relevance_reason: Optional[str] = None
    extracted_entities: Dict[str, Any] = None


@dataclass
class QueryResult:
    """Result of query processing"""
    query: str
    query_entities: QueryEntity
    retrieved_clauses: List[RetrievedClause]
    total_clauses: int
    processing_time: float
    search_time: float
    debug_info: Dict[str, Any]
    rerank_time: Optional[float] = None


class QueryProcessor:
    """
    Production-ready query processing system with advanced understanding and reranking
    """
    
    def __init__(self, 
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 debug_mode: bool = True,
                 log_level: str = "INFO"):
        """
        Initialize the query processor
        
        Args:
            embedding_model_name: Sentence transformer model for embeddings
            rerank_model_name: Cross-encoder model for reranking
            debug_mode: Enable detailed debugging information
            log_level: Logging level
        """
        self.embedding_model_name = embedding_model_name
        self.rerank_model_name = rerank_model_name
        self.debug_mode = debug_mode
        self.query_results = []
        
        # Configure logging
        self._setup_logging(log_level)
        
        # Initialize models
        self.embedding_model = self._initialize_embedding_model()
        self.rerank_model = self._initialize_rerank_model()
        
        # Query understanding patterns
        self.query_patterns = {
            'coverage_queries': [
                r'will.*be covered',
                r'is.*covered',
                r'does.*cover',
                r'coverage.*for',
                r'what.*covered',
                r'include.*coverage'
            ],
            'exclusion_queries': [
                r'not covered',
                r'excluded',
                r'not include',
                r'doesn.*t cover',
                r'what.*not covered'
            ],
            'claim_queries': [
                r'how.*claim',
                r'claim.*process',
                r'file.*claim',
                r'claim.*amount',
                r'claim.*time'
            ],
            'policy_info_queries': [
                r'policy.*number',
                r'policy.*type',
                r'coverage.*period',
                r'policy.*details'
            ]
        }
        
        # Insurance-specific patterns
        self.insurance_patterns = {
            'damage_types': [
                r'flood.*damage', r'water.*damage', r'fire.*damage', r'storm.*damage',
                r'wind.*damage', r'hail.*damage', r'theft', r'vandalism',
                r'natural.*disaster', r'earthquake', r'lightning'
            ],
            'locations': [
                r'basement', r'attic', r'garage', r'kitchen', r'bathroom',
                r'bedroom', r'living.*room', r'roof', r'foundation',
                r'exterior', r'interior', r'outdoor', r'indoor'
            ],
            'amounts': [
                r'\$\d+', r'₹\d+', r'\d+.*dollars', r'\d+.*rupees',
                r'up to.*\d+', r'maximum.*\d+', r'limit.*\d+'
            ],
            'time_periods': [
                r'\d+.*days', r'\d+.*weeks', r'\d+.*months', r'\d+.*years',
                r'within.*\d+', r'after.*\d+', r'before.*\d+'
            ],
            'policy_numbers': [
                r'policy.*number.*[A-Z0-9-]+', r'POL-[A-Z0-9-]+',
                r'policy.*[A-Z0-9-]+'
            ]
        }
        
        logger.info(f"QueryProcessor initialized with embedding model: {embedding_model_name}")
    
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
        
        # Add file handler for query processing logs
        logger.add(
            "logs/query_processing.log",
            level=log_level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="30 days"
        )
        
        # Add debug file handler if debug mode is enabled
        if self.debug_mode:
            logger.add(
                "logs/query_debug.log",
                level="DEBUG",
                format="{time:YYYY-MM-DD HH:mm:ss} | DEBUG | {name}:{function}:{line} - {message}",
                rotation="5 MB",
                retention="7 days"
            )
    
    def _initialize_embedding_model(self) -> Optional[SentenceTransformer]:
        """Initialize the sentence transformer model for embeddings"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.error("sentence-transformers not available. Please install: pip install sentence-transformers")
            return None
        
        try:
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            model = SentenceTransformer(self.embedding_model_name)
            
            # Test the model
            test_text = "This is a test query."
            test_embedding = model.encode([test_text])
            
            logger.info(f"Embedding model loaded successfully. Dimension: {test_embedding.shape[1]}")
            return model
            
        except Exception as e:
            logger.error(f"Error loading embedding model {self.embedding_model_name}: {e}")
            return None
    
    def _initialize_rerank_model(self) -> Optional[CrossEncoder]:
        """Initialize the cross-encoder model for reranking"""
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.error("sentence-transformers not available for reranking")
            return None
        
        try:
            logger.info(f"Loading rerank model: {self.rerank_model_name}")
            model = CrossEncoder(self.rerank_model_name)
            
            # Test the model
            test_pairs = [("test query", "test document")]
            test_scores = model.predict(test_pairs)
            
            logger.info(f"Rerank model loaded successfully. Test score: {test_scores[0]:.3f}")
            return model
            
        except Exception as e:
            logger.error(f"Error loading rerank model {self.rerank_model_name}: {e}")
            return None
    
    def _extract_query_entities(self, query: str) -> QueryEntity:
        """
        Extract entities and understand query intent
        
        Args:
            query: User query text
            
        Returns:
            QueryEntity with extracted information
        """
        query_lower = query.lower()
        
        # Determine query type
        query_type = "general"
        for qtype, patterns in self.query_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    query_type = qtype.replace('_queries', '')
                    break
            if query_type != "general":
                break
        
        # Extract insurance terms
        insurance_terms = []
        for term in ['coverage', 'policy', 'claim', 'insurance', 'damage', 'exclusion']:
            if term in query_lower:
                insurance_terms.append(term)
        
        # Extract damage types
        damage_types = []
        for pattern in self.insurance_patterns['damage_types']:
            matches = re.findall(pattern, query_lower)
            damage_types.extend(matches)
        
        # Extract locations
        locations = []
        for pattern in self.insurance_patterns['locations']:
            matches = re.findall(pattern, query_lower)
            locations.extend(matches)
        
        # Extract amounts
        amounts = []
        for pattern in self.insurance_patterns['amounts']:
            matches = re.findall(pattern, query)
            amounts.extend(matches)
        
        # Extract time periods
        time_periods = []
        for pattern in self.insurance_patterns['time_periods']:
            matches = re.findall(pattern, query_lower)
            time_periods.extend(matches)
        
        # Extract policy numbers
        policy_numbers = []
        for pattern in self.insurance_patterns['policy_numbers']:
            matches = re.findall(pattern, query, re.IGNORECASE)
            policy_numbers.extend(matches)
        
        # Calculate confidence score based on entity extraction
        total_entities = len(insurance_terms) + len(damage_types) + len(locations) + len(amounts) + len(time_periods) + len(policy_numbers)
        confidence_score = min(1.0, total_entities / 5.0)  # Normalize to 0-1
        
        return QueryEntity(
            query_type=query_type,
            insurance_terms=insurance_terms,
            damage_types=damage_types,
            locations=locations,
            amounts=amounts,
            time_periods=time_periods,
            policy_numbers=policy_numbers,
            confidence_score=confidence_score
        )
    
    def _generate_query_embedding(self, query: str) -> np.ndarray:
        """Generate embedding for the query"""
        if not self.embedding_model:
            raise ValueError("Embedding model not initialized")
        
        query_embedding = self.embedding_model.encode([query])
        return query_embedding[0]
    
    def _search_similar_clauses(self, query_embedding: np.ndarray, faiss_index, embeddings_list: List, top_k: int = 10) -> List[Tuple[Any, float]]:
        """
        Search for similar clauses using FAISS
        
        Args:
            query_embedding: Query vector
            faiss_index: FAISS index
            embeddings_list: List of embeddings with metadata
            top_k: Number of top results to return
            
        Returns:
            List of (embedding, similarity_score) tuples
        """
        if not FAISS_AVAILABLE:
            raise ValueError("FAISS not available for similarity search")
        
        # Normalize query embedding for cosine similarity
        query_embedding_normalized = query_embedding.astype('float32').reshape(1, -1)
        faiss.normalize_L2(query_embedding_normalized)
        
        # Search in FAISS index
        similarities, indices = faiss_index.search(query_embedding_normalized, top_k)
        
        # Get results
        results = []
        for i, (similarity, idx) in enumerate(zip(similarities[0], indices[0])):
            if idx < len(embeddings_list):
                embedding = embeddings_list[idx]
                results.append((embedding, float(similarity)))
        
        return results
    
    def _rerank_clauses(self, query: str, clauses: List[RetrievedClause]) -> List[RetrievedClause]:
        """
        Rerank clauses using cross-encoder
        
        Args:
            query: Original query
            clauses: List of retrieved clauses
            
        Returns:
            Reranked list of clauses
        """
        if not self.rerank_model or not clauses:
            return clauses
        
        try:
            # Prepare query-document pairs for reranking
            query_doc_pairs = [(query, clause.text) for clause in clauses]
            
            # Get rerank scores
            rerank_scores = self.rerank_model.predict(query_doc_pairs)
            
            # Update clauses with rerank scores
            for i, clause in enumerate(clauses):
                clause.rerank_score = float(rerank_scores[i])
                
                # Generate relevance reason based on query type and content
                relevance_reason = self._generate_relevance_reason(query, clause)
                clause.relevance_reason = relevance_reason
            
            # Sort by rerank score (higher is better)
            clauses.sort(key=lambda x: x.rerank_score or 0, reverse=True)
            
            return clauses
            
        except Exception as e:
            logger.error(f"Error in reranking: {e}")
            return clauses
    
    def _generate_relevance_reason(self, query: str, clause: RetrievedClause) -> str:
        """Generate human-readable reason for clause relevance"""
        query_lower = query.lower()
        clause_lower = clause.text.lower()
        
        reasons = []
        
        # Check for keyword matches
        keywords = ['coverage', 'damage', 'claim', 'policy', 'exclusion']
        for keyword in keywords:
            if keyword in query_lower and keyword in clause_lower:
                reasons.append(f"Contains '{keyword}'")
        
        # Check for specific damage types
        damage_types = ['flood', 'water', 'fire', 'storm', 'wind', 'hail']
        for damage_type in damage_types:
            if damage_type in query_lower and damage_type in clause_lower:
                reasons.append(f"Matches damage type: '{damage_type}'")
        
        # Check for locations
        locations = ['basement', 'attic', 'garage', 'kitchen', 'bathroom']
        for location in locations:
            if location in query_lower and location in clause_lower:
                reasons.append(f"Matches location: '{location}'")
        
        # Check for amounts
        if re.search(r'\d+', query) and re.search(r'\d+', clause.text):
            reasons.append("Contains numerical information")
        
        if reasons:
            return "; ".join(reasons)
        else:
            return "Semantic similarity match"
    
    def process_query(self, query: str, faiss_index, embeddings_list: List, 
                     top_k: int = 10, use_reranking: bool = True) -> QueryResult:
        """
        Main method to process a user query
        
        Args:
            query: User query text
            faiss_index: FAISS index for similarity search
            embeddings_list: List of embeddings with metadata
            top_k: Number of top results to return
            use_reranking: Whether to use cross-encoder reranking
            
        Returns:
            QueryResult with processed information
        """
        start_time = datetime.now()
        
        logger.info(f"Processing query: '{query[:50]}...'")
        
        # Step 1: Extract query entities
        query_entities = self._extract_query_entities(query)
        logger.debug(f"Query type: {query_entities.query_type}, entities: {len(query_entities.insurance_terms)} insurance terms")
        
        # Step 2: Generate query embedding
        query_embedding = self._generate_query_embedding(query)
        
        # Step 3: Search for similar clauses
        search_start_time = datetime.now()
        similar_clauses = self._search_similar_clauses(query_embedding, faiss_index, embeddings_list, top_k)
        search_time = (datetime.now() - search_start_time).total_seconds()
        
        # Step 4: Convert to RetrievedClause objects
        retrieved_clauses = []
        for embedding, similarity_score in similar_clauses:
            clause = RetrievedClause(
                chunk_id=embedding.metadata.chunk_id,
                document_name=embedding.metadata.document_name,
                chunk_type=embedding.metadata.chunk_type,
                text=embedding.original_text,
                similarity_score=similarity_score,
                extracted_entities=getattr(embedding.metadata, 'extracted_entities', None)
            )
            retrieved_clauses.append(clause)
        
        # Step 5: Rerank if enabled
        rerank_time = None
        if use_reranking and self.rerank_model and retrieved_clauses:
            rerank_start_time = datetime.now()
            retrieved_clauses = self._rerank_clauses(query, retrieved_clauses)
            rerank_time = (datetime.now() - rerank_start_time).total_seconds()
        
        # Calculate total processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Create debug information
        debug_info = {
            'query_length': len(query),
            'query_entities_count': len(query_entities.insurance_terms) + len(query_entities.damage_types) + len(query_entities.locations),
            'search_results_count': len(retrieved_clauses),
            'reranking_used': use_reranking and self.rerank_model is not None,
            'embedding_model': self.embedding_model_name,
            'rerank_model': self.rerank_model_name if self.rerank_model else None
        }
        
        # Create result
        result = QueryResult(
            query=query,
            query_entities=query_entities,
            retrieved_clauses=retrieved_clauses,
            total_clauses=len(retrieved_clauses),
            processing_time=processing_time,
            search_time=search_time,
            rerank_time=rerank_time,
            debug_info=debug_info
        )
        
        # Store result for later analysis
        self.query_results.append(result)
        
        logger.info(f"Query processing completed: {len(retrieved_clauses)} clauses in {processing_time:.3f}s")
        
        return result
    
    def get_query_statistics(self) -> Dict[str, Any]:
        """Get comprehensive query processing statistics"""
        if not self.query_results:
            return {}
        
        total_queries = len(self.query_results)
        total_processing_time = sum(result.processing_time for result in self.query_results)
        total_search_time = sum(result.search_time for result in self.query_results)
        total_rerank_time = sum(result.rerank_time or 0 for result in self.query_results)
        
        # Aggregate query types
        query_types = {}
        for result in self.query_results:
            query_type = result.query_entities.query_type
            query_types[query_type] = query_types.get(query_type, 0) + 1
        
        # Calculate average scores
        all_similarity_scores = []
        all_rerank_scores = []
        for result in self.query_results:
            for clause in result.retrieved_clauses:
                all_similarity_scores.append(clause.similarity_score)
                if clause.rerank_score:
                    all_rerank_scores.append(clause.rerank_score)
        
        avg_similarity = sum(all_similarity_scores) / len(all_similarity_scores) if all_similarity_scores else 0
        avg_rerank = sum(all_rerank_scores) / len(all_rerank_scores) if all_rerank_scores else 0
        
        return {
            'total_queries_processed': total_queries,
            'total_processing_time': total_processing_time,
            'average_processing_time_per_query': total_processing_time / total_queries if total_queries > 0 else 0,
            'total_search_time': total_search_time,
            'total_rerank_time': total_rerank_time,
            'query_type_distribution': query_types,
            'average_similarity_score': avg_similarity,
            'average_rerank_score': avg_rerank,
            'embedding_model': self.embedding_model_name,
            'rerank_model': self.rerank_model_name if self.rerank_model else None
        }
    
    def export_query_results_to_json(self, output_file: str, result: QueryResult):
        """Export query results to JSON for debugging and analysis"""
        export_data = {
            'query': result.query,
            'query_entities': asdict(result.query_entities),
            'processing_metadata': {
                'total_clauses': result.total_clauses,
                'processing_time': result.processing_time,
                'search_time': result.search_time,
                'rerank_time': result.rerank_time,
                'debug_info': result.debug_info
            },
            'retrieved_clauses': []
        }
        
        for clause in result.retrieved_clauses:
            clause_data = {
                'chunk_id': clause.chunk_id,
                'document_name': clause.document_name,
                'chunk_type': clause.chunk_type,
                'text': clause.text,
                'similarity_score': clause.similarity_score,
                'rerank_score': clause.rerank_score,
                'relevance_reason': clause.relevance_reason,
                'extracted_entities': clause.extracted_entities
            }
            export_data['retrieved_clauses'].append(clause_data)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Query results exported to: {output_file}")


# Example usage and testing
if __name__ == "__main__":
    # Initialize query processor
    query_processor = QueryProcessor(debug_mode=True)
    
    # Test query processing
    test_query = "Will flood damage to my basement be covered under this policy?"
    
    # Note: This requires a FAISS index and embeddings list from the vector embedding system
    print(f"Query processor initialized with embedding model: {query_processor.embedding_model_name}")
    print(f"Rerank model: {query_processor.rerank_model_name}")
    
    # Test entity extraction
    entities = query_processor._extract_query_entities(test_query)
    print(f"Query type: {entities.query_type}")
    print(f"Damage types: {entities.damage_types}")
    print(f"Locations: {entities.locations}")
    print(f"Confidence score: {entities.confidence_score}") 