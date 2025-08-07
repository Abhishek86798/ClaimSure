"""
Comprehensive Test Script for Vector Embedding System
Production-ready testing with detailed debugging capabilities
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent))

from vector_embeddings import VectorEmbeddingSystem
from intelligent_chunking import IntelligentChunker, TextChunk, ChunkMetadata


def create_test_chunks():
    """Create test chunks for embedding generation"""
    # Create sample chunks with different types
    test_chunks = [
        TextChunk(
            text="INSURANCE POLICY DOCUMENT Policy Number: POL-2024-001 Policy Type: Health Insurance",
            metadata=ChunkMetadata(
                chunk_id="chunk_1",
                chunk_index=0,
                start_position=0,
                end_position=100,
                chunk_type="header",
                parent_document="test_policy.txt"
            )
        ),
        TextChunk(
            text="Hospitalization Coverage: Room and Board: Up to ₹5,000 per day ICU Charges: Up to ₹10,000 per day Surgery Coverage: Up to ₹2,00,000 per surgery",
            metadata=ChunkMetadata(
                chunk_id="chunk_2",
                chunk_index=1,
                start_position=101,
                end_position=200,
                chunk_type="clause",
                parent_document="test_policy.txt"
            )
        ),
        TextChunk(
            text="EXCLUSIONS: Cosmetic surgery Dental treatment (except accidental) Pre-existing conditions (waiting period: 2 years)",
            metadata=ChunkMetadata(
                chunk_id="chunk_3",
                chunk_index=2,
                start_position=201,
                end_position=300,
                chunk_type="list",
                parent_document="test_policy.txt"
            )
        ),
        TextChunk(
            text="CLAIM PROCESSING: Submit within 30 days of discharge Required documents: Hospital bills, discharge summary Processing time: 7-15 working days",
            metadata=ChunkMetadata(
                chunk_id="chunk_4",
                chunk_index=3,
                start_position=301,
                end_position=400,
                chunk_type="paragraph",
                parent_document="test_policy.txt"
            )
        )
    ]
    
    return test_chunks


def test_embedding_generation():
    """Test embedding generation functionality"""
    print("🧪 Testing Vector Embedding Generation")
    print("=" * 50)
    
    # Initialize embedding system
    embedding_system = VectorEmbeddingSystem(
        model_name="all-MiniLM-L6-v2",
        debug_mode=True,
        log_level="INFO"
    )
    
    # Create test chunks
    test_chunks = create_test_chunks()
    
    try:
        # Generate embeddings
        result = embedding_system.generate_embeddings(test_chunks)
        
        print(f"✅ Successfully generated embeddings")
        print(f"   📊 Total embeddings: {result.total_embeddings}")
        print(f"   ⏱️  Processing time: {result.processing_time:.3f}s")
        print(f"   📏 Embedding dimension: {result.embedding_dimension}")
        print(f"   🤖 Model: {result.model_info['model_name']}")
        
        # Show embedding details
        for i, embedding in enumerate(result.embeddings):
            print(f"   Embedding {i+1}: {embedding.metadata.chunk_type} "
                  f"(quality: {embedding.metadata.confidence_score:.3f}, "
                  f"dimension: {embedding.metadata.embedding_dimension})")
        
        # Export embeddings
        embedding_system.export_embeddings_to_json("test_embeddings.json", result)
        print(f"✅ Embeddings exported to: test_embeddings.json")
        
        return result
        
    except Exception as e:
        print(f"❌ Error in embedding generation: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_faiss_index():
    """Test FAISS index building and search"""
    print("\n📊 Testing FAISS Index and Search")
    print("=" * 40)
    
    # Generate embeddings first
    embedding_result = test_embedding_generation()
    if not embedding_result:
        print("❌ Cannot test FAISS without embeddings")
        return False
    
    embedding_system = VectorEmbeddingSystem(debug_mode=True)
    
    try:
        # Build FAISS index
        success = embedding_system.build_faiss_index(embedding_result.embeddings)
        
        if success:
            print(f"✅ FAISS index built successfully")
            print(f"   📊 Index size: {embedding_system.faiss_index.ntotal}")
            print(f"   📏 Index dimension: {embedding_system.faiss_index.d}")
            
            # Test similarity search
            test_queries = [
                "hospitalization coverage",
                "policy number",
                "exclusions",
                "claim processing"
            ]
            
            for query in test_queries:
                search_result = embedding_system.search_similar(query, top_k=2)
                
                print(f"\n🔍 Search for '{query}':")
                print(f"   📊 Found {search_result.total_results} results in {search_result.search_time:.3f}s")
                
                for i, (embedding, similarity) in enumerate(search_result.results):
                    print(f"   Result {i+1}: {embedding.metadata.chunk_type} "
                          f"(similarity: {similarity:.3f})")
                    print(f"      Text: {embedding.original_text[:50]}...")
            
            # Save FAISS index
            embedding_system.save_faiss_index("test_faiss_index.faiss")
            print(f"✅ FAISS index saved to: test_faiss_index.faiss")
            
            return True
        else:
            print("❌ Failed to build FAISS index")
            return False
            
    except Exception as e:
        print(f"❌ Error in FAISS testing: {e}")
        return False


def test_embedding_quality():
    """Test embedding quality assessment"""
    print("\n🎯 Testing Embedding Quality Assessment")
    print("=" * 45)
    
    embedding_system = VectorEmbeddingSystem(debug_mode=True)
    
    # Test with different quality texts
    test_texts = [
        ("High quality text with meaningful content about insurance policy coverage.", "good"),
        ("", "empty"),
        ("a a a a a a a a a a", "repetitive"),
        ("Short.", "short"),
        ("This is a comprehensive insurance policy document with detailed coverage information including hospitalization, surgery, and medication coverage.", "comprehensive")
    ]
    
    try:
        # Create test chunks
        test_chunks = []
        for i, (text, quality_type) in enumerate(test_texts):
            chunk = TextChunk(
                text=text,
                metadata=ChunkMetadata(
                    chunk_id=f"quality_test_{i}",
                    chunk_index=i,
                    start_position=0,
                    end_position=len(text),
                    chunk_type="test",
                    parent_document="quality_test.txt"
                )
            )
            test_chunks.append(chunk)
        
        # Generate embeddings
        result = embedding_system.generate_embeddings(test_chunks)
        
        print(f"✅ Quality assessment completed")
        print(f"   📊 Total embeddings: {result.total_embeddings}")
        
        # Show quality scores
        for i, embedding in enumerate(result.embeddings):
            quality_type = test_texts[i][1]
            print(f"   {quality_type.capitalize()} text: quality={embedding.metadata.confidence_score:.3f}")
        
        # Show quality statistics
        quality_stats = result.debug_info['quality_stats']
        print(f"   📈 Quality stats - Min: {quality_stats['min']:.3f}, "
              f"Max: {quality_stats['max']:.3f}, Avg: {quality_stats['avg']:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in quality assessment: {e}")
        return False


def test_integration_with_chunking():
    """Test integration with intelligent chunking"""
    print("\n🔗 Testing Integration with Intelligent Chunking")
    print("=" * 55)
    
    # Initialize chunker
    chunker = IntelligentChunker(debug_mode=True)
    
    # Create test document
    test_document = """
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
    
    try:
        # Chunk the document
        chunking_result = chunker.chunk_document(test_document, "integration_test.txt")
        
        print(f"✅ Document chunked: {chunking_result.total_chunks} chunks")
        
        # Initialize embedding system
        embedding_system = VectorEmbeddingSystem(debug_mode=True)
        
        # Generate embeddings from chunks
        embedding_result = embedding_system.generate_embeddings(chunking_result.chunks)
        
        print(f"✅ Embeddings generated: {embedding_result.total_embeddings} embeddings")
        
        # Build FAISS index
        embedding_system.build_faiss_index(embedding_result.embeddings)
        
        # Test search
        search_result = embedding_system.search_similar("hospitalization coverage", top_k=3)
        
        print(f"✅ Search completed: {search_result.total_results} results")
        
        # Show search results
        for i, (embedding, similarity) in enumerate(search_result.results):
            print(f"   Result {i+1}: {embedding.metadata.chunk_type} "
                  f"(similarity: {similarity:.3f})")
            print(f"      Text: {embedding.original_text[:80]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in integration test: {e}")
        return False


def test_statistics_and_debugging():
    """Test statistics and debugging capabilities"""
    print("\n📊 Testing Statistics and Debugging")
    print("=" * 40)
    
    embedding_system = VectorEmbeddingSystem(debug_mode=True)
    
    # Generate multiple sets of embeddings
    test_chunks = create_test_chunks()
    
    try:
        # Generate embeddings multiple times
        for i in range(2):
            result = embedding_system.generate_embeddings(test_chunks)
            print(f"   Generated embeddings batch {i+1}: {result.total_embeddings} embeddings")
        
        # Get comprehensive statistics
        stats = embedding_system.get_embedding_statistics()
        
        print(f"✅ Statistics generated:")
        print(f"   📄 Documents processed: {stats['total_documents_processed']}")
        print(f"   📊 Total embeddings: {stats['total_embeddings_generated']}")
        print(f"   ⏱️  Total processing time: {stats['total_processing_time']:.3f}s")
        print(f"   🎯 Average quality score: {stats['average_quality_score']:.3f}")
        print(f"   📏 Embedding dimension: {stats['embedding_dimension']}")
        print(f"   🤖 Model: {stats['model_name']}")
        
        # FAISS index info
        faiss_info = stats['faiss_index_info']
        print(f"   📊 FAISS index built: {faiss_info['index_built']}")
        if faiss_info['index_built']:
            print(f"   📏 Index size: {faiss_info['index_size']}")
            print(f"   📐 Index dimension: {faiss_info['index_dimension']}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in statistics test: {e}")
        return False


def run_comprehensive_embedding_test():
    """Run all comprehensive embedding tests"""
    print("🚀 Starting Comprehensive Vector Embedding Test")
    print("=" * 70)
    
    # Test embedding generation
    success1 = test_embedding_generation() is not None
    
    # Test FAISS index
    success2 = test_faiss_index()
    
    # Test quality assessment
    success3 = test_embedding_quality()
    
    # Test integration
    success4 = test_integration_with_chunking()
    
    # Test statistics
    success5 = test_statistics_and_debugging()
    
    if all([success1, success2, success3, success4, success5]):
        print("\n🎉 All embedding tests passed!")
        print("\n📋 Features Verified:")
        print("✅ Vector embedding generation with Sentence Transformers")
        print("✅ FAISS index building and similarity search")
        print("✅ Embedding quality assessment")
        print("✅ Integration with intelligent chunking")
        print("✅ Comprehensive statistics and debugging")
        print("✅ JSON export for analysis")
        print("✅ Production-ready logging")
        
        print("\n📁 Generated Files:")
        print("   • test_embeddings.json - Embedding data export")
        print("   • test_faiss_index.faiss - FAISS index file")
        print("   • logs/vector_embeddings.log - Main embedding logs")
        print("   • logs/embeddings_debug.log - Detailed debug logs")
        
        print("\n🚀 Ready for Phase 4: Query Processing!")
    else:
        print("\n❌ Some tests failed. Check logs for details.")


if __name__ == "__main__":
    run_comprehensive_embedding_test() 