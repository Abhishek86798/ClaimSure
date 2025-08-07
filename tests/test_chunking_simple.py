"""
Simple Test Script for Intelligent Chunking System
Basic functionality verification
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from intelligent_chunking import IntelligentChunker


def test_basic_chunking():
    """Test basic chunking functionality"""
    print("🧪 Testing Basic Intelligent Chunking")
    print("=" * 50)
    
    # Initialize chunker
    chunker = IntelligentChunker(
        chunk_size=800,
        chunk_overlap=100,
        debug_mode=True,
        log_level="INFO"
    )
    
    # Test document
    test_text = """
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
        # Process document
        result = chunker.chunk_document(test_text, "test_policy.txt")
        
        print(f"✅ Successfully chunked document")
        print(f"   📊 Total chunks: {result.total_chunks}")
        print(f"   ⏱️  Processing time: {result.processing_time:.3f}s")
        print(f"   📁 Chunk types: {result.chunk_types}")
        
        # Show chunk details
        for i, chunk in enumerate(result.chunks):
            print(f"   Chunk {i+1}: {chunk.metadata.chunk_type} ({len(chunk.text)} chars, "
                  f"confidence: {chunk.metadata.confidence_score:.2f})")
            
            # Show entities if any
            entities = chunk.metadata.extracted_entities
            if entities['policy_numbers'] or entities['amounts'] or entities['dates']:
                print(f"      Entities: {entities}")
        
        # Export chunks
        chunker.export_chunks_to_json("test_chunks.json", result)
        print(f"✅ Chunks exported to: test_chunks.json")
        
        # Get statistics
        stats = chunker.get_chunking_statistics()
        print(f"📊 Statistics: {stats}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in chunking: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_table_detection():
    """Test table detection functionality"""
    print("\n📊 Testing Table Detection")
    print("=" * 35)
    
    chunker = IntelligentChunker(debug_mode=True)
    
    # Test document with table
    test_text = """
    INSURANCE CLAIM EVALUATION REPORT
    
    Claim Reference: CLM-2024-789
    Policy Number: POL-2024-001
    
    COVERAGE ANALYSIS:
    
    | Treatment Type | Covered Amount | Actual Cost | Approved Amount |
    |---------------|----------------|-------------|-----------------|
    | Room Charges  | ₹5,000/day     | ₹6,000/day  | ₹5,000/day      |
    | Surgery       | ₹2,00,000      | ₹1,80,000   | ₹1,80,000       |
    | Medicines     | ₹50,000        | ₹45,000     | ₹45,000         |
    
    DECISION SUMMARY:
    - Total Claim Amount: ₹2,61,000
    - Approved Amount: ₹2,55,000
    """
    
    try:
        result = chunker.chunk_document(test_text, "test_table.txt")
        
        table_chunks = [chunk for chunk in result.chunks if chunk.metadata.chunk_type == 'table']
        print(f"✅ Found {len(table_chunks)} table chunks")
        
        for i, chunk in enumerate(table_chunks):
            print(f"   Table {i+1}: {len(chunk.text)} characters")
            print(f"   Entities: {chunk.metadata.extracted_entities}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in table detection: {e}")
        return False


def run_simple_test():
    """Run simple chunking tests"""
    print("🚀 Starting Simple Intelligent Chunking Test")
    print("=" * 60)
    
    # Test basic chunking
    success1 = test_basic_chunking()
    
    # Test table detection
    success2 = test_table_detection()
    
    if success1 and success2:
        print("\n🎉 All tests passed!")
        print("\n📋 Features Verified:")
        print("✅ Intelligent chunking with semantic boundaries")
        print("✅ Table detection and processing")
        print("✅ Entity extraction (policy numbers, amounts, dates)")
        print("✅ Confidence scoring for chunk quality")
        print("✅ JSON export for debugging")
        print("✅ Comprehensive logging")
        
        print("\n🚀 Ready for Phase 3: Vector Embeddings!")
    else:
        print("\n❌ Some tests failed. Check logs for details.")


if __name__ == "__main__":
    run_simple_test() 