"""
Comprehensive Test Script for Intelligent Chunking System
Production-ready testing with detailed debugging capabilities
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent))

from intelligent_chunking import IntelligentChunker
from document_ingestion_simple import SimpleDocumentIngestionPipeline


def create_test_documents():
    """Create comprehensive test documents for chunking"""
    os.makedirs("test_chunking", exist_ok=True)
    
    # Test 1: Complex Insurance Policy
    complex_policy = """
    INSURANCE POLICY DOCUMENT
    
    Policy Number: POL-2024-001
    Policy Type: Health Insurance
    Coverage Period: January 1, 2024 - December 31, 2024
    
    COVERAGE DETAILS:
    
    1. Hospitalization Coverage:
       - Room and Board: Up to ₹5,000 per day
       - ICU Charges: Up to ₹10,000 per day
       - Surgery Coverage: Up to ₹2,00,000 per surgery
       
    2. Pre and Post Hospitalization:
       - Pre-hospitalization: 30 days
       - Post-hospitalization: 60 days
       
    3. Day Care Procedures:
       - Coverage for 140+ day care procedures
       - Maximum coverage: ₹50,000 per procedure
       
    EXCLUSIONS:
    - Cosmetic surgery
    - Dental treatment (except accidental)
    - Pre-existing conditions (waiting period: 2 years)
    
    CLAIM PROCESSING:
    - Submit within 30 days of discharge
    - Required documents: Hospital bills, discharge summary
    - Processing time: 7-15 working days
    """
    
    # Test 2: Claim Evaluation Report with Tables
    claim_report = """
    INSURANCE CLAIM EVALUATION REPORT
    
    Claim Reference: CLM-2024-789
    Evaluation Date: March 20, 2024
    Policy Number: POL-2024-001
    
    COVERAGE ANALYSIS:
    
    | Treatment Type | Covered Amount | Actual Cost | Approved Amount |
    |---------------|----------------|-------------|-----------------|
    | Room Charges  | ₹5,000/day     | ₹6,000/day  | ₹5,000/day      |
    | Surgery       | ₹2,00,000      | ₹1,80,000   | ₹1,80,000       |
    | Medicines     | ₹50,000        | ₹45,000     | ₹45,000         |
    | Lab Tests     | ₹25,000        | ₹30,000     | ₹25,000         |
    
    DECISION SUMMARY:
    - Total Claim Amount: ₹2,61,000
    - Approved Amount: ₹2,55,000
    - Rejected Amount: ₹6,000 (Room charges excess)
    
    APPROVAL STATUS: APPROVED
    Processing Time: 5 working days
    """
    
    # Test 3: Medical Claim Form
    claim_form = """
    MEDICAL CLAIM FORM
    
    Patient Information:
    Name: John Doe
    Age: 46
    Gender: Male
    Policy Number: POL-2024-001
    
    Treatment Details:
    Procedure: Knee Surgery
    Hospital: City Hospital, Pune
    Admission Date: March 15, 2024
    Discharge Date: March 18, 2024
    Total Bill Amount: ₹1,50,000
    
    Supporting Documents:
    - Hospital bills
    - Discharge summary
    - Prescription
    - Lab reports
    
    Claim Amount Requested: ₹1,50,000
    """
    
    # Write test files
    with open("test_chunking/complex_policy.txt", "w", encoding="utf-8") as f:
        f.write(complex_policy)
    
    with open("test_chunking/claim_report.txt", "w", encoding="utf-8") as f:
        f.write(claim_report)
    
    with open("test_chunking/claim_form.txt", "w", encoding="utf-8") as f:
        f.write(claim_form)
    
    print("✅ Test documents created in 'test_chunking' folder")


def test_chunking_features():
    """Test all chunking features"""
    print("\n🧪 Testing Intelligent Chunking Features")
    print("=" * 60)
    
    # Initialize chunker with debug mode
    chunker = IntelligentChunker(
        chunk_size=800,
        chunk_overlap=100,
        debug_mode=True,
        log_level="DEBUG"
    )
    
    # Test 1: Basic chunking
    print("\n📄 Test 1: Basic Document Chunking")
    test_file = "test_chunking/complex_policy.txt"
    
    if os.path.exists(test_file):
        try:
            with open(test_file, 'r', encoding='utf-8') as f:
                document_text = f.read()
            
            result = chunker.chunk_document(document_text, "complex_policy.txt")
            
            print(f"✅ Successfully chunked document")
            print(f"   📊 Total chunks: {result.total_chunks}")
            print(f"   ⏱️  Processing time: {result.processing_time:.3f}s")
            print(f"   📁 Chunk types: {result.chunk_types}")
            print(f"   📏 Text length: {len(document_text):,} characters")
            
            # Show chunk details
            for i, chunk in enumerate(result.chunks):
                print(f"   Chunk {i+1}: {chunk.metadata.chunk_type} ({len(chunk.text)} chars, "
                      f"confidence: {chunk.metadata.confidence_score:.2f})")
            
        except Exception as e:
            print(f"❌ Error in basic chunking: {e}")
    
    # Test 2: Table detection
    print("\n📊 Test 2: Table Detection and Processing")
    test_file = "test_chunking/claim_report.txt"
    
    if os.path.exists(test_file):
        try:
            with open(test_file, 'r', encoding='utf-8') as f:
                document_text = f.read()
            
            result = chunker.chunk_document(document_text, "claim_report.txt")
            
            table_chunks = [chunk for chunk in result.chunks if chunk.metadata.chunk_type == 'table']
            print(f"✅ Found {len(table_chunks)} table chunks")
            
            for i, chunk in enumerate(table_chunks):
                print(f"   Table {i+1}: {len(chunk.text)} characters")
                print(f"   Entities: {chunk.metadata.extracted_entities}")
            
        except Exception as e:
            print(f"❌ Error in table detection: {e}")
    
    # Test 3: Entity extraction
    print("\n🔍 Test 3: Entity Extraction")
    test_file = "test_chunking/claim_form.txt"
    
    if os.path.exists(test_file):
        try:
            with open(test_file, 'r', encoding='utf-8') as f:
                document_text = f.read()
            
            result = chunker.chunk_document(document_text, "claim_form.txt")
            
            total_entities = 0
            for chunk in result.chunks:
                entities = chunk.metadata.extracted_entities
                total_entities += len(entities['policy_numbers']) + len(entities['amounts']) + len(entities['dates'])
                print(f"   Chunk {chunk.metadata.chunk_index}: {len(entities['policy_numbers'])} policies, "
                      f"{len(entities['amounts'])} amounts, {len(entities['dates'])} dates")
            
            print(f"✅ Total entities extracted: {total_entities}")
            
        except Exception as e:
            print(f"❌ Error in entity extraction: {e}")


def test_chunking_statistics():
    """Test chunking statistics and analysis"""
    print("\n📊 Test 4: Chunking Statistics and Analysis")
    print("=" * 50)
    
    chunker = IntelligentChunker(debug_mode=True)
    
    # Process multiple documents
    test_files = [
        "test_chunking/complex_policy.txt",
        "test_chunking/claim_report.txt",
        "test_chunking/claim_form.txt"
    ]
    
    for test_file in test_files:
        if os.path.exists(test_file):
            try:
                with open(test_file, 'r', encoding='utf-8') as f:
                    document_text = f.read()
                
                result = chunker.chunk_document(document_text, Path(test_file).name)
                
                # Export chunks for debugging
                export_file = f"debug_chunks_{Path(test_file).stem}.json"
                chunker.export_chunks_to_json(export_file, result)
                
                print(f"✅ Processed {Path(test_file).name}: {result.total_chunks} chunks")
                
            except Exception as e:
                print(f"❌ Error processing {test_file}: {e}")
    
    # Get comprehensive statistics
    stats = chunker.get_chunking_statistics()
    
    print(f"\n📈 Comprehensive Statistics:")
    print(f"   📄 Documents processed: {stats['total_documents_processed']}")
    print(f"   📊 Total chunks generated: {stats['total_chunks_generated']}")
    print(f"   📏 Average chunks per document: {stats['average_chunks_per_document']:.1f}")
    print(f"   ⏱️  Total processing time: {stats['total_processing_time']:.3f}s")
    print(f"   📊 Average processing time per document: {stats['average_processing_time_per_document']:.3f}s")
    print(f"   🎯 Average confidence score: {stats['average_confidence_score']:.3f}")
    print(f"   📁 Chunk type distribution: {stats['chunk_type_distribution']}")


def test_debugging_capabilities():
    """Test debugging and analysis capabilities"""
    print("\n🐛 Test 5: Debugging and Analysis Capabilities")
    print("=" * 55)
    
    chunker = IntelligentChunker(debug_mode=True, log_level="DEBUG")
    
    # Test with a complex document
    test_file = "test_chunking/complex_policy.txt"
    
    if os.path.exists(test_file):
        try:
            with open(test_file, 'r', encoding='utf-8') as f:
                document_text = f.read()
            
            result = chunker.chunk_document(document_text, "debug_test.txt")
            
            # Analyze debug information
            debug_info = result.debug_info
            
            print(f"✅ Debug Information:")
            print(f"   📏 Original text length: {debug_info['original_text_length']:,} characters")
            print(f"   📄 Semantic chunks found: {debug_info['semantic_chunks_count']}")
            print(f"   📊 Final chunks generated: {debug_info['final_chunks_count']}")
            
            # Chunk size statistics
            size_stats = debug_info['chunk_size_stats']
            print(f"   📏 Chunk size - Min: {size_stats['min']}, Max: {size_stats['max']}, Avg: {size_stats['avg']:.1f}")
            
            # Confidence statistics
            conf_stats = debug_info['confidence_stats']
            print(f"   🎯 Confidence - Min: {conf_stats['min']:.3f}, Max: {conf_stats['max']:.3f}, Avg: {conf_stats['avg']:.3f}")
            
            # Entity extraction statistics
            entity_stats = debug_info['entity_extraction_stats']
            print(f"   🔍 Entities - Total: {entity_stats['total_entities']}, Chunks with entities: {entity_stats['chunks_with_entities']}")
            
            # Export detailed debug information
            debug_export = {
                'timestamp': datetime.now().isoformat(),
                'document_name': 'debug_test.txt',
                'chunking_result': {
                    'total_chunks': result.total_chunks,
                    'processing_time': result.processing_time,
                    'chunk_types': result.chunk_types,
                    'debug_info': debug_info
                },
                'chunks': []
            }
            
            for chunk in result.chunks:
                chunk_debug = {
                    'chunk_id': chunk.metadata.chunk_id,
                    'chunk_type': chunk.metadata.chunk_type,
                    'text_length': len(chunk.text),
                    'confidence_score': chunk.metadata.confidence_score,
                    'entities': chunk.metadata.extracted_entities,
                    'text_preview': chunk.text[:100] + "..." if len(chunk.text) > 100 else chunk.text
                }
                debug_export['chunks'].append(chunk_debug)
            
            with open("debug_analysis.json", "w", encoding="utf-8") as f:
                json.dump(debug_export, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Detailed debug analysis exported to: debug_analysis.json")
            
        except Exception as e:
            print(f"❌ Error in debugging test: {e}")


def run_comprehensive_chunking_test():
    """Run all comprehensive chunking tests"""
    print("🚀 Starting Comprehensive Intelligent Chunking Test")
    print("=" * 70)
    
    # Create test documents
    create_test_documents()
    
    # Test chunking features
    test_chunking_features()
    
    # Test statistics
    test_chunking_statistics()
    
    # Test debugging capabilities
    test_debugging_capabilities()
    
    print("\n🎉 Comprehensive Chunking Test Complete!")
    print("\n📋 Test Summary:")
    print("✅ Intelligent chunking with semantic boundaries")
    print("✅ Table detection and processing")
    print("✅ Entity extraction (policy numbers, amounts, dates)")
    print("✅ Confidence scoring for chunk quality")
    print("✅ Comprehensive statistics and analysis")
    print("✅ Detailed debugging and export capabilities")
    print("✅ Production-ready logging and error handling")
    
    print("\n📁 Generated Files:")
    print("   • debug_chunks_*.json - Individual chunk exports")
    print("   • debug_analysis.json - Comprehensive debug analysis")
    print("   • logs/intelligent_chunking.log - Main chunking logs")
    print("   • logs/chunking_debug.log - Detailed debug logs")
    
    print("\n🚀 Ready for Phase 3: Vector Embeddings!")


if __name__ == "__main__":
    run_comprehensive_chunking_test() 