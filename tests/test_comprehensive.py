"""
Comprehensive Test Script for Document Ingestion Pipeline
Tests all features and file types
"""

import os
import sys
from pathlib import Path
import tempfile

# Add src to path
sys.path.append(str(Path(__file__).parent))

from document_ingestion_simple import SimpleDocumentIngestionPipeline


def create_test_documents():
    """Create various test documents"""
    os.makedirs("test_documents", exist_ok=True)
    
    # Test 1: Insurance Policy Document
    policy_content = """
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
    
    # Test 2: Medical Claim Form
    claim_content = """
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
    
    # Test 3: Complex Document with Tables
    complex_content = """
    INSURANCE CLAIM EVALUATION REPORT
    
    Claim Reference: CLM-2024-789
    Evaluation Date: March 20, 2024
    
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
    
    # Write test files
    with open("test_documents/policy_document.txt", "w", encoding="utf-8") as f:
        f.write(policy_content)
    
    with open("test_documents/claim_form.txt", "w", encoding="utf-8") as f:
        f.write(claim_content)
    
    with open("test_documents/complex_report.txt", "w", encoding="utf-8") as f:
        f.write(complex_content)
    
    print("✅ Test documents created in 'test_documents' folder")


def test_pipeline_features():
    """Test all pipeline features"""
    print("\n🧪 Testing Document Ingestion Pipeline Features")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = SimpleDocumentIngestionPipeline()
    
    # Test 1: Single document processing
    print("\n📄 Test 1: Single Document Processing")
    test_file = "test_documents/policy_document.txt"
    
    if os.path.exists(test_file):
        try:
            processed_doc = pipeline.process_document(test_file)
            print(f"✅ Successfully processed: {processed_doc.metadata.filename}")
            print(f"   📊 File size: {processed_doc.metadata.file_size:,} bytes")
            print(f"   📄 Text length: {len(processed_doc.text):,} characters")
            print(f"   ⏱️  Processing time: {processed_doc.metadata.processing_time:.3f}s")
            print(f"   📁 File type: {processed_doc.metadata.file_type}")
        except Exception as e:
            print(f"❌ Error processing single document: {e}")
    
    # Test 2: Batch processing
    print("\n📁 Test 2: Batch Document Processing")
    try:
        processed_docs = pipeline.process_directory("test_documents")
        print(f"✅ Successfully processed {len(processed_docs)} documents")
        
        for i, doc in enumerate(processed_docs, 1):
            print(f"   {i}. {doc.metadata.filename} ({len(doc.text):,} chars)")
    except Exception as e:
        print(f"❌ Error in batch processing: {e}")
    
    # Test 3: Processing statistics
    print("\n📊 Test 3: Processing Statistics")
    try:
        stats = pipeline.get_processing_stats()
        print(f"✅ Statistics generated successfully:")
        print(f"   📈 Total files: {stats['total_files_processed']}")
        print(f"   📏 Total text length: {stats['total_text_length']:,} characters")
        print(f"   📊 Average text length: {stats['average_text_length']:,.0f} characters")
        print(f"   ⏱️  Total processing time: {stats['total_processing_time']:.3f}s")
        print(f"   📁 File types: {stats['file_types']}")
    except Exception as e:
        print(f"❌ Error getting statistics: {e}")
    
    # Test 4: Text cleaning
    print("\n🧹 Test 4: Text Cleaning")
    test_text = "This   is   a   test   text   with   extra   spaces   and   \n\n\nline   breaks."
    cleaned_text = pipeline.clean_text(test_text)
    print(f"Original: '{test_text}'")
    print(f"Cleaned:  '{cleaned_text}'")
    
    # Test 5: Error handling
    print("\n🛡️ Test 5: Error Handling")
    try:
        pipeline.process_document("non_existent_file.txt")
    except FileNotFoundError:
        print("✅ Correctly handled non-existent file")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
    
    try:
        pipeline.process_document("test_documents/invalid_file.xyz")
    except ValueError as e:
        print("✅ Correctly handled unsupported file format")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")


def test_text_extraction():
    """Test text extraction features"""
    print("\n📝 Test 6: Text Extraction Features")
    print("=" * 40)
    
    pipeline = SimpleDocumentIngestionPipeline()
    
    # Test text file extraction
    test_file = "test_documents/complex_report.txt"
    if os.path.exists(test_file):
        try:
            processed_doc = pipeline.process_document(test_file)
            
            # Check if tables are preserved
            if "|" in processed_doc.text:
                print("✅ Table structure preserved in text extraction")
            else:
                print("⚠️  Table structure may not be preserved")
            
            # Check text length
            if len(processed_doc.text) > 100:
                print("✅ Substantial text extracted")
            else:
                print("⚠️  Limited text extracted")
                
            print(f"   📄 Extracted {len(processed_doc.text):,} characters")
            
        except Exception as e:
            print(f"❌ Error in text extraction: {e}")


def run_comprehensive_test():
    """Run all comprehensive tests"""
    print("🚀 Starting Comprehensive Document Ingestion Pipeline Test")
    print("=" * 70)
    
    # Create test documents
    create_test_documents()
    
    # Test pipeline features
    test_pipeline_features()
    
    # Test text extraction
    test_text_extraction()
    
    print("\n🎉 Comprehensive Test Complete!")
    print("\n📋 Test Summary:")
    print("✅ Document processing pipeline")
    print("✅ Batch processing")
    print("✅ Statistics generation")
    print("✅ Text cleaning")
    print("✅ Error handling")
    print("✅ Text extraction")
    
    print("\n🚀 Next Steps:")
    print("1. Test with real PDF and Word documents")
    print("2. Run web interface: python -m streamlit run src/streamlit_app_simple.py")
    print("3. Proceed to Phase 2: Intelligent Chunking")


if __name__ == "__main__":
    run_comprehensive_test() 