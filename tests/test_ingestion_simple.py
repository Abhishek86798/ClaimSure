"""
Test script for simplified document ingestion pipeline
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from document_ingestion_simple import SimpleDocumentIngestionPipeline


def create_sample_documents():
    """Create sample documents for testing"""
    os.makedirs("sample_documents", exist_ok=True)
    
    # Create a sample PDF content (you would normally have actual PDF files)
    sample_pdf_content = """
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
    
    # Create a sample Word document content
    sample_word_content = """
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
    
    # Write sample content to files
    with open("sample_documents/sample_policy.txt", "w", encoding="utf-8") as f:
        f.write(sample_pdf_content)
    
    with open("sample_documents/sample_claim.txt", "w", encoding="utf-8") as f:
        f.write(sample_word_content)
    
    print("Sample documents created in 'sample_documents' folder")
    print("Note: These are text files. For real testing, you need actual PDF and Word files.")


def test_document_ingestion():
    """Test the simplified document ingestion pipeline"""
    print("🧪 Testing Simplified Document Ingestion Pipeline")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = SimpleDocumentIngestionPipeline()
    
    # Create sample documents
    create_sample_documents()
    
    # Test processing a text file (simulating document processing)
    test_file = "sample_documents/sample_policy.txt"
    
    if os.path.exists(test_file):
        try:
            # Process the document using our pipeline
            processed_doc = pipeline.process_document(test_file)
            
            print(f"✅ Successfully processed: {processed_doc.metadata.filename}")
            print(f"📄 Text length: {len(processed_doc.text)} characters")
            print(f"⏱️  Processing time: {processed_doc.metadata.processing_time:.2f}s")
            print(f"📊 File size: {processed_doc.metadata.file_size} bytes")
            print(f"📁 File type: {processed_doc.metadata.file_type}")
            print(f"📄 Pages: {processed_doc.metadata.page_count}")
            
            # Show a preview of the extracted text
            print("\n📝 Text Preview (first 300 characters):")
            print("-" * 60)
            print(processed_doc.text[:300] + "...")
            print("-" * 60)
            
            # Test processing statistics
            stats = pipeline.get_processing_stats()
            print(f"\n📊 Processing Statistics:")
            print(f"   Total files processed: {stats['total_files_processed']}")
            print(f"   Total text length: {stats['total_text_length']:,} characters")
            print(f"   Average text length: {stats['average_text_length']:,.0f} characters")
            print(f"   Total processing time: {stats['total_processing_time']:.2f}s")
            print(f"   Average processing time: {stats['average_processing_time']:.2f}s")
            
        except Exception as e:
            print(f"❌ Error processing test file: {e}")
    else:
        print("❌ No test file found")
    
    print("\n📋 Pipeline Features:")
    print("✅ PDF text extraction with pdfplumber")
    print("✅ Word document processing with python-docx")
    print("✅ Text file processing")
    print("✅ Table extraction from PDFs and Word docs")
    print("✅ Text cleaning and normalization")
    print("✅ Metadata extraction")
    print("✅ Processing statistics")
    print("✅ Batch directory processing")
    print("✅ Error handling and logging")
    
    print("\n🚀 Next Steps:")
    print("1. Install dependencies: pip install -r requirements_simple.txt")
    print("2. Run web interface: streamlit run src/streamlit_app_simple.py")
    print("3. Test with real PDF and Word documents")


if __name__ == "__main__":
    test_document_ingestion() 