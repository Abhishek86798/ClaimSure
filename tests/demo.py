"""
Demo Script for Document Ingestion Pipeline
Showcases the system capabilities with real examples
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from document_ingestion_simple import SimpleDocumentIngestionPipeline


def demo_insurance_processing():
    """Demo the insurance document processing capabilities"""
    print("🎯 LLM Document Processing System - Demo")
    print("=" * 50)
    print("Processing insurance documents for claim evaluation...\n")
    
    # Initialize pipeline
    pipeline = SimpleDocumentIngestionPipeline()
    
    # Process test documents
    test_dir = "test_documents"
    if os.path.exists(test_dir):
        print("📁 Processing insurance documents...")
        
        try:
            processed_docs = pipeline.process_directory(test_dir)
            
            print(f"\n✅ Successfully processed {len(processed_docs)} documents:")
            print("-" * 40)
            
            for i, doc in enumerate(processed_docs, 1):
                print(f"{i}. {doc.metadata.filename}")
                print(f"   📄 Type: {doc.metadata.file_type}")
                print(f"   📏 Size: {doc.metadata.file_size:,} bytes")
                print(f"   📝 Text: {len(doc.text):,} characters")
                print(f"   ⏱️  Time: {doc.metadata.processing_time:.3f}s")
                
                # Show a preview of the content
                preview = doc.text[:100] + "..." if len(doc.text) > 100 else doc.text
                print(f"   📋 Preview: {preview}")
                print()
            
            # Show processing statistics
            stats = pipeline.get_processing_stats()
            print("📊 Processing Statistics:")
            print(f"   📈 Total files: {stats['total_files_processed']}")
            print(f"   📏 Total text: {stats['total_text_length']:,} characters")
            print(f"   📊 Average length: {stats['average_text_length']:,.0f} characters")
            print(f"   ⏱️  Total time: {stats['total_processing_time']:.3f}s")
            print(f"   📁 File types: {stats['file_types']}")
            
            # Demonstrate text analysis
            print("\n🔍 Text Analysis:")
            print("-" * 30)
            
            for doc in processed_docs:
                # Count key insurance terms
                insurance_terms = ['policy', 'claim', 'coverage', 'hospital', 'surgery', 'amount']
                term_counts = {}
                
                text_lower = doc.text.lower()
                for term in insurance_terms:
                    term_counts[term] = text_lower.count(term)
                
                print(f"\n📄 {doc.metadata.filename}:")
                for term, count in term_counts.items():
                    if count > 0:
                        print(f"   • '{term}': {count} occurrences")
            
            print("\n🎉 Demo Complete!")
            print("\n💡 This demonstrates:")
            print("   ✅ Multi-format document processing")
            print("   ✅ Text extraction and cleaning")
            print("   ✅ Metadata extraction")
            print("   ✅ Batch processing capabilities")
            print("   ✅ Processing statistics")
            print("   ✅ Error handling")
            
            print("\n🚀 Ready for Phase 2: Intelligent Chunking!")
            
        except Exception as e:
            print(f"❌ Error during demo: {e}")
    else:
        print("❌ Test documents not found. Run the test script first.")


if __name__ == "__main__":
    demo_insurance_processing() 