"""
Simplified Streamlit Web Interface for Document Ingestion Pipeline
"""

import streamlit as st
import os
import sys
from pathlib import Path
import tempfile
import time

# Add src to path
sys.path.append(str(Path(__file__).parent))

from document_ingestion_simple import SimpleDocumentIngestionPipeline


def main():
    st.set_page_config(
        page_title="Document Ingestion Pipeline",
        page_icon="📄",
        layout="wide"
    )
    
    st.title("📄 Document Ingestion Pipeline")
    st.markdown("**LLM-based Insurance Document Processing System**")
    
    # Sidebar
    st.sidebar.header("🔧 Configuration")
    
    # Initialize pipeline
    pipeline = SimpleDocumentIngestionPipeline()
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["📤 Upload Documents", "📊 Processing Stats", "🔍 Document Preview"])
    
    with tab1:
        st.header("Upload Documents")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Choose document files",
            type=['pdf', 'docx', 'doc', 'txt'],
            accept_multiple_files=True,
            help="Upload PDF, Word, or text documents for processing"
        )
        
        if uploaded_files:
            st.write(f"📁 **{len(uploaded_files)} files selected**")
            
            # Process files
            if st.button("🚀 Process Documents", type="primary"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                processed_docs = []
                
                for i, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Processing {uploaded_file.name}...")
                    
                    try:
                        # Save uploaded file to temporary location
                        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp_file:
                            tmp_file.write(uploaded_file.getvalue())
                            tmp_file_path = tmp_file.name
                        
                        # Process the document
                        processed_doc = pipeline.process_document(tmp_file_path)
                        processed_docs.append(processed_doc)
                        
                        # Clean up temporary file
                        os.unlink(tmp_file_path)
                        
                        st.success(f"✅ {uploaded_file.name} processed successfully")
                        
                    except Exception as e:
                        st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
                    
                    # Update progress
                    progress_bar.progress((i + 1) / len(uploaded_files))
                
                status_text.text("🎉 Processing complete!")
                
                # Store processed documents in session state
                st.session_state.processed_docs = processed_docs
                
                # Show summary
                if processed_docs:
                    st.subheader("📋 Processing Summary")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Files Processed", len(processed_docs))
                    
                    with col2:
                        total_chars = sum(len(doc.text) for doc in processed_docs)
                        st.metric("Total Characters", f"{total_chars:,}")
                    
                    with col3:
                        avg_chars = total_chars // len(processed_docs) if processed_docs else 0
                        st.metric("Avg Characters", f"{avg_chars:,}")
    
    with tab2:
        st.header("Processing Statistics")
        
        if hasattr(st.session_state, 'processed_docs') and st.session_state.processed_docs:
            stats = pipeline.get_processing_stats()
            
            # Display statistics
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Overall Stats")
                st.metric("Total Files", stats['total_files_processed'])
                st.metric("Total Text Length", f"{stats['total_text_length']:,}")
                st.metric("Avg Text Length", f"{stats['average_text_length']:,.0f}")
                st.metric("Total Processing Time", f"{stats['total_processing_time']:.2f}s")
                st.metric("Avg Processing Time", f"{stats['average_processing_time']:.2f}s")
            
            with col2:
                st.subheader("📁 File Types")
                for file_type, count in stats['file_types'].items():
                    st.metric(f"{file_type.upper()} Files", count)
            
            # Detailed document list
            st.subheader("📄 Processed Documents")
            for i, doc in enumerate(st.session_state.processed_docs):
                with st.expander(f"📄 {doc.metadata.filename}"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.write(f"**File Type:** {doc.metadata.file_type}")
                        st.write(f"**File Size:** {doc.metadata.file_size:,} bytes")
                        st.write(f"**Pages:** {doc.metadata.page_count}")
                    
                    with col2:
                        st.write(f"**Text Length:** {len(doc.text):,} chars")
                        st.write(f"**Processing Time:** {doc.metadata.processing_time:.2f}s")
                        st.write(f"**Created:** {doc.metadata.created_date.strftime('%Y-%m-%d') if doc.metadata.created_date else 'N/A'}")
                    
                    with col3:
                        # Show text preview
                        preview = doc.text[:200] + "..." if len(doc.text) > 200 else doc.text
                        st.text_area(f"Text Preview", preview, height=100, key=f"preview_{i}")
        else:
            st.info("📤 Upload and process documents to see statistics")
    
    with tab3:
        st.header("Document Preview")
        
        if hasattr(st.session_state, 'processed_docs') and st.session_state.processed_docs:
            # Document selector
            doc_names = [doc.metadata.filename for doc in st.session_state.processed_docs]
            selected_doc_name = st.selectbox("Select Document", doc_names)
            
            if selected_doc_name:
                selected_doc = next(doc for doc in st.session_state.processed_docs 
                                 if doc.metadata.filename == selected_doc_name)
                
                # Document metadata
                st.subheader("📋 Document Metadata")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Filename:** {selected_doc.metadata.filename}")
                    st.write(f"**File Type:** {selected_doc.metadata.file_type}")
                    st.write(f"**File Size:** {selected_doc.metadata.file_size:,} bytes")
                    st.write(f"**Pages:** {selected_doc.metadata.page_count}")
                
                with col2:
                    st.write(f"**Text Length:** {len(selected_doc.text):,} characters")
                    st.write(f"**Processing Time:** {selected_doc.metadata.processing_time:.2f}s")
                    st.write(f"**Created:** {selected_doc.metadata.created_date.strftime('%Y-%m-%d %H:%M') if selected_doc.metadata.created_date else 'N/A'}")
                    st.write(f"**Modified:** {selected_doc.metadata.modified_date.strftime('%Y-%m-%d %H:%M') if selected_doc.metadata.modified_date else 'N/A'}")
                
                # Full text display
                st.subheader("📝 Extracted Text")
                st.text_area("Document Content", selected_doc.text, height=400)
                
                # Download processed text
                st.download_button(
                    label="💾 Download Processed Text",
                    data=selected_doc.text,
                    file_name=f"{selected_doc.metadata.filename}_processed.txt",
                    mime="text/plain"
                )
        else:
            st.info("📤 Upload and process documents to preview them")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    ### 🛠️ Pipeline Features
    - **PDF Processing**: pdfplumber for text and table extraction
    - **Word Processing**: python-docx for .docx and .doc files
    - **Text Processing**: Plain text file support
    - **Text Cleaning**: Normalization and whitespace handling
    - **Metadata Extraction**: File info, timestamps, processing stats
    - **Batch Processing**: Handle multiple files efficiently
    - **Error Handling**: Robust error handling and logging
    """)


if __name__ == "__main__":
    main() 