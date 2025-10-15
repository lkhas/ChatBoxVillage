import streamlit as st
import openai
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document
from langchain.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain.schema import HumanMessage, AIMessage
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.prompts import MessagesPlaceholder
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader, TextLoader,UnstructuredWordDocumentLoader
from langchain.schema import Document
import os

import tempfile
import pandas as pd
from typing import List, Tuple
import io
import json
from pathlib import Path



from dotenv import load_dotenv
load_dotenv()

# gemini_api_key = genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Configure the Gemini API with your API key
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY not found. Please set it in your environment or .env file.")

genai.configure(api_key=gemini_api_key)

# Set page configuration
st.set_page_config(
    page_title="SDG Excel Mapper",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    
    .chat-container {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .user-message {
        background-color: #234c6b;
        padding: 0.8rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #2196f3;
    }
    
    .bot-message {
        background-color: #544056;
        padding: 0.8rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #9c27b0;
    }
    
    .upload-section {
        background-color: #3f4a54;
        padding: 1rem;
        border-radius: 10px;
        border: 2px dashed #4CAF50;
        margin: 1rem 0;
    }
    
    .status-success {
        color: #4CAF50;
        font-weight: bold;
    }
    
    .status-error {
        color: #f44336;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

import os
import streamlit as st
from pathlib import Path

def load_sdg_framework_knowledge():
    """Load SDG framework knowledge ONLY for mapping purposes"""
    framework_docs_path = Path("default_knowledge")
    framework_documents = []
    
    try:
        if not framework_docs_path.exists():
            framework_docs_path.mkdir(exist_ok=True)
            return []
        
        # Process SDG framework PDFs
        for file_path in framework_docs_path.glob("*.pdf"):
            try:
                documents = process_pdf_file(file_path)
                if documents:
                    for doc in documents:
                        doc.metadata.update({
                            "source_type": "sdg_framework",
                            "file_name": file_path.name,
                            "knowledge_type": "UN_SDG_Framework",
                            "usage": "mapping_only"  # Key: Only for mapping
                        })
                    framework_documents.extend(documents)
            except Exception as e:
                continue
        
        # Process framework TXT files
        for file_path in framework_docs_path.glob("*.txt"):
            try:
                documents = process_txt_file(file_path)
                if documents:
                    for doc in documents:
                        doc.metadata.update({
                            "source_type": "sdg_framework",
                            "file_name": file_path.name,
                            "knowledge_type": "UN_SDG_Framework",
                            "usage": "mapping_only"
                        })
                    framework_documents.extend(documents)
            except Exception as e:
                continue
                
    except Exception as e:
        pass
    
    return framework_documents

def process_pdf_file(file_path):
    """Process a PDF file from file path"""
    try:
        import PyPDF2
        from langchain.schema import Document
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        
        documents = []
        
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            
            for page_num, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                text += page_text
        
        if text.strip():
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            
            chunks = text_splitter.split_text(text)
            
            for i, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": str(file_path),
                        "chunk_id": f"chunk_{i+1}",
                        "file_type": "pdf"
                    }
                )
                documents.append(doc)
        
        return documents
    except Exception as e:
        return []

def process_txt_file(file_path):
    """Process a TXT file from file path"""
    try:
        from langchain.schema import Document
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()
        
        if text.strip():
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            
            chunks = text_splitter.split_text(text)
            documents = []
            
            for i, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": str(file_path),
                        "chunk_id": f"chunk_{i+1}",
                        "file_type": "txt"
                    }
                )
                documents.append(doc)
            
            return documents
        return []
    except Exception as e:
        return []

def initialize_sdg_mapping_store(gemini_api_key):
    """Initialize SDG framework knowledge for mapping purposes only"""
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from langchain.vectorstores import FAISS
       
        
        framework_documents = load_sdg_framework_knowledge()
        
        if not framework_documents:
            return None
        
    #    Pass the API key explicitly to the embeddings model
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=gemini_api_key)
        mapping_store = FAISS.from_documents(framework_documents, embeddings)
        
        return mapping_store
    except Exception as e:
        return None

def process_excel_for_mapping(uploaded_file, text_column, gemini_api_key):
    """Process uploaded Excel file for SDG mapping"""
    try:
        # Read Excel file
        df = pd.read_excel(uploaded_file)
        
        # Validate that the specified column exists
        if text_column not in df.columns:
            st.error(f"Column '{text_column}' not found in Excel file. Available columns: {list(df.columns)}")
            return None, None
        
        # Add timestamp
        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
        # Add new columns for mapping results
        df['Mapped_SDG'] = ""
        df['Reason_for_Reference'] = ""
        df['Final_Prompt'] = ""
        df['Processing_DateTime'] = current_time
        
        return df, text_column
        
    except Exception as e:
        st.error(f"Error processing Excel file: {str(e)}")
        return None, None

def map_single_interview_to_sdg(interview_text, mapping_store, gemini_api_key):
    """Map a single interview text to SDG goals using framework knowledge"""
    try:
        from langchain.schema import HumanMessage
        
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.2,
            google_api_key=gemini_api_key,
            convert_system_message_to_human=True
        )
        
        # Get SDG framework knowledge for mapping
        sdg_retriever = mapping_store.as_retriever(search_type="similarity", search_kwargs={"k": 12})
        
        # Search for general SDG information
        sdg_docs = sdg_retriever.get_relevant_documents("sustainable development goals targets indicators")
        sdg_knowledge = "\n\n".join([doc.page_content for doc in sdg_docs])
        
        # Get framework research for domain classification
        framework_docs = sdg_retriever.get_relevant_documents("AWESOME Framework components")
        framework_knowledge = "\n\n".join([doc.page_content for doc in framework_docs])
        
        # Create mapping prompt for single interview
        mapping_prompt = f"""
You are an expert SDG mapping specialist. Analyze the following interview text and map it to relevant UN Sustainable Development Goals using the AWESOME Framework.

**INTERVIEW TEXT TO ANALYZE:**
{interview_text}

**SDG FRAMEWORK KNOWLEDGE:**
{sdg_knowledge}

**AWESOME FRAMEWORK KNOWLEDGE:**
{framework_knowledge}

**INSTRUCTIONS:**
1. Identify the most relevant SDG goals (maximum 3) with priority ranking
2. Provide clear reasoning based on SDG targets and indicators
3. Classify using AWESOME Framework dimensions and domains
4. Be concise but comprehensive

**OUTPUT FORMAT (provide ONLY the following structured response):**

**PRIMARY SDG MAPPING:**
SDG [Number]: [SDG Title] (Priority: High/Medium/Low)

**REASON FOR REFERENCE:**
[Clear explanation based on specific SDG targets and indicators - maximum 2 sentences]

**AWESOME FRAMEWORK CLASSIFICATION:**
Dimensions: [Relevant dimensions]
Domains: [Relevant domains]
Factor Type: [Type with brief explanation]

**CONFIDENCE LEVEL:** [High/Medium/Low]

Please provide the mapping analysis now:
"""
        
        # Generate mapping response
        response = llm.invoke([HumanMessage(content=mapping_prompt)])
        
        return response.content
        
    except Exception as e:
        return f"Error in mapping: {str(e)}"

def process_excel_rows_for_sdg_mapping(df, text_column, mapping_store, gemini_api_key):
    """Process each row in the Excel file for SDG mapping"""
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    total_rows = len(df)
    
    for index, row in df.iterrows():
        try:
            # Update progress
            progress = (index + 1) / total_rows
            progress_bar.progress(progress)
            status_text.text(f"Processing row {index + 1} of {total_rows}...")
            
            interview_text = str(row[text_column])
            
            # Skip empty cells
            if pd.isna(interview_text) or interview_text.strip() == "" or interview_text.lower() == "nan":
                df.at[index, 'Mapped_SDG'] = "No content to analyze"
                df.at[index, 'Reason_for_Reference'] = "Empty or invalid text"
                df.at[index, 'Final_Prompt'] = "Skipped due to empty content"
                continue
            
            # Get SDG mapping for this interview text
            mapping_result = map_single_interview_to_sdg(interview_text, mapping_store, gemini_api_key)
            
            # Parse the mapping result to extract components
            try:
                # Extract SDG mapping
                if "PRIMARY SDG MAPPING:" in mapping_result:
                    sdg_section = mapping_result.split("PRIMARY SDG MAPPING:")[1].split("**REASON FOR REFERENCE:**")[0].strip()
                    df.at[index, 'Mapped_SDG'] = sdg_section
                else:
                    df.at[index, 'Mapped_SDG'] = "Unable to identify specific SDG"
                
                # Extract reason
                if "**REASON FOR REFERENCE:**" in mapping_result:
                    reason_section = mapping_result.split("**REASON FOR REFERENCE:**")[1].split("**AWESOME FRAMEWORK CLASSIFICATION:**")[0].strip()
                    df.at[index, 'Reason_for_Reference'] = reason_section
                else:
                    df.at[index, 'Reason_for_Reference'] = "Reasoning not available"
                
                # Store full response as final prompt
                df.at[index, 'Final_Prompt'] = mapping_result
                
            except Exception as parse_error:
                # If parsing fails, store the raw result
                df.at[index, 'Mapped_SDG'] = "Mapping completed - see Final_Prompt for details"
                df.at[index, 'Reason_for_Reference'] = "See Final_Prompt for reasoning"
                df.at[index, 'Final_Prompt'] = mapping_result
            
        except Exception as e:
            df.at[index, 'Mapped_SDG'] = f"Error: {str(e)}"
            df.at[index, 'Reason_for_Reference'] = "Processing failed"
            df.at[index, 'Final_Prompt'] = f"Error occurred during processing: {str(e)}"
    
    progress_bar.progress(1.0)
    status_text.text("✅ Processing completed!")
    
    return df

def create_downloadable_excel(df, original_filename):
    """Create downloadable Excel file with timestamp"""
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # Create filename with timestamp
    base_name = original_filename.split('.')[0]
    new_filename = f"{base_name}_SDG_Mapped_{current_time}.xlsx"
    
    # Convert to Excel bytes
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='SDG_Mapped_Data')
    
    excel_data = output.getvalue()
    
    return excel_data, new_filename

def main():
    """Main function to run the Streamlit app"""
    
    st.set_page_config(
        page_title="SDG Excel Mapper",
        page_icon="🌍",
        layout="wide"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton > button {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #2a5298 0%, #1e3c72 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Page header
    st.markdown('''
    <div class="main-header">
        <h1>🌍 SDG Excel Mapper</h1>
        <p>Upload Excel file with interview data • Map each row to SDG goals using AWESOME Framework</p>
    </div>
    ''', unsafe_allow_html=True)
    
    # Initialize session state
    if 'sdg_mapping_store' not in st.session_state:
        st.session_state.sdg_mapping_store = None
    if 'sdg_mapping_initialized' not in st.session_state:
        st.session_state.sdg_mapping_initialized = False
    
    # Configure Gemini API
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        st.error("⚠️ GEMINI_API_KEY not found. Please set it in your environment or .env file.")
        return
    
    genai.configure(api_key=gemini_api_key)
    
    # Initialize SDG mapping knowledge
    if not st.session_state.sdg_mapping_initialized:
        with st.spinner("🔄 Initializing SDG mapping framework..."):
            mapping_store = initialize_sdg_mapping_store(gemini_api_key)
            if mapping_store:
                st.session_state.sdg_mapping_store = mapping_store
                st.session_state.sdg_mapping_initialized = True
                st.success("✅ SDG Framework loaded successfully!")
            else:
                st.warning("⚠️ Could not load SDG framework. Please ensure default_knowledge folder contains SDG documents.")
                return
    
    # Main interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Excel File Processing")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload Excel file with interview data",
            type=['xlsx', 'xls'],
            help="Upload an Excel file containing interview text in one of the columns"
        )
        
        if uploaded_file:
            try:
                # Preview the Excel file
                df_preview = pd.read_excel(uploaded_file)
                
                st.success(f"✅ File uploaded: {uploaded_file.name}")
                st.info(f"📊 Rows: {len(df_preview)} | Columns: {len(df_preview.columns)}")
                
                # Show column selection
                st.subheader("🔍 Select Interview Text Column")
                text_column = st.selectbox(
                    "Choose the column containing interview text:",
                    options=df_preview.columns.tolist(),
                    help="Select the column that contains the interview/text data to be mapped to SDGs"
                )
                
                # Show preview of selected column
                if text_column:
                    st.subheader("👁️ Preview of Selected Column")
                    preview_data = df_preview[text_column].head(3).tolist()
                    for i, text in enumerate(preview_data, 1):
                        with st.expander(f"Row {i} Preview"):
                            st.text_area(
                                f"Content:",
                                value=str(text)[:500] + "..." if len(str(text)) > 500 else str(text),
                                height=100,
                                disabled=True,
                                key=f"preview_{i}"
                            )
                
                # Processing button
                if st.button("🚀 Start SDG Mapping Process", type="primary", use_container_width=True):
                    if st.session_state.sdg_mapping_store:
                        
                        st.subheader("⚙️ Processing Status")
                        
                        # Process the Excel file
                        with st.spinner("Processing Excel file for SDG mapping..."):
                            df_processed, selected_column = process_excel_for_mapping(
                                uploaded_file, text_column, gemini_api_key
                            )
                        
                        if df_processed is not None:
                            st.success("✅ Excel file prepared for processing!")
                            
                            # Process each row
                            st.info("🔄 Starting SDG mapping for each row...")
                            df_final = process_excel_rows_for_sdg_mapping(
                                df_processed, 
                                selected_column, 
                                st.session_state.sdg_mapping_store, 
                                gemini_api_key
                            )
                            
                            # Show results
                            st.subheader("📋 Processing Results")
                            
                            # Summary statistics
                            col_a, col_b, col_c = st.columns(3)
                            with col_a:
                                st.metric("Total Rows", len(df_final))
                            with col_b:
                                mapped_count = len(df_final[~df_final['Mapped_SDG'].str.contains('Error|No content', na=False)])
                                st.metric("Successfully Mapped", mapped_count)
                            with col_c:
                                error_count = len(df_final[df_final['Mapped_SDG'].str.contains('Error', na=False)])
                                st.metric("Errors", error_count)
                            
                            # Show preview of results
                            st.subheader("🔍 Results Preview")
                            
                            # Display key columns
                            display_columns = [text_column, 'Mapped_SDG', 'Reason_for_Reference', 'Processing_DateTime']
                            available_columns = [col for col in display_columns if col in df_final.columns]
                            
                            st.dataframe(
                                df_final[available_columns].head(10),
                                use_container_width=True
                            )
                            
                            # Create download
                            excel_data, filename = create_downloadable_excel(df_final, uploaded_file.name)
                            
                            st.download_button(
                                label="📥 Download Processed Excel File",
                                data=excel_data,
                                file_name=filename,
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                use_container_width=True
                            )
                            
                            st.success(f"✅ Processing completed! Download your file: {filename}")
                    else:
                        st.error("❌ SDG mapping framework not available. Please refresh the page.")
            
            except Exception as e:
                st.error(f"❌ Error processing file: {str(e)}")
    
    with col2:
        st.subheader("ℹ️ Instructions")
        
        # Status indicators
        if st.session_state.get("sdg_mapping_initialized", False):
            st.success("✅ SDG Framework Ready")
        else:
            st.warning("⚠️ Loading SDG Framework...")
        
        # Instructions
        st.markdown("""
        **How to use:**
        
        1. **Upload Excel File**: Choose your Excel file containing interview data
        
        2. **Select Column**: Pick the column with interview/text content
        
        3. **Start Processing**: Click the mapping button to begin
        
        4. **Download Results**: Get your file with new columns:
           - `Mapped_SDG`: Primary SDG mapping
           - `Reason_for_Reference`: Explanation for mapping
           - `Final_Prompt`: Complete analysis
           - `Processing_DateTime`: Timestamp
        
        **Requirements:**
        - Excel file (.xlsx or .xls)
        - Text column with interview content
        - SDG framework documents in `default_knowledge/` folder
        
        **Output Features:**
        - Automatic timestamp in filename
        - Structured SDG mapping
        - AWESOME Framework classification
        - Error handling for empty cells
        - Progress tracking during processing
        """)
        
        # Technical info
        with st.expander("🔧 Technical Details"):
            st.markdown("""
            **Framework Sources:**
            - UN SDG documentation
            - AWESOME Framework components
            - Research framework domains
            
            **Processing:**
            - Row-by-row analysis
            - Priority ranking of SDGs
            - Confidence scoring
            - Error handling
            
            **Output Format:**
            - Original data preserved
            - New columns added
            - Timestamp included
            - Excel format maintained
            """)
        
        # Sample data format
        with st.expander("📝 Expected Excel Format"):
            sample_data = {
                'ID': [1, 2, 3],
                'Interview_Text': [
                    'The village lacks clean water access...',
                    'Education facilities are insufficient...',
                    'Healthcare services are limited...'
                ],
                'Date': ['2024-01-01', '2024-01-02', '2024-01-03']
            }
            sample_df = pd.DataFrame(sample_data)
            st.dataframe(sample_df, use_container_width=True)


if __name__ == "__main__":
    main()