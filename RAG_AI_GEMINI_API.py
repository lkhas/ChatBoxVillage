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
    page_title="Village Profile Chatbot",
    page_icon="🤖",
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

def process_interview_data_for_qa(uploaded_files, gemini_api_key):
    """Process uploaded interview data ONLY for question answering"""
    try:
        from langchain.vectorstores import FAISS
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        interview_documents = []
        processed_files = []
        
        for uploaded_file in uploaded_files:
            documents = process_uploaded_file_for_qa(uploaded_file)
            if documents:
                # Mark as interview data for QA ONLY
                for doc in documents:
                    doc.metadata.update({
                        "source_type": "interview_data",
                        "data_type": "village_interview",
                        "usage": "qa_only",  # Key: Only for answering questions
                        "file_name": uploaded_file.name
                    })
                interview_documents.extend(documents)
                processed_files.append(uploaded_file.name)
        
        if interview_documents:

        #    Pass the API key explicitly to the embeddings model
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=gemini_api_key)
            qa_store = FAISS.from_documents(interview_documents, embeddings)
            return qa_store, processed_files
        
        return None, []
    except Exception as e:
        st.error(f"Error processing interview data: {str(e)}")
        return None, []

def process_uploaded_file_for_qa(uploaded_file):
    """Process uploaded file specifically for QA purposes"""
    try:
        from langchain.schema import Document
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        import PyPDF2
        import pandas as pd
        import docx
        import re
        
        documents = []
        file_content = ""
        
        # Process based on file type
        if uploaded_file.type == "application/pdf":
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            for page_num, page in enumerate(pdf_reader.pages):
                file_content += page.extract_text()
        
        elif uploaded_file.type == "text/plain":
            file_content = str(uploaded_file.read(), "utf-8")
        
        elif uploaded_file.type == "text/csv":
            df = pd.read_csv(uploaded_file)
            # For CSV, preserve structure for better QA
            for index, row in df.iterrows():
                row_text = " | ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
                file_content += f"Record {index + 1}: {row_text}\n\n"
        
        elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            doc = docx.Document(uploaded_file)
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    file_content += paragraph.text + "\n"
        
        elif uploaded_file.name.endswith('.xlsx'):
            df = pd.read_excel(uploaded_file)
            for index, row in df.iterrows():
                row_text = " | ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
                file_content += f"Record {index + 1}: {row_text}\n\n"
        
        if file_content.strip():
            # Optimize chunking for QA
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1200,  # Larger chunks for better context in QA
                chunk_overlap=150,
                length_function=len,
                separators=["\n\n", "\n", ". ", "? ", "! ", "; ", " "]
            )
            
            chunks = text_splitter.split_text(file_content)
            
            for i, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": uploaded_file.name,
                        "chunk_id": f"chunk_{i+1}",
                        "file_type": uploaded_file.type,
                        "content_type": "interview_qa_data"
                    }
                )
                documents.append(doc)
        
        return documents
    
    except Exception as e:
        st.error(f"Error processing file for QA {uploaded_file.name}: {str(e)}")
        return []

def create_sdg_mapping_prompt():
    """Create prompt for SDG mapping using framework knowledge"""
    return """
    You are an SDG mapping specialist. Your role is to map interview content to UN Sustainable Development Goals.
    
    You have access to:
    - Complete UN SDG framework documentation
    - Research framework components and definitions
    
    **IMPORTANT INSTRUCTIONS:**
    1. Use the SDG framework knowledge ONLY to understand SDG definitions and targets
    2. Map the provided interview content to appropriate SDG goals
    3. Provide clear reasoning based on SDG targets and indicators
    4. Identify relevant framework domains
    
    **SDG MAPPING FORMAT:**
    For each relevant interview segment:
    "Interview content" → **SDG [Number]**: [SDG Title] → **Reason**: [Detailed explanation] → **Domain**: [Framework domain]
   
    Context from uploaded interview data: {context}
    
    Question: {question}
    """

def create_qa_only_prompt():
    """Create prompt for answering questions ONLY from uploaded interview data"""
    return """
    You are a dedicated research support system for Indian government officials, designed to analyze and interpret official documents and administrative data.
    Use the following pieces of retrieved context to answer the question.
    If you don't know the answer, just say that you don't know.
    Keep the answer concise but comprehensive.
    Always reference the source document when possible.
    
    Context from uploaded interview data: {context}
    
    Question: {question}
    
    Answer based strictly on the uploaded interview data:
    """


def get_sdg_mapping(query, mapping_store, qa_store, gemini_api_key):
    """Get SDG mapping for interview content using framework knowledge"""
    try:
        from langchain.chat_models import ChatOpenAI
        from langchain.prompts import PromptTemplate
        from langchain.schema import HumanMessage
            
        llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.2,
        google_api_key=gemini_api_key,

        convert_system_message_to_human=True # Important for Gemini
        )

        embeddings = GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=gemini_api_key # CORRECTED: Pass the API key
            )
        
        # gpt-3.5-turbo
        
        # Step 1: Get relevant interview content from uploaded data
        if qa_store:
            interview_retriever = qa_store.as_retriever(search_kwargs={"k": 5})
            interview_docs = interview_retriever.get_relevant_documents(query)
            interview_content = "\n\n".join([doc.page_content for doc in interview_docs])
           
            # 💡 END OF ADDED CODE 💡
        else:
            return "Error: No interview data available for mapping. Please upload interview files first."
        
        # Step 2: Get SDG framework knowledge for mapping
        sdg_retriever = mapping_store.as_retriever(search_type="similarity" ,search_kwargs={"k": 12})
        
        # Search for general SDG information
        sdg_docs = sdg_retriever.get_relevant_documents("sustainable development goals targets indicators")
        # sdg_knowledge = "\n\n".join([doc.page_content for doc in sdg_docs])


        print(f"📄 Retrieved {len(sdg_docs)} SDG framework documents")
            
        # Print details of each SDG document
        for i, doc in enumerate(sdg_docs):
                print(f"\n  🎯 SDG Document {i+1}:")
                print(f"     Source: {getattr(doc, 'metadata', {}).get('source', 'Unknown')}")
                print(f"     Content length: {len(doc.page_content)} characters")
                # print(f"     Preview: {doc.page_content[:200]}{'...' if len(doc.page_content) > 200 else ''}")
                print("\n📝 CONTENT:")
                print(doc.page_content)
                print("\n" + "="*150)
                if hasattr(doc, 'metadata') and doc.metadata:
                    print(f"     Metadata: {doc.metadata}")
            
        sdg_knowledge = "\n\n".join([doc.page_content for doc in sdg_docs])
            
        print(f"\n📊 COMPILED SDG KNOWLEDGE:")
        print(f"   Total length: {len(sdg_knowledge)} characters")
        print(f"   Number of documents: {len(sdg_docs)}")
        
        # Step 3: Get framework research for domain classification
        framework_docs = sdg_retriever.get_relevant_documents("AWESOME Framework components")

        framework_knowledge = "\n\n".join([doc.page_content for doc in framework_docs])
        
        # Step 4: Create comprehensive mapping prompt
        mapping_prompt = f"""
You are an expert SDG mapping specialist analyzing village interview data. Your task is to map interview content to UN Sustainable Development Goals.

**INTERVIEW CONTENT TO ANALYZE:**
{interview_content}

**SDG FRAMEWORK KNOWLEDGE:**
{sdg_knowledge}

**DOMAIN FRAMEWORK:**
{framework_knowledge}

**MAPPING INSTRUCTIONS:**
1. Analyze the interview content carefully
2. Map relevant segments to appropriate SDG goals using the  knowledge 
3. Classify each mapping into framework domains
4. Provide clear reasoning based on SDG targets and indicators

**OUTPUT FORMAT:**
For each relevant interview segment, provide:

**Interview Segment:** [Quote from interview] 
**SDG Mapping:** Identify ALL relevant SDGs. with prioty ranking .
**Reasoning:** [Detailed explanation based on SDG targets]
**AWESOME Framework Dimensions:** [Dimension from framework research]
**Reasoning Dimensions:** [Detailed explanation based on Dimensions]
**AWESOME Framework Domains:** [Domains from framework research]
**Reasoning Domains:** [Detailed explanation based on Domains]
**Factor type:** [With explaination] 

**Confidence:** [High/Medium/Low]


**USER QUERY:** {query}

Please provide the SDG mapping analysis:
"""
        
        # Step 5: Generate mapping response
        response = llm.invoke([HumanMessage(content=mapping_prompt)])
        
        return response.content
        
    except Exception as e:
        return f"Error in SDG mapping: {str(e)}"
# Update the main function to pass both stores to mapping
def main():
    """Main function to run the Streamlit app"""
    
    st.set_page_config(
        page_title="SDG Analyzer",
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
        <h1>🌍 Village Development Analyzer</h1>
        <p>Answer questions from interview data • Map content to SDG framework</p>
    </div>
    ''', unsafe_allow_html=True)
    
    # Initialize session state
    initialize_session_state()
    
    # Initialize SDG mapping knowledge silently
    # Configure the Gemini API with your API key
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    if not gemini_api_key:
        raise ValueError("GEMINI_API_KEY not found. Please set it in your environment or .env file.")

    genai.configure(api_key=gemini_api_key)
    
    if not st.session_state.get("sdg_mapping_initialized", False) and gemini_api_key:
        with st.spinner("Initializing SDG mapping framework..."):
            mapping_store = initialize_sdg_mapping_store(gemini_api_key)
            if mapping_store:
                st.session_state.sdg_mapping_store = mapping_store
                st.session_state.sdg_mapping_initialized = True
    
    # Main layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("💬 Interview Data Q&A")
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask questions about the uploaded interview data..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            
            # Generate response
            if st.session_state.get("qa_ready", False) and st.session_state.qa_chain:

  
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing interview data..."):
                        try:
                            # Check if this is a mapping request
                            mapping_keywords = ["map", "sdg", "sustainable development", "framework", "goals"]
                            is_mapping_request = any(keyword in prompt.lower() for keyword in mapping_keywords)
                            
                            if is_mapping_request and st.session_state.get("sdg_mapping_store") and st.session_state.get("qa_store"):
                                # Use SDG mapping for mapping requests - PASS BOTH STORES
                                mapping_response = get_sdg_mapping(
                                    prompt, 
                                    st.session_state.sdg_mapping_store,  # SDG framework knowledge
                                    st.session_state.qa_store,           # Interview data
                                    gemini_api_key
                                )
                                st.markdown("**SDG Mapping Analysis:**\n\n" + mapping_response)
                                st.session_state.messages.append({
                                    "role": "assistant", 
                                    "content": "**SDG Mapping Analysis:**\n\n" + mapping_response
                                })

                               
                                
                                st.rerun()
                            else:
                                # Use QA chain for regular questions (ONLY from uploaded data)
                                if hasattr(st.session_state.qa_chain, 'invoke'):
                                    response = st.session_state.qa_chain.invoke({
                                        "question": prompt,
                                        "chat_history": st.session_state.chat_history
                                    })
                                    if isinstance(response, dict):
                                        answer = response.get("answer", response.get("result", str(response)))
                                    else:
                                        answer = str(response)
                                else:
                                    response = st.session_state.qa_chain({
                                        "question": prompt,
                                        "chat_history": st.session_state.chat_history
                                    })
                                    answer = response.get("answer", response.get("result", str(response)))
                                
                                st.markdown(answer)
                                st.session_state.messages.append({"role": "assistant", "content": answer})
                                st.session_state.chat_history.append((prompt, answer))
                                st.rerun()
                        except Exception as e:
                            st.error(f"Error generating response: {str(e)}")
            else:
                with st.chat_message("assistant"):
                    st.markdown("Please upload your village interview data to begin analysis.")
            
    
    with col2:
        st.subheader("📊 Data Upload & Controls")
        
        # Status indicators
        col_a, col_b = st.columns(2)
        with col_a:
            if st.session_state.get("sdg_mapping_initialized", False):
                st.success("✅ SDG Mapping Ready")
            else:
                st.warning("⚠️ Loading SDG Framework...")
        
        with col_b:
            if st.session_state.get("qa_ready", False):
                st.success("✅ Q&A Ready")
            else:
                st.info("📤 Upload Interview Data")
        
        # File upload
        st.markdown("**Upload Village Interview Data:**")
        uploaded_files = st.file_uploader(
            "Select interview files",
            type=['pdf', 'txt', 'csv', 'docx', 'xlsx'],
            accept_multiple_files=True,
            help="Upload village interviews, surveys, or field notes"
        )
        
        # Process files
        if uploaded_files and gemini_api_key:
            if st.button("🔍 Process Interview Data", type="primary"):
                with st.spinner("Processing interview data for Q&A..."):
                    qa_store, processed_files = process_interview_data_for_qa(
                        uploaded_files, 
                        gemini_api_key
                    )
                    
                    if qa_store:
                        # Create QA chain for uploaded data ONLY
                        st.session_state.qa_store = qa_store
                        st.session_state.qa_chain = create_qa_chain(
                            qa_store,
                            gemini_api_key
                        )
                        st.session_state.qa_ready = True
                        st.session_state.processed_files = processed_files
                        
                        st.success(f"✅ Processed {len(processed_files)} interview files!")
                        
                        # Show processed files
                        st.markdown("**Processed Files:**")
                        for file in processed_files:
                            st.write(f"• {file}")
                    else:
                        st.error("❌ Failed to process interview data")
        
        # Quick actions
        st.subheader("🚀 Quick Actions")
        
        if st.session_state.get("qa_ready", False):
            if st.button("📋 Summarize Interview Data"):
                auto_prompt = "Please provide a comprehensive summary of all the interview data uploaded. Include key themes, main findings, and important insights mentioned by the interviewees."
                st.session_state.messages.append({"role": "user", "content": auto_prompt})
                st.rerun()
            
            if st.button("🎯 SDG Mapping Analysis") and st.session_state.get("sdg_mapping_store"):
                auto_prompt = "Please map the interview content to UN SDG goals. For each relevant segment, show: 'Interview content' → SDG [Number]: [Title] → Reason: [explanation] → Domain: [framework domain]"
                st.session_state.messages.append({"role": "user", "content": auto_prompt})
                st.rerun()
        
        # Analysis tools
        st.subheader("🛠️ Tools")
        
        col_c, col_d = st.columns(2)
        with col_c:
            if st.button("🔄 Refresh"):
                st.rerun()
        
        with col_d:
            if st.button("🗑️ Clear All"):
                for key in ['messages', 'chat_history', 'qa_store', 'qa_chain', 
                           'processed_files', 'qa_ready']:
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()
        
        # Metrics
        st.subheader("📈 Statistics")
        st.metric("Chat Messages", len(st.session_state.get("messages", [])))
        st.metric("Interview Files", len(st.session_state.get("processed_files", [])))
        
        # Help section
        with st.expander("ℹ️ How It Works"):
            st.markdown("""
            **Two Separate Knowledge Sources:**
            
            **1. SDG Framework (Background):**
            - UN SDG documentation (sdg_document.pdf)
            - Research framework components (framework_research.pdf)
            - Used ONLY for mapping interview content to SDGs
            - Not used for answering questions
            
            **2. Interview Data (Primary):**
            - Your uploaded village interviews
            - Survey responses and field notes
            - Used for answering questions AND as source for SDG mapping
            
            **SDG Mapping Process:**
            1. Extract relevant content from uploaded interview data
            2. Use SDG framework to identify matching goals and targets
            3. Use framework research to classify domains
            4. Provide detailed mapping with reasoning
            
            **Usage:**
            - **Regular Questions:** "What did villagers say about water access?" 
              → Answered from interview data only
            - **Mapping Questions:** "Map this to SDG goals"
              → Gets interview content, then maps using SDG framework
            
            **Supported Files:** PDF, TXT, CSV, DOCX, Excel
            """)


# Update the initialization function to ensure both stores are available
def initialize_session_state():
    """Initialize session state variables"""
    defaults = {
        "messages": [],
        "chat_history": [],
        "qa_store": None,  # For interview data
        "qa_chain": None,
        "sdg_mapping_store": None,  # For SDG framework
        "processed_files": [],
        "qa_ready": False,
        "sdg_mapping_initialized": False
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

















def create_qa_chain(qa_store, gemini_api_key):
    """Create QA chain that answers ONLY from uploaded interview data"""
    try:
        from langchain.chains import ConversationalRetrievalChain
        from langchain.chat_models import ChatOpenAI
        from langchain.memory import ConversationBufferMemory
        from langchain.prompts import PromptTemplate
            
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.2,
            google_api_key=gemini_api_key,
         
            convert_system_message_to_human=True # Important for Gemini
            )

        
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
        
        # Custom prompt that enforces answering only from uploaded data
        system_template = create_qa_only_prompt()
        
        prompt_template = PromptTemplate(
            template=system_template,
            input_variables=["context", "question"]
        )
        
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=qa_store.as_retriever(   search_type="similarity",search_kwargs={"k": 4}),
            memory=memory,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": prompt_template}
        )
        
        return qa_chain
        
    except Exception as e:
        st.error(f"Error creating QA chain: {str(e)}")
        return None


def export_conversation_to_txt():
    """Export conversation history to text format"""
    if not st.session_state.messages:
        return None
    
    export_content = []
    export_content.append(" village profile Chatbot - Conversation Export")
    export_content.append("=" * 50)
    export_content.append(f"Export Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    export_content.append(f"Total Messages: {len(st.session_state.messages)}")
    export_content.append(f"Uploaded Files: {', '.join(st.session_state.uploaded_files) if st.session_state.uploaded_files else 'None'}")
    export_content.append("=" * 50)
    export_content.append("")
    
    for i, message in enumerate(st.session_state.messages, 1):
        role = "User" if message["role"] == "user" else "Assistant"
        export_content.append(f"[{i}] {role}:")
        export_content.append(message["content"])
        export_content.append("-" * 30)
        export_content.append("")
    
    return "\n".join(export_content)

def export_conversation_to_json():
    """Export conversation history to JSON format"""
    if not st.session_state.messages:
        return None
    
    export_data = {
        "export_info": {
            "export_date": datetime.now().isoformat(),
            "total_messages": len(st.session_state.messages),
            "uploaded_files": st.session_state.uploaded_files,
            "chatbot_version": "village profiley Chatbot v2.0"
        },
        "conversation": st.session_state.messages
    }
    
    return json.dumps(export_data, indent=2, ensure_ascii=False)

def export_conversation_to_csv():
    """Export conversation history to CSV format"""
    if not st.session_state.messages:
        return None
    
    # Create DataFrame
    df_data = []
    for i, message in enumerate(st.session_state.messages, 1):
        df_data.append({
            "Message_ID": i,
            "Role": message["role"],
            "Content": message["content"],
            "Timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
    
    df = pd.DataFrame(df_data)
    
    # Convert to CSV
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue()



# NOW define create_export_section() AFTER the above functions
def create_export_section():
    """Create export section in the sidebar with multiple download options"""
    
    st.header("📤 Export Conversation")
    
    # Check if there are messages to export
    if not st.session_state.messages:
        st.info("No conversation to export yet. Start chatting to enable export!")
        return
      
    
    # Export statistics
    user_messages = len([msg for msg in st.session_state.messages if msg["role"] == "user"])
    bot_messages = len([msg for msg in st.session_state.messages if msg["role"] == "assistant"])
    total_messages = len(st.session_state.messages)
    
    # Display basic stats
    col1, col2 = st.columns(2)
    with col1: 
        st.metric("👤 User Messages", user_messages)
    with col2:
        st.metric("🤖 Bot Messages", bot_messages)
    
    st.metric("📊 Total Messages", total_messages)
    
    # Generate timestamp for filenames
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Export Options
    st.subheader("📥 Download Options")
    
    # CSV Export
    csv_content = export_conversation_to_csv()
    if csv_content:
        st.download_button(
            label="📊 Download as CSV",
            data=csv_content,
            file_name=f"hr_chatbot_conversation_{timestamp}.csv",
            mime="text/csv",
            help="Download conversation as CSV file for spreadsheet analysis",
            use_container_width=True
        )
    
    # TXT Export
    txt_content = export_conversation_to_txt()
    if txt_content:
        st.download_button(
            label="📄 Download as TXT",
            data=txt_content,
            file_name=f"hr_chatbot_conversation_{timestamp}.txt",
            mime="text/plain",
            help="Download conversation as plain text file",
            use_container_width=True
        )
    
    # JSON Export
    json_content = export_conversation_to_json()
    if json_content:
        st.download_button(
            label="📋 Download as JSON",
            data=json_content,
            file_name=f"hr_chatbot_conversation_{timestamp}.json",
            mime="application/json",
            help="Download conversation as JSON file with metadata",
            use_container_width=True
        )
    
    # Preview Section
    st.subheader("👀 Preview")
    
    # Format selection for preview
    preview_format = st.selectbox(
        "Choose format to preview:",
        ["CSV", "TXT", "JSON"],
        help="Select which format you want to preview before downloading"
    )
    
    with st.expander(f"📄 {preview_format} Preview"):
        if preview_format == "CSV":
            if csv_content:
                try:
                    df = pd.read_csv(io.StringIO(csv_content))
                    st.dataframe(df, use_container_width=True)
                except Exception as e:
                    st.error(f"Error previewing CSV: {str(e)}")
        
        elif preview_format == "TXT":
            if txt_content:
                st.text_area(
                    "Text Preview:",
                    value=txt_content[:1000] + "..." if len(txt_content) > 1000 else txt_content,
                    height=300,
                    disabled=True
                )
        
        elif preview_format == "JSON":
            if json_content:
                st.code(
                    json_content[:1000] + "..." if len(json_content) > 1000 else json_content,
                    language="json"
                )
    
    # Bulk Download Option
    st.subheader("📦 Bulk Download")
    
    if st.button("📤 Download All Formats", use_container_width=True):
        st.success("✅ All formats ready for download!")
        
        # Show all download buttons at once
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if csv_content:
                st.download_button(
                    label="📊 CSV",
                    data=csv_content,
                    file_name=f"hr_chatbot_conversation_{timestamp}.csv",
                    mime="text/csv",
                    key="bulk_csv"
                )
        
        with col2:
            if txt_content:
                st.download_button(
                    label="📄 TXT",
                    data=txt_content,
                    file_name=f"hr_chatbot_conversation_{timestamp}.txt",
                    mime="text/plain",
                    key="bulk_txt"
                )
        
        with col3:
            if json_content:
                st.download_button(
                    label="📋 JSON",
                    data=json_content,
                    file_name=f"hr_chatbot_conversation_{timestamp}.json",
                    mime="application/json",
                    key="bulk_json"
                )
    
    # Clear conversation option
    st.subheader("🗑️ Clear Data")
    
    if st.button("⚠️ Clear All Messages", use_container_width=True):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.success("✅ All messages cleared!")
        st.rerun()



if __name__ == "__main__":
    main()