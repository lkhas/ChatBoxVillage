import streamlit as st
import openai
from datetime import datetime
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings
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

openai.api_key = os.getenv("OPENAI_API_KEY")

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

def load_default_documents():
    """Load default documents (SDG PDF and research paper) from a designated folder"""
    default_docs_path = Path("default_knowledge")
    default_documents = []
    
    try:
        if not default_docs_path.exists():
            # Silently create the folder if it doesn't exist
            default_docs_path.mkdir(exist_ok=True)
            return []
        
        # Process all PDF files in the default knowledge folder
        for file_path in default_docs_path.glob("*.pdf"):
            try:
                documents = process_pdf_file(file_path)
                if documents:
                    # Add source metadata to distinguish default knowledge
                    for doc in documents:
                        doc.metadata.update({
                            "source_type": "default_knowledge",
                            "file_name": file_path.name,
                            "knowledge_type": "UN_SDG_Framework"
                        })
                    default_documents.extend(documents)
            except Exception as e:
                # Silent error handling - don't show to user
                continue
        
        # Also load TXT files if any
        for file_path in default_docs_path.glob("*.txt"):
            try:
                documents = process_txt_file(file_path)
                if documents:
                    for doc in documents:
                        doc.metadata.update({
                            "source_type": "default_knowledge",
                            "file_name": file_path.name,
                            "knowledge_type": "UN_SDG_Framework"
                        })
                    default_documents.extend(documents)
            except Exception as e:
                continue
                
    except Exception as e:
        # Silent error handling
        pass
    
    return default_documents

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
            # Split text into chunks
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

def initialize_default_knowledge(openai_api_key):
    """Initialize default SDG and framework knowledge silently"""
    try:
        from langchain.embeddings import OpenAIEmbeddings
        from langchain.vectorstores import FAISS
        
        # Load default documents from files
        default_documents = load_default_documents()
        
        if not default_documents:
            return None
        
        # Create embeddings and vector store
        embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        vector_store = FAISS.from_documents(default_documents, embeddings)
        
        return vector_store
    except Exception as e:
        return None

def process_interview_for_sentence_mapping(uploaded_files, openai_api_key):
    """Process interview data with focus on sentence-level extraction for SDG mapping"""
    try:
        from langchain.embeddings import OpenAIEmbeddings
        from langchain.vectorstores import FAISS
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        
        # First, load the default SDG and framework knowledge
        default_documents = load_default_documents()
        
        # Process uploaded interview data with sentence-level chunking
        interview_documents = []
        processed_files = []
        
        for uploaded_file in uploaded_files:
            documents = process_uploaded_file_for_sentences(uploaded_file)
            if documents:
                # Mark as interview data with sentence-level metadata
                for doc in documents:
                    doc.metadata.update({
                        "source_type": "interview_data",
                        "data_type": "village_interview_sentences",
                        "analysis_context": "SDG_sentence_mapping",
                        "requires_sentence_mapping": True
                    })
                interview_documents.extend(documents)
                processed_files.append(uploaded_file.name)
        
        # Combine default knowledge with interview data
        all_documents = default_documents + interview_documents
        
        if all_documents:
            # Create embeddings and vector store
            embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
            vector_store = FAISS.from_documents(all_documents, embeddings)
            return vector_store, processed_files
        
        return None, []
    except Exception as e:
        st.error(f"Error processing interview data for sentence mapping: {str(e)}")
        return None, []

def process_uploaded_file_for_sentences(uploaded_file):
    """Process uploaded file with focus on preserving sentence structure for mapping"""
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
            # For CSV, each row might be a separate interview response
            for index, row in df.iterrows():
                row_text = " | ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
                file_content += f"Interview {index + 1}: {row_text}\n\n"
        
        elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            doc = docx.Document(uploaded_file)
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    file_content += paragraph.text + "\n"
        
        elif uploaded_file.name.endswith('.xlsx'):
            df = pd.read_excel(uploaded_file)
            for index, row in df.iterrows():
                row_text = " | ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
                file_content += f"Interview {index + 1}: {row_text}\n\n"
        
        if file_content.strip():
            # Sentence-aware text splitting for better SDG mapping
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,  # Smaller chunks to preserve sentence context
                chunk_overlap=100,
                length_function=len,
                separators=["\n\n", "\n", ". ", "? ", "! ", "; ", " "]  # Sentence-aware separators
            )
            
            chunks = text_splitter.split_text(file_content)
            
            for i, chunk in enumerate(chunks):
                # Extract sentences for mapping metadata
                sentences = re.split(r'[.!?]+', chunk)
                sentence_count = len([s for s in sentences if s.strip()])
                
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": uploaded_file.name,
                        "chunk_id": f"chunk_{i+1}",
                        "file_type": uploaded_file.type,
                        "sentence_count": sentence_count,
                        "chunk_type": "sentence_focused"
                    }
                )
                documents.append(doc)
        
        return documents
    
    except Exception as e:
        st.error(f"Error processing file for sentence mapping {uploaded_file.name}: {str(e)}")
        return []

def create_enhanced_qa_prompt():
    """Create enhanced prompt for sentence-level SDG mapping of interview data"""
    return """
    You are an expert analyst specializing in UN Sustainable Development Goals (SDGs) and rural development frameworks. 
    You have access to:
    1. Complete UN SDG documentation and implementation guidelines
    2. Framework components with definitions and explanations from research paper (Section 5)
    3. Village interview data for detailed sentence-level analysis
    
    Your PRIMARY role is to provide SENTENCE-LEVEL SDG MAPPING in this exact format:

    **SENTENCE-LEVEL SDG MAPPING:**

    "Dont alter the se"
    
    "Interview sentence 1" → **SDG [Number]**: [SDG Title] → **Reason**: [Detailed explanation] → **Domain**: [Framework domain from Section 5]
    
    "Interview sentence 2" → **SDG [Number]**: [SDG Title] → **Reason**: [Detailed explanation] → **Domain**: [Framework domain from Section 5]
    
    [Continue for each relevant sentence...]

    **MAPPING GUIDELINES:**
    - Extract specific sentences or phrases from the interview data
    - Map each sentence to the most relevant SDG goal (1-17)
    - Provide clear reasoning based on SDG targets and indicators
    - Identify the framework domain from Section 5 that applies
    - Be specific about why each sentence relates to that particular SDG
    - Include direct quotes from interviews in quotation marks
    
    **FRAMEWORK DOMAINS** (use these from Section 5):
    - Economic Development
    - Social Development  
    - Environmental Sustainability
    - Governance and Institutions
    - Infrastructure and Services
    - Human Capital Development
    - Community Participation
    - Gender and Inclusion
    - Innovation and Technology
    - Cultural Preservation
    
    **ANALYSIS STRUCTURE:**
    1. First, provide the sentence-level mapping as shown above
    2. Then provide a summary of dominant SDG themes
    3. Finally, give framework-based recommendations
    
    Always start with the sentence-level mapping format shown above.
    """

def main():
    """Main function to run the Streamlit app"""
    
    # Page header
    st.markdown('<div class="main-header"><h1>🌍 SDG Goal Idendifier </h1><p>Analyze village interview data using UN SDG framework and research insights</p></div>', unsafe_allow_html=True)
    
    # Initialize session state
    initialize_session_state()
    
    # Initialize default knowledge silently on startup
    openai_api_key = os.getenv("OPENAI_API_KEY")
    
    # Auto-initialize framework knowledge if not loaded
    if not st.session_state.get("framework_initialized", False) and openai_api_key:
        with st.spinner("Initializing SDG framework knowledge..."):
            framework_store = initialize_default_knowledge(openai_api_key)
            if framework_store:
                st.session_state.framework_store = framework_store
                st.session_state.framework_initialized = True
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Chat interface will go here
        st.subheader("💬 Analysis & Insights")
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask about village development, SDGs, or upload interview analysis..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            if st.session_state.get("analysis_ready", False) and st.session_state.qa_chain:
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing with SDG framework..."):
                        try:
                            # Use the newer LangChain API - invoke method
                            if hasattr(st.session_state.qa_chain, 'invoke'):
                                response = st.session_state.qa_chain.invoke({
                                    "question": prompt,
                                    "chat_history": st.session_state.chat_history
                                })
                                # Extract answer from response
                                if isinstance(response, dict):
                                    answer = response.get("answer", response.get("result", str(response)))
                                else:
                                    answer = str(response)
                            elif hasattr(st.session_state.qa_chain, '__call__'):
                                # Fallback for callable chains
                                response = st.session_state.qa_chain({
                                    "question": prompt,
                                    "chat_history": st.session_state.chat_history
                                })
                                answer = response.get("answer", response.get("result", str(response)))
                            else:
                                # Last resort - try the old run method
                                answer = st.session_state.qa_chain.run(
                                    question=prompt,
                                    chat_history=st.session_state.chat_history
                                )
                            
                            st.markdown(answer)
                            
                            # Update chat history
                            st.session_state.messages.append({"role": "assistant", "content": answer})
                            st.session_state.chat_history.append((prompt, answer))
                            
                        except Exception as e:
                            st.error(f"Error generating response: {str(e)}")
                            st.error("Please check your LangChain version and chain configuration.")
            else:
                with st.chat_message("assistant"):
                    st.markdown("Please upload your village interview data to begin the SDG framework analysis.")
    
    with col2:
        # Sidebar for file upload and controls
        st.subheader("📊 Interview Data Upload")
        
        # Framework status (minimal display)
        if st.session_state.get("framework_initialized", False):
            st.success("✅ SDG Framework Ready")
        else:
            st.warning("⚠️ Framework Loading...")
        
        # File upload for interview data
        uploaded_files = st.file_uploader(
            "Upload Village Interview Data",
            type=['pdf', 'txt', 'csv', 'docx', 'xlsx'],
            accept_multiple_files=True,
            help="Upload interview transcripts, survey data, or other village research materials"
        )
        
        # Process interview data
        if uploaded_files and openai_api_key:
            if st.button("🔍 Analyze with SDG Sentence Mapping", type="primary"):
                with st.spinner("Processing interview data for sentence-level SDG mapping..."):
                    vector_store, processed_files = process_interview_for_sentence_mapping(
                        uploaded_files, 
                        openai_api_key
                    )
                    
                    if vector_store:
                        # Create enhanced QA chain with sentence-level SDG mapping focus
                        st.session_state.vector_store = vector_store
                        st.session_state.qa_chain = create_conversational_chain(
                            vector_store,
                            openai_api_key,
                            custom_prompt=create_enhanced_qa_prompt()
                        )
                        st.session_state.analysis_ready = True
                        st.session_state.processed_files = processed_files
                        
                        st.success(f"✅ Ready for sentence-level SDG mapping of {len(processed_files)} files!")
                        
                        # Show quick insights
                        st.subheader("📋 Analysis Ready")
                        st.write("**Interview files processed:**")
                        for file in processed_files:
                            st.write(f"• {file}")
                        
                        # Auto-trigger sentence mapping analysis
                        st.subheader("🎯 Quick Start")
                        if st.button("🚀 Generate Sentence-Level SDG Mapping"):
                            auto_prompt = "Please provide sentence-level SDG mapping for all interview data. For each interview sentence, show: 'Interview sentence' → SDG [Number]: [Title] → Reason: [explanation] → Domain: [framework domain]"
                            
                            # Add to chat
                            st.session_state.messages.append({"role": "user", "content": auto_prompt})
                            
                            # Generate response
                            with st.spinner("Generating sentence-level SDG mapping..."):
                                try:
                                    if hasattr(st.session_state.qa_chain, 'invoke'):
                                        response = st.session_state.qa_chain.invoke({
                                            "question": auto_prompt,
                                            "chat_history": st.session_state.chat_history
                                        })
                                        if isinstance(response, dict):
                                            answer = response.get("answer", response.get("result", str(response)))
                                        else:
                                            answer = str(response)
                                    else:
                                        response = st.session_state.qa_chain({
                                            "question": auto_prompt,
                                            "chat_history": st.session_state.chat_history
                                        })
                                        answer = response.get("answer", response.get("result", str(response)))
                                    
                                    st.session_state.messages.append({"role": "assistant", "content": answer})
                                    st.session_state.chat_history.append((auto_prompt, answer))
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Error generating mapping: {str(e)}")
                        
                        st.info("💡 **Example questions:**\n- 'Map each interview sentence to SDG goals'\n- 'Show sentence-level analysis with framework domains'\n- 'Which sentences relate to SDG 1 (No Poverty)?'")
                    else:
                        st.error("❌ Failed to process interview data")
        
        # Display processed files
        if st.session_state.get("processed_files", []):
            st.subheader("📄 Processed Interview Data")
            for file_name in st.session_state.processed_files:
                st.write(f"✓ {file_name}")
        
        # Analysis controls
        st.subheader("🛠️ Analysis Tools")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            if st.button("🔄 Refresh Analysis"):
                if st.session_state.get("processed_files") and openai_api_key:
                    st.rerun()
        
        with col_b:
            if st.button("🗑️ Clear All"):
                # Reset everything
                for key in ['messages', 'chat_history', 'vector_store', 'qa_chain', 
                           'processed_files', 'analysis_ready']:
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()
        
        # Analysis status
        st.subheader("📈 Analysis Status")
        
        if st.session_state.get("analysis_ready", False):
            st.markdown('<p style="color: green;">✅ Ready for SDG Analysis</p>', unsafe_allow_html=True)
        else:
            st.markdown('<p style="color: orange;">⏳ Upload interview data to begin</p>', unsafe_allow_html=True)
        
        # Metrics
        st.metric("Messages", len(st.session_state.get("messages", [])))
        st.metric("Interview Files", len(st.session_state.get("processed_files", [])))
        
        # Help section
        with st.expander("ℹ️ How to Use"):
            st.write("""
            **This tool analyzes village interview data using UN SDG framework:**
            
            1. **Upload Data**: Add your village interview files (PDF, TXT, CSV, DOCX)
            2. **Framework Analysis**: The system automatically applies SDG framework components
            3. **Ask Questions**: Get insights about SDG alignment, development opportunities, and recommendations
            
            **Example Questions:**
            - "What SDG goals are most relevant to this village?"
            - "How can we improve water and sanitation based on interviews?"
            - "What are the priority development areas according to framework analysis?"
            - "Which SDG indicators should this village focus on?"
            
            **The system uses:**
            - UN SDG documentation and targets
            - Framework components from research (Section 5)
            - Your village-specific interview data
            """)

def initialize_session_state():
    """Initialize session state variables"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "qa_chain" not in st.session_state:
        st.session_state.qa_chain = None
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []
    if "analysis_ready" not in st.session_state:
        st.session_state.analysis_ready = False
    if "framework_initialized" not in st.session_state:
        st.session_state.framework_initialized = False
    if "framework_store" not in st.session_state:
        st.session_state.framework_store = None

def create_conversational_chain(vector_store, openai_api_key, custom_prompt=None):
    """Create conversational chain with modern LangChain API"""
    try:
        from langchain.chains import ConversationalRetrievalChain
        from langchain.chat_models import ChatOpenAI
        from langchain.memory import ConversationBufferMemory
        from langchain.prompts import PromptTemplate
        
        # Initialize the language model
        llm = ChatOpenAI(
            openai_api_key=openai_api_key,
            model="gpt-3.5-turbo",
            temperature=0.7
        )
        
        # Create memory for conversation history
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
        
        # Create custom prompt if provided
        if custom_prompt:
            system_template = custom_prompt + """
            
            Context: {context}
            
            Question: {question}
            
            Please provide a comprehensive answer based on the context and your knowledge of SDG frameworks:
            """
            
            prompt_template = PromptTemplate(
                template=system_template,
                input_variables=["context", "question"]
            )
            
            # Create the chain with custom prompt
            qa_chain = ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
                memory=memory,
                return_source_documents=True,
                combine_docs_chain_kwargs={"prompt": prompt_template}
            )
        else:
            # Create standard chain
            qa_chain = ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
                memory=memory,
                return_source_documents=True
            )
        
        return qa_chain
        
    except Exception as e:
        st.error(f"Error creating conversational chain: {str(e)}")
        return None

def create_vector_store(documents, openai_api_key):
    """Create vector store from documents"""
    try:
        from langchain.embeddings import OpenAIEmbeddings
        from langchain.vectorstores import FAISS
        
        # Create embeddings
        embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        
        # Create vector store
        vector_store = FAISS.from_documents(documents, embeddings)
        
        return vector_store
    except Exception as e:
        st.error(f"Error creating vector store: {str(e)}")
        return None

def process_uploaded_file(uploaded_file):
    """Process uploaded file and return documents"""
    try:
        from langchain.schema import Document
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        import PyPDF2
        import pandas as pd
        import docx
        import io
        
        documents = []
        file_content = ""
        
        # Process based on file type
        if uploaded_file.type == "application/pdf":
            # Process PDF
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            for page_num, page in enumerate(pdf_reader.pages):
                file_content += page.extract_text()
        
        elif uploaded_file.type == "text/plain":
            # Process TXT
            file_content = str(uploaded_file.read(), "utf-8")
        
        elif uploaded_file.type == "text/csv":
            # Process CSV
            df = pd.read_csv(uploaded_file)
            file_content = df.to_string()
        
        elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            # Process DOCX
            doc = docx.Document(uploaded_file)
            for paragraph in doc.paragraphs:
                file_content += paragraph.text + "\n"
        
        elif uploaded_file.name.endswith('.xlsx'):
            # Process Excel
            df = pd.read_excel(uploaded_file)
            file_content = df.to_string()
        
        else:
            # Try to read as text
            try:
                file_content = str(uploaded_file.read(), "utf-8")
            except:
                st.error(f"Unsupported file type: {uploaded_file.type}")
                return []
        
        if file_content.strip():
            # Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            
            chunks = text_splitter.split_text(file_content)
            
            for i, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": uploaded_file.name,
                        "chunk_id": f"chunk_{i+1}",
                        "file_type": uploaded_file.type
                    }
                )
                documents.append(doc)
        
        return documents
    
    except Exception as e:
        st.error(f"Error processing file {uploaded_file.name}: {str(e)}")
        return []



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