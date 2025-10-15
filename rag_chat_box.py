import streamlit as st
import openai
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import time
import re
from langchain_community.embeddings import HuggingFaceEmbeddings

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
import re
import logging
from pathlib import Path
from typing import List
from langchain.retrievers import BM25Retriever

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

from dotenv import load_dotenv
load_dotenv()

# Configure the Gemini API with your API key
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY not found. Please set it in your environment or .env file.")

genai.configure(api_key=gemini_api_key)

# Set page configuration
st.set_page_config(
    page_title="SDG Chat Mapper",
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
        max-height: 400px;
        overflow-y: auto;
    }
    
    .user-message {
        background-color: #2b3740;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #2196f3;
    }
    
    .bot-message {
        background-color: #4e2754;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #9c27b0;
    }
    
    .mapping-result {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #4caf50;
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

# Keep all the existing framework loading functions
def load_sdg_framework_knowledge():
    """Load SDG + AWESOME framework knowledge ONLY for mapping purposes"""
    framework_docs_path = Path("default_knowledge")
    framework_documents = []

    try:
        if not framework_docs_path.exists():
            framework_docs_path.mkdir(exist_ok=True)
            return []

        # Process PDFs (AWESOME Framework)
        for file_path in framework_docs_path.glob("*.pdf"):
            try:
                documents = process_pdf_file(file_path)
                if documents:
                    for doc in documents:
                        doc.metadata.update({
                            "source_type": "awesome_framework",
                            "file_name": file_path.name,
                            "knowledge_type": "AWESOME_Amrita",
                            "usage": "mapping_only"
                        })
                    framework_documents.extend(documents)
            except Exception:
                continue

        # Process TXTs (AWESOME Framework)
        for file_path in framework_docs_path.glob("*.txt"):
            try:
                documents = process_txt_file(file_path)
                if documents:
                    for doc in documents:
                        doc.metadata.update({
                            "source_type": "awesome_framework",
                            "file_name": file_path.name,
                            "knowledge_type": "AWESOME_Amrita",
                            "usage": "mapping_only"
                        })
                    framework_documents.extend(documents)
            except Exception:
                continue

        # Process Excels (SDG Framework)
        for file_path in framework_docs_path.glob("*.xlsx"):
            try:
                print(f"📎 Found Excel file: {file_path}")
                documents = process_excel_file(file_path)
                if documents:
                    for doc in documents:
                        doc.metadata.update({
                            "source_type": "sdg_framework",
                            "file_name": file_path.name,
                            "knowledge_type": "UN_SDG_Framework",
                            "usage": "mapping_only"
                         })
                    framework_documents.extend(documents)
            except Exception:
                 continue

    except Exception:
        pass

    return framework_documents

# Keep all existing processing functions (process_excel_file, process_pdf_file, etc.)
def process_excel_file(file_path):
    """
    Processes an Excel file where:
    - Column A may contain SDG targets (e.g., "17.18") or section headers.
    - Column B contains indicators linked to those targets.
    - Section headers are ignored.
    - Output format: "SDG : {sdg_number} - TARGET: {target_code}"
    """
    documents = []
    excel_data = pd.read_excel(file_path, sheet_name=None)

    # Matches SDG target codes like "17.18", "3.9", etc.
    target_pattern = re.compile(r"^(\d{1,2})\.(\d+)")

    for sheet_name, df in excel_data.items():
        if df.empty:
            continue

        # Clean column names
        df.columns = [str(col).strip().replace("\n", " ") for col in df.columns]

        # Ensure at least 2 columns
        if len(df.columns) < 2:
            continue

        goal_col = df.columns[0]
        indicator_col = df.columns[1]

        grouped_data = {}
        last_target = None

        for _, row in df.iterrows():
            raw_goal = row.get(goal_col)
            indicator = row.get(indicator_col)

            target_code = None
            sdg_number = None

            # Detect valid target code in first column
            if pd.notna(raw_goal):
                raw_goal_str = str(raw_goal).strip().replace("\n", " ")
                match = target_pattern.match(raw_goal_str)
                if match:
                    sdg_number = match.group(1)
                    target_code = raw_goal_str
                    last_target = (sdg_number, target_code)
                else:
                    # Not an SDG target → skip (section header, etc.)
                    continue

            # Inherit last valid target if current row has no target
            if not target_code and last_target:
                sdg_number, target_code = last_target

            if not target_code:
                continue

            # Initialize entry
            if target_code not in grouped_data:
                grouped_data[target_code] = {"sdg_number": sdg_number, "indicators": []}

            # Collect indicators
            if pd.notna(indicator):
                indicator_str = str(indicator).strip().replace("\n", " ")
                if indicator_str:
                    grouped_data[target_code]["indicators"].append(indicator_str)

        # Build one Document per target
        for target_code, data in grouped_data.items():
            sdg_number = data["sdg_number"]
            indicators = data["indicators"]

            content = f"SDG : {sdg_number} - TARGET: {target_code}"
            for ind in indicators:
                content += f"\nIndicator: {ind}"

            doc = Document(
                page_content=content.strip(),
                metadata={
                    "source": str(file_path),
                    "sheet_name": sheet_name,
                    "file_type": "excel",
                    "sdg_number": sdg_number,
                    "target_code": target_code,
                    "indicator_list": indicators,
                    "indicator_count": len(indicators),
                    "source_type": "sdg_framework",
                },
            )
            documents.append(doc)

    return documents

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

# Keep existing FAISS initialization functions
def build_faiss_in_batches(docs, embeddings, batch_size=32):
    from langchain_community.vectorstores import FAISS
    from langchain.docstore.document import Document

    index = None
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i+batch_size]
        if index is None:
            index = FAISS.from_documents(batch, embeddings)
        else:
            index.add_documents(batch)
        print(f"✅ Embedded batch {i//batch_size+1} / {len(docs)//batch_size+1}")
    return index

def initialize_sdg_mapping_store(gemini_api_key=None):
    try:
        FAISS_INDEX_DIR = "faiss_index_dir"
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-MiniLM-L3-v2")

        if os.path.exists(FAISS_INDEX_DIR):
            print("📂 Loading existing FAISS index...")
            mapping_store = FAISS.load_local(
                FAISS_INDEX_DIR,
                embeddings,
                allow_dangerous_deserialization=True
            )
            size = len(mapping_store.docstore._dict)
            print(f"✅ FAISS loaded with {size} documents")
            return mapping_store, None, "loaded"

        print("⚠️ No FAISS index found → creating new one")
        framework_documents = load_sdg_framework_knowledge()
        if not framework_documents:
            print("❌ No framework documents found")
            return None, None, "no_docs"

        mapping_store = build_faiss_in_batches(framework_documents, embeddings, batch_size=16)
        mapping_store.save_local(FAISS_INDEX_DIR)
        print("✅ FAISS index created and saved successfully.")
        return mapping_store, None, "created"

    except Exception as e:
        print("❌ Error in initialize_sdg_mapping_store:", str(e))
        return None, None, "error"
    
def get_dynamic_threshold(text: str) -> float:
    """Adjust similarity threshold based on text length."""
    word_count = len(text.split())

    if word_count < 20:
        return 0.9  # very strict for extremely short text
    elif word_count < 50:
        return 0.82  # strict for short text
    elif word_count < 150:
        return 0.75  # medium strictness
    else:
        return 0.7   # looser for long text
    
import re


def colorize_output(text: str) -> str:
    """
    Convert plain text into HTML with colors for Streamlit.
    """
    # Ensure each SDG entry is on a new line
    text = re.sub(r'(\d+\.\s*SDG)', r'<br>\1', text)

    # Replace Impact values with colored spans
    text = text.replace("Direct Positive Impact",
        '<span style="color:#a6ff00b0;font-weight:bold;">Direct Positive Impact</span>')
    text = text.replace("Indirect Positive Impact",
        '<span style="color:#25dc25;">Indirect Positive Impact</span>')
    text = text.replace("Direct Negative Impact",
        '<span style="color:#FF2B2B;font-weight:bold;">Direct Negative Impact</span>')
    text = text.replace("Indirect Negative Impact",
        '<span style="color:#CC0000;">Indirect Negative Impact</span>')
    text = text.replace("No Impact",
        '<span style="color:gray;">No Impact</span>')
    text = text.replace("More info needed",
        '<span style="color:orange;">More info needed</span>')

    # Color for "Targets" and "Indicators"
    text = text.replace("Targets:", '<span style="color:#ad8911;font-weight:bold;">Targets:</span>')
    text = text.replace("Indicators:", '<span style="color:#00b19a;font-weight:bold;">Indicators:</span>')

    return text


# Updated mapping function for chat interface
def map_single_interview_to_sdg(interview_text, mapping_store, gemini_api_key):
    """Map a single interview text to SDG goals using framework knowledge with enhanced analysis"""
    try:
        from langchain.schema import HumanMessage

        # ---- Setup LLM
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.2,
            google_api_key=gemini_api_key
        )

        
        word_count = len(interview_text.split())
    
        # Reduce k for extremely short text
        if word_count < 20:
            k = 3
        if word_count < 50:
            k = 5
        else:
            k = 15  # default number of candidates

        # ---- SDG Retriever
        sdg_retriever = mapping_store.as_retriever(

            search_type="similarity",
            search_kwargs={"k": k, "filter": {"source_type": "sdg_framework"}},
        )

        # sdg_retriever = mapping_store.as_retriever(
        # search_type="mmr",
        # search_kwargs={"k": k, "filter": {"source_type": "sdg_framework"}})


        


        threshold = get_dynamic_threshold(interview_text)

        print(k)


        # Similarity with threshold
        # sdg_retriever = mapping_store.as_retriever(
        #     search_type="similarity_score_threshold",
           
        #     search_kwargs={"score_threshold": 0.1,"k": 8, "filter": {"source_type": "sdg_framework"}}
        # )
        # print(f"sdg retrival ", sdg_retriever)

        

        try:
            sdg_docs = sdg_retriever.invoke(f"Find SDG goals targets indicators most related to :{interview_text}")
            print(f"✅ SDG retriever returned {len(sdg_docs)} docs")
            print(sdg_docs)
            # Print SDG content and confidence score
     
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "per-minute" in error_msg:
                time.sleep(60)
                try:
                    sdg_docs = sdg_retriever.invoke(f"SDG goals targets indicators related:{interview_text}")
                except Exception as e2:
                    sdg_docs = []
            else:
                sdg_docs = []

        sdg_knowledge = "\n\n".join([doc.page_content for doc in sdg_docs])

        # ---- AWESOME Retriever
        awesome_retriever = mapping_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 15, "filter": {"source_type": "awesome_framework"}},
        )

        try:
            framework_docs = awesome_retriever.invoke(
                f"find AWESOME Framework Domain, dimensions, Factor Type"
            )
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "per-minute" in error_msg:
                time.sleep(60)
                try:
                    framework_docs = awesome_retriever.invoke(
                        f"AWESOME Framework Domain, dimensions Factor Type"
                    )
                except Exception as e2:
                    framework_docs = []
            else:
                framework_docs = []

        framework_knowledge = "\n\n".join([doc.page_content for doc in framework_docs])
        print(f"framework_knowledge",framework_knowledge)
              
        # Enhanced mapping prompt for single interview with new requirements
        mapping_prompt = f"""
You are an expert data analyst with extensive experience in providing critical and unbiased annotations for qualitative data. Your specialty lies in analyzing interview transcripts and mapping them to relevant frameworks effectively. 

INTERVIEW:
{interview_text}



AWESOME KNOWLEDGE:
{framework_knowledge}

Use exactly these headers and format:



SDG MAPPING:
[List all relevant SDGs.
For each SDG include:
- SDG number and title
- Target numbers (e.g., Target 1.1, Target 4.1)
- Indicator numbers (e.g., Indicator 1.1.1, Indicator 4.1.1)
- choose one: Direct Positive Impact/Indirect Positive Impact/No Impact/Indirect Negative Impact/Direct Negative Impact/More info needed.]
]

⚠️ IMPORTANT RULES:
- Do NOT guess or force irrelevant SDGs.
- Only include real SDGs if there is a clear and direct match.


Format strictly:
Present each SDG as numbered  list (one per line).
Do NOT put multiple SDGs on the same line.  

Example:
1. SDG X: Title, Targets: ..., Indicators: ..., Impact: ...

2. SDG Y: Title, Targets: ..., Indicators: ..., Impact: ...

3. SDG Z: Title, Targets: ..., Indicators: ..., Impact: ...



AWESOME DIMENSIONS:
[Identify relevant dimensions from the AWESOME Framework. pressented as numbered  list of the dimensions (one per line). No Domains.]


REASONING DIMENSIONS:
[Give 1–2 concise sentences on why each dimension is relevant.  
- Use academic, evidence-based reasoning.  
- Present each explanation as numbered  list (one per line). ]



AWESOME DOMAINS:
[Identify relevant domains from the AWESOME Framework. presented as numbered  list (one per line)]

REASONING DOMAINS:
[Give 1–2 concise sentences on why each domain is relevant.  
- Use academic, evidence-based reasoning.  
-  Present each explanation as numbered  list (one per line)  ]


FACTOR TYPE:
[Map the interview into concise cause–effect statements, when relevant. 
- Cause = main driver or condition.  
- Effect = resulting outcome.  
- Use simple academic verbs (supports, allows, improves, prevents, restricts, hinders).  
- Avoid complex phrasing, quotations e.g "the individual".  
- Write one plain sentence per cause.  
- Keep sentences brief and easy to understand.pressented as numbered  list  (one per line).  ]  

IMPORTANT:
- Cover all relevant SDGs
- Include target & indicator numbers
- Strictly follow the format
- Be concise and structured
- Stay unbiased; no personal opinions, only data + frameworks


Please provide the complete analysis following this exact format:
"""
        
        # ---- Call Gemini LLM
        start_time = time.time()
        try:
            response = llm.invoke([HumanMessage(content=mapping_prompt)])
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "per-minute" in error_msg:
                time.sleep(60)
                try:
                    response = llm.invoke([HumanMessage(content=mapping_prompt)])
                except Exception as e2:
                    return f"Error in LLM: {str(e2)}", "", "", 0, 0, 0, 0.0
            else:
                return f"Error in LLM: {str(e)}", "", "", 0, 0, 0, 0.0

        end_time = time.time()

        # ---- Token usage
        usage = getattr(response, "usage_metadata", {}) or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        total_tokens = usage.get("total_tokens", input_tokens + output_tokens)
        colored_response = colorize_output(response.content)
        print(colored_response)




        return (
            colored_response,
            sdg_knowledge,
            framework_knowledge,
            input_tokens,
            output_tokens,
            total_tokens,
            round(end_time - start_time, 2),
        )

    except Exception as e:
        return f"Error in mapping: {str(e)}", "", "", 0, 0, 0, 0.0


def enforce_newlines(result: str) -> str:
    """
    Ensures each SDG starts on a new line for Streamlit rendering.
    """
    # Put a newline before every SDG entry (1."SDG ..., 2."SDG ...)
    text = re.sub(r'(\d+\.\s*")', r'\n\1', result)
    return text.strip()


def sdg_to_html(result: str) -> str:
    """
    Converts SDG output into HTML with colors and proper line breaks.
    """
    SDG_COLOR = "#1f77b4"
    TITLE_COLOR = "#2ca02c"
    TARGET_COLOR = "#ff7f0e"
    INDICATOR_COLOR = "#d62728"
    IMPACT_COLOR = "#9467bd"

    result = enforce_newlines(result)   # 🔥 ensure proper line separation
    html_lines = []
    for line in result.splitlines():
        match = re.match(r'(\d+\.)\s*"SDG (\d+): ([^"]+)" , Targets: (.*?) , Indicators: (.*?) , Impact: (.*)', line)
        if match:
            num, sdg_num, title, targets, indicators, impact = match.groups()
            html_line = (
                f'<span style="color:{SDG_COLOR};">{num} "SDG {sdg_num}:</span> '
                f'<span style="color:{TITLE_COLOR};">{title}</span> , '
                f'<span style="color:{TARGET_COLOR};">Targets: {targets}</span> , '
                f'<span style="color:{INDICATOR_COLOR};">Indicators: {indicators}</span> , '
                f'<span style="color:{IMPACT_COLOR};">Impact: {impact}</span>'
            )
            html_lines.append(html_line)
        else:
            html_lines.append(line)

    return "<br>".join(html_lines)


def main():
    """Main function to run the Streamlit app"""
    
    # Page header
    st.markdown('''
    <div class="main-header">
        <h1>🌍 SDG Chat Mapper</h1>
        <p>Enter text or interview content for real-time SDG mapping and analysis</p>
    </div>
    ''', unsafe_allow_html=True)
    
    # Initialize session state for chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Initialize session state for SDG store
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
            mapping_store, bm25_retriever, status = initialize_sdg_mapping_store(gemini_api_key)

            if status == "error":
                st.error("Failed to initialize mapping store.")
                return
            elif status == "no_docs":
                st.warning("No documents found for FAISS index.")
                return

            if not mapping_store:
                st.warning("⚠️ Could not load SDG framework. Please ensure documents are available.")
                return

            # Store in session
            st.session_state.sdg_mapping_store = mapping_store
            st.session_state.sdg_mapping_initialized = True
            st.success("✅ SDG Framework loaded successfully!")

    # Main chat interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("💬 Chat Interface")
        
        # Display chat history
        if st.session_state.chat_history:
            st.markdown('<div class="chat-container">', unsafe_allow_html=True)
            for i, (user_msg, bot_response, timestamp) in enumerate(st.session_state.chat_history):
                st.markdown(f'<div class="user-message"><strong>You ({timestamp}):</strong><br>{user_msg}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="bot-message"><strong>SDG Analysis:</strong><br>{bot_response}</div>', unsafe_allow_html=True)
                st.markdown("---")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Text input
        user_input = st.text_area(
            "Enter your text for SDG mapping:",
            height=150,
            placeholder="Enter interview content, project description, or any text you want to map to SDGs..."
        )
        
        # Buttons
        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
        
        with col_btn1:
            if st.button("🚀 Analyze SDG Mapping", type="primary"):
                if user_input.strip():
                    if st.session_state.sdg_mapping_store:
                        with st.spinner("🔄 Analyzing text for SDG mapping..."):
                            # Get mapping result
                            result, sdg_knowledge, framework_knowledge, input_tokens, output_tokens, total_tokens, time_taken = map_single_interview_to_sdg(
                                user_input, st.session_state.sdg_mapping_store, gemini_api_key
                            )
                            
                            # Add to chat history
                            timestamp = datetime.now().strftime("%H:%M")
                            st.session_state.chat_history.append((user_input, result, timestamp))
                            
                   

                            # Wrap in a div (optional)
                            st.markdown(f'<div class="mapping-result">', unsafe_allow_html=True)
                            st.markdown(f"**Latest SDG Analysis ({timestamp}):**")
                            # st.markdown(formatted_result)  # <-- Use colored HTML output here
                            st.markdown(result, unsafe_allow_html=True)   # ✅ render formatted result
                            st.markdown('</div>', unsafe_allow_html=True)

                            # Show statistics
                            st.markdown(f"**Processing Stats:** {time_taken}s | Tokens: {total_tokens} (In: {input_tokens}, Out: {output_tokens})")
                            
                            # Rerun to show updated chat
                            st.rerun()
                    else:
                        st.error("❌ SDG mapping framework not initialized.")
                else:
                    st.warning("Please enter some text to analyze.")
        
        with col_btn2:
            if st.button("🗑️ Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()
        
        # Sample texts
        st.subheader("📝 Sample Texts")
        sample_texts = {
            "Education Access": "Many children in rural areas lack access to quality education due to insufficient infrastructure and limited internet connectivity. The nearest school is 10 kilometers away, making daily attendance challenging.",
            "Water Scarcity": "Our community struggles with clean water access. The local well dried up last year, forcing residents to walk several hours to fetch water from distant sources.",
            "Healthcare Barriers": "Pregnant women in our village have difficulty accessing prenatal care due to lack of transportation and absence of trained healthcare workers in the area.",
        }
        
        selected_sample = st.selectbox("Try a sample text:", ["Select sample..."] + list(sample_texts.keys()))
        if selected_sample != "Select sample...":
            if st.button(f"Use '{selected_sample}' sample"):
                # Set the text area value (this requires a form or session state approach)
                st.session_state.sample_text = sample_texts[selected_sample]
                st.rerun()
        
        # Show sample text if selected
        if hasattr(st.session_state, 'sample_text'):
            st.text_area("Sample text loaded (copy to main input):", st.session_state.sample_text, height=100)
    
    with col2:
        st.subheader("ℹ️ Information")
        
        # Status indicators
        if st.session_state.get("sdg_mapping_initialized", False):
            st.success("✅ SDG Framework Ready")
        else:
            st.warning("⚠️ Loading SDG Framework...")
        
        # Chat statistics
        st.markdown("**Chat Statistics:**")
        st.metric("Messages Analyzed", len(st.session_state.chat_history))
        
        # Instructions
        st.markdown("""
        **How to use:**
        
        1. **Enter Text**: Type or paste interview content, project descriptions, or any text
        2. **Click Analyze**: Get comprehensive SDG mapping with targets and indicators
        3. **Review Results**: See detailed analysis with reasoning and framework mapping
        4. **Continue Chat**: Analyze multiple texts in sequence
        
        **Analysis Includes:**
        - 🎯 SDG Goals & Targets
        - 📊 Priority Ranking
        - 🔍 Specific Indicators
        - 💫 Impact Assessment
        - 🏗️ AWESOME Framework Dimensions
        - 🌐 Domain Classification
        - 🔗 Cause-Effect Relationships
        
        **Perfect For:**
        - Interview analysis
        - Project impact assessment
        - Research data coding
        - Policy document review
        - Impact measurement
        """)
        
        # Framework info
        with st.expander("📋 Analysis Framework"):
            st.markdown("""
            **SDG Mapping:**
            - All 17 SDGs with priority levels
            - Specific targets (e.g., 1.1, 4.1)
            - Detailed indicators (e.g., 1.1.1)
            
            **AWESOME Framework:**
            - Dimensions analysis
            - Domain classification
            - Factor type identification
            
            **Impact Categories:**
            - Direct/Indirect Positive
            - No Impact
            - Direct/Indirect Negative
            - More info needed
            """)
        
        # Recent activity
        if st.session_state.chat_history:
            with st.expander("📈 Recent Activity"):
                for i, (user_msg, _, timestamp) in enumerate(reversed(st.session_state.chat_history[-3:]), 1):
                    st.markdown(f"**{timestamp}:** {user_msg[:50]}..." if len(user_msg) > 50 else f"**{timestamp}:** {user_msg}")

if __name__ == "__main__":
    main()