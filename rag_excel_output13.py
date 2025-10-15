import streamlit as st
import openai
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import time
import re
# from langchain_google_genai import GoogleGenerativeAIEmbeddings   ❌ remove this
from langchain_community.embeddings import HuggingFaceEmbeddings   # ✅ add this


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
    page_title="SDG Excel Mapper Enhanced",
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
                print(f"🔎 Found Excel file: {file_path}")   # ✅ confirm file is detected


                documents = process_excel_file(file_path)
                if documents:
                    
                    for doc in documents:
                        doc.metadata.update({
                            "source_type": "sdg_framework",         # ✅ same style
                            "file_name": file_path.name,
                            "knowledge_type": "UN_SDG_Framework",
                            "usage": "mapping_only"
                         })
                    framework_documents.extend(documents)
                   
            except Exception:
                 continue
            
        # print(framework_documents)

    except Exception:
        pass

    return framework_documents


from langchain.schema import Document


import pandas as pd
import re
from langchain.schema import Document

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

                    "source_type": "sdg_framework",   # ✅ add this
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
import time
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS # Correcting the import
from langchain_community.retrievers import BM25Retriever # Correcting the import
from google.api_core.exceptions import ResourceExhausted


import traceback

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
            # bm25_retriever = BM25Retriever.from_documents([])
            return mapping_store, None, "loaded"

        print("⚠️ No FAISS index found → creating new one")
        framework_documents = load_sdg_framework_knowledge()
        if not framework_documents:
            print("❌ No framework documents found")
            return None, None, "no_docs"

        # bm25_retriever = BM25Retriever.from_documents(framework_documents)
        # bm25_retriever.k = 20

        mapping_store = build_faiss_in_batches(framework_documents, embeddings, batch_size=16)
        mapping_store.save_local(FAISS_INDEX_DIR)
        print("✅ FAISS index created and saved successfully.")
        return mapping_store, None, "created"

    except Exception as e:
        print("❌ Error in initialize_sdg_mapping_store:", str(e))
        traceback.print_exc()   # 👈 show full error details
        return None, None, "error"


def process_excel_for_mapping(uploaded_file, text_column, gemini_api_key):
    """Process uploaded Excel file for SDG mapping with updated columns"""
    try:
        # Read Excel file
        df = pd.read_excel(uploaded_file)
        
        # Validate that the specified column exists
        if text_column not in df.columns:
            st.error(f"Column '{text_column}' not found in Excel file. Available columns: {list(df.columns)}")
            return None, None
        
        # Rename the interview text column to "Interview Segment" if it's not already named that
        if text_column != 'Interview_Segment':
            df = df.rename(columns={text_column: 'Interview_Segment'})
        
        # Add new columns for mapping results in the specified order with updated structure
        df['SDG_Number'] = ""  # e.g., "SDG 1"
        df['SDG_Title'] = ""   # e.g., "No Poverty"
        df['SDG_Target_Number'] = ""  # e.g., "1.1", "1.3"
        df['SDG_Indicator_Number'] = ""  # NEW: e.g., "1.1.1", "1.3.1"
        df['SDG_Mapping_Priority_Ranking'] = ""  # Original combined column (kept for backward compatibility)
        df['Reasoning_SDG_Targets'] = ""
        df['SDG_Impact_Assessment'] = ""  # NEW: Impact categorization
        df['AWESOME_Framework_Dimensions'] = ""
        df['Reasoning_Dimensions'] = ""
        df['AWESOME_Framework_Domains'] = ""
        df['Reasoning_Domains'] = ""
        df['Factor_Type_Explanation'] = ""
        df['SDG_Knowledge_Used'] = ""
        df['Framework_Knowledge_Used'] = ""
        df['Final_Prompt'] = ""
        df['Date_Time'] = ""  # Will be filled during download
        df['Input_Tokens'] = 0
        df['Output_Tokens'] = 0
        df['Total_Tokens'] = 0
        df['Time_Taken_Seconds'] = 0.0
        return df, 'Interview_Segment'
        
    except Exception as e:
        st.error(f"Error processing Excel file: {str(e)}")
        return None, None

def extract_sdg_details(sdg_text):
    """Extract ALL related SDG numbers, titles, targets, and indicators from SDG mapping text"""
    try:
        # Common SDG titles mapping
        sdg_titles = {
            "1": "No Poverty",
            "2": "Zero Hunger", 
            "3": "Good Health and Well-being",
            "4": "Quality Education",
            "5": "Gender Equality",
            "6": "Clean Water and Sanitation",
            "7": "Affordable and Clean Energy",
            "8": "Decent Work and Economic Growth",
            "9": "Industry, Innovation and Infrastructure",
            "10": "Reduced Inequalities",
            "11": "Sustainable Cities and Communities",
            "12": "Responsible Consumption and Production",
            "13": "Climate Action",
            "14": "Life Below Water",
            "15": "Life on Land",
            "16": "Peace, Justice and Strong Institutions",
            "17": "Partnerships for the Goals"
        }
        
        # Extract ALL SDG numbers using regex - look for all "SDG X" patterns
        sdg_matches = re.findall(r'SDG\s*(\d+)', sdg_text, re.IGNORECASE)
        
        if sdg_matches:
            # Remove duplicates while preserving order
            unique_sdg_nums = list(dict.fromkeys(sdg_matches))
            
            # Create comma-separated lists
            sdg_numbers = ", ".join([f"SDG {num}" for num in unique_sdg_nums])
            sdg_titles_list = ", ".join([sdg_titles.get(num, "Unknown Title") for num in unique_sdg_nums])
        else:
            sdg_numbers = ""
            sdg_titles_list = ""
        
        # Extract ALL target numbers - look for patterns like "Target X.X" or "X.X"
        target_matches = re.findall(r'Target\s*(\d+\.\d+)', sdg_text, re.IGNORECASE)
        if not target_matches:
            # Fallback to finding standalone target numbers
            target_matches = re.findall(r'(\d+\.\d+)', sdg_text)
        
        if target_matches:
            # Remove duplicates while preserving order
            unique_targets = list(dict.fromkeys(target_matches))
            target_numbers = ", ".join(unique_targets)
        else:
            target_numbers = ""
        
        # Extract ALL indicator numbers - look for patterns like "Indicator X.X.X" or "X.X.X"
        indicator_matches = re.findall(r'Indicator\s*(\d+\.\d+\.\d+)', sdg_text, re.IGNORECASE)
        if not indicator_matches:
            # Fallback to finding standalone indicator numbers
            indicator_matches = re.findall(r'(\d+\.\d+\.\d+)', sdg_text)
        
        if indicator_matches:
            # Remove duplicates while preserving order
            unique_indicators = list(dict.fromkeys(indicator_matches))
            indicator_numbers = ", ".join(unique_indicators)
        else:
            indicator_numbers = ""
        
        return sdg_numbers, sdg_titles_list, target_numbers, indicator_numbers
        
    except Exception as e:
        return "", "", "", ""

# def map_single_interview_to_sdg(interview_text, mapping_store, gemini_api_key):
#     """Map a single interview text to SDG goals using framework knowledge with enhanced analysis"""
#     try:
#         from langchain.schema import HumanMessage
        
#         # gemini-2.5-flash
#         llm = ChatGoogleGenerativeAI(
#             model="Gemini 2.5 Flash-Lite",
#             temperature=0.2,
#             google_api_key=gemini_api_key
#         )
#         print(interview_text)
        
#         # --- SDG Knowledge (only from Excel, source_type=sdg_framework)
#         sdg_retriever = mapping_store.as_retriever(
#             search_type="similarity",
#             search_kwargs={
#                 "k": 2,
#                 "filter": {"source_type": "sdg_framework"}  # 🔑 filter applied
#             }
#         )

        
  

        
      

      

#         try:
#             sdg_docs = sdg_retriever.invoke("SDG goals targets indicators related")

#             print("Invoke result:", sdg_docs)

#         except Exception as e:
#             error_msg = str(e)
#             if "429" in error_msg or "per-minute" in error_msg:
#                 print("Rate limit exceeded (per-minute request). Waiting before retry...")
#                 time.sleep(60)  # Wait 60 seconds, adjust if needed
#                 # Optionally, retry once:
#                 try:
#                     sdg_docs = sdg_retriever.invoke(f"SDG goals targets indicators related ")
#                     print("Invoke result after retry:", sdg_docs)
#                 except Exception as e2:
#                     print("Retry failed:", e2)

#             elif "token" in error_msg or "quota" in error_msg:
#                 print("Token limit or daily quota exceeded. Cannot proceed until quota resets.")
#             else:
#                 print("Other error during invoke:", e)


        

#         # print("\n--- Checking FAISS Documents ---")
#         # for doc in mapping_store.docstore._dict.values():
#         #     print(doc.page_content[:100], "...")   # first 100 chars
#         #     print("Metadata:", doc.metadata)
#         #     print("---")


#         # # 🔍 DEBUG: print retrieved docs
#         # print("\n--- Retrieved SDG Documents ---")
#         # for i, doc in enumerate(sdg_docs, 1):
#         #     print(f"[{i}] Page Content:\n{doc.page_content}")
#         #     print(f"    Metadata: {doc.metadata}\n")

#         sdg_knowledge = "\n\n".join([doc.page_content for doc in sdg_docs])

#           # --- AWESOME Knowledge (only from PDF/TXT, source_type=awesome_framework)
#         awesome_retriever = mapping_store.as_retriever(
#             search_type="similarity",
#             search_kwargs={
#                 "k": 10,
#                 "filter": {"source_type": "awesome_framework"}  # 🔑 filter applied
#             }
#         )
        
#         # Get framework research for domain classification
#         framework_docs = awesome_retriever.invoke(f"AWESOME Framework Domain, dimension Fcator Type:{interview_text}")
#         framework_knowledge = "\n\n".join([doc.page_content for doc in framework_docs])

        
        
#         # Enhanced mapping prompt for single interview with new requirements
        
        
        
#         # Enhanced mapping prompt for single interview with new requirements
#         mapping_prompt = f"""
# You are an expert data analyst with extensive experience in providing critical and unbiased annotations for qualitative data. Your specialty lies in analyzing interview transcripts and mapping them to relevant frameworks effectively. 


# INTERVIEW:
# {interview_text}

# SDG KNOWLEDGE:
# {sdg_knowledge}

# AWESOME KNOWLEDGE:
# {framework_knowledge}

# Use exactly these headers and format:

# OUTPUT SECTIONS:

# SDG MAPPING:
# [List all relevant SDGs. Categorize each as High, Medium, or Low priority.  
# For each SDG include:
# - SDG number and title
# - Target numbers (e.g., Target 1.1, Target 4.1)
# - Indicator numbers (e.g., Indicator 1.1.1, Indicator 4.1.1)]
# Format strictly:
# [High: "SDG X: Title" | Targets: ... | Indicators: ...]
# [Medium: "SDG Y: Title" | Targets: ... | Indicators: ...]
# [Low: "SDG Z: Title" | Targets: ... | Indicators: ...]




# SDG IMPACT:
# [For each SDG,
# - Do not include targets or indicators here.  
# - choose one: Direct Positive Impact/Indirect Positive Impact/No Impact/Indirect Negative Impact/Direct Negative Impact/More info needed.]

# AWESOME DIMENSIONS:
# [Identify relevant dimensions from the AWESOME Framework.circle bullet (●)]


# REASONING DIMENSIONS:
# [Give 1–2 concise sentences on why each dimension is relevant.  
# - Use academic, evidence-based reasoning.  
# - Present each explanation as points. ]



# AWESOME DOMAINS:
# [Identify relevant domains from the AWESOME Framework.]

# REASONING DOMAINS:
# [Give 1–2 concise sentences on why each domain is relevant.  
# - Use academic, evidence-based reasoning.  
# - Present each explanation as a circle bullet (●).  ]


# FACTOR TYPE:
# [Map the interview into concise cause–effect statements, when relevant. 
# - Cause = main driver or condition.  
# - Effect = resulting outcome.  
# - Use simple academic verbs (supports, allows, improves, prevents, restricts, hinders).  
# - Avoid complex phrasing, quotations e.g "the individual".  
# - Write one plain sentence per cause.  
# - Keep sentences brief and easy to understand.  ]  

# IMPORTANT:
# - Cover all relevant SDGs
# - Include target & indicator numbers
# - Strictly follow the format
# - Be concise and structured
# - Stay unbiased; no personal opinions, only data + frameworks
# Please provide the complete analysis following this exact format:
# """
        
#         # # Generate mapping response
#         # response = llm.invoke([HumanMessage(content=mapping_prompt)])
        
#         start_time = time.time()
#          # Generate mapping response
#         response = llm.invoke([HumanMessage(content=mapping_prompt)])
#         end_time = time.time()

#         # Try to extract token usage if available
#         input_tokens = getattr(response, "usage_metadata", {}).get("input_tokens", 0) if hasattr(response, "usage_metadata") else 0
#         output_tokens = getattr(response, "usage_metadata", {}).get("output_tokens", 0) if hasattr(response, "usage_metadata") else 0
#         if hasattr(response, "usage_metadata") and "total_tokens" in response.usage_metadata:
#             total_tokens = response.usage_metadata["total_tokens"]
#             print("usage_metadata")
#             print(total_tokens)
#         else:
#             total_tokens = input_tokens + output_tokens
           
#         print(input_tokens + output_tokens)




#         return (
#             response.content,
#             sdg_knowledge, framework_knowledge,
#             input_tokens,
#             output_tokens,
#             total_tokens,
#             round(end_time - start_time, 2)
#         )
        
#         # Return response content along with the knowledge used
#         return response.content, sdg_knowledge, framework_knowledge
        
#     except Exception as e:
#         return f"Error in mapping: {str(e)}", "", ""
    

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
        print("🔎 Interview text:", interview_text[:120], "...")

        # ---- SDG Retriever
        sdg_retriever = mapping_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 16, "filter": {"source_type": "sdg_framework"}},
        )

        try:
            print("📥 Calling SDG retriever...")
            sdg_docs = sdg_retriever.invoke(f"SDG goals targets indicators related {interview_text}")
            print(f"✅ SDG retriever returned {len(sdg_docs)} docs")
        except Exception as e:
            error_msg = str(e)
            print("🔥 Exception caught in SDG retriever:", repr(error_msg))
            if "429" in error_msg or "per-minute" in error_msg:
                print("⚠️ Rate limit exceeded during SDG retrieval. Waiting before retry...")
                time.sleep(60)
                try:
                    sdg_docs = sdg_retriever.invoke("SDG goals targets indicators related")
                    print(f"✅ Retry worked, got {len(sdg_docs)} docs")
                except Exception as e2:
                    print("❌ Retry failed in SDG retriever:", repr(e2))
                    sdg_docs = []
            else:
                print("❌ Non-rate-limit error in SDG retriever:", repr(e))
                sdg_docs = []

        sdg_knowledge = "\n\n".join([doc.page_content for doc in sdg_docs])

        # ---- AWESOME Retriever
        awesome_retriever = mapping_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 10, "filter": {"source_type": "awesome_framework"}},
        )

        try:
            print("📥 Calling AWESOME retriever...")
            framework_docs = awesome_retriever.invoke(
                f"AWESOME Framework Domain, dimension Factor Type: {interview_text}"
            )
            print(f"✅ AWESOME retriever returned {len(framework_docs)} docs")
        except Exception as e:
            error_msg = str(e)
            print("🔥 Exception caught in AWESOME retriever:", repr(error_msg))
            if "429" in error_msg or "per-minute" in error_msg:
                print("⚠️ Rate limit exceeded during AWESOME retrieval. Waiting before retry...")
                time.sleep(60)
                try:
                    framework_docs = awesome_retriever.invoke(
                        f"AWESOME Framework Domain, dimension Factor Type: {interview_text}"
                    )
                    print(f"✅ Retry worked, got {len(framework_docs)} docs")
                except Exception as e2:
                    print("❌ Retry failed in AWESOME retriever:", repr(e2))
                    framework_docs = []
            else:
                print("❌ Non-rate-limit error in AWESOME retriever:", repr(e))
                framework_docs = []

        framework_knowledge = "\n\n".join([doc.page_content for doc in framework_docs])

              
        # Enhanced mapping prompt for single interview with new requirements
        mapping_prompt = f"""
You are an expert data analyst with extensive experience in providing critical and unbiased annotations for qualitative data. Your specialty lies in analyzing interview transcripts and mapping them to relevant frameworks effectively. 


INTERVIEW:
{interview_text}

SDG KNOWLEDGE:
{sdg_knowledge}

AWESOME KNOWLEDGE:
{framework_knowledge}

Use exactly these headers and format:

OUTPUT SECTIONS:

SDG MAPPING:
[List all relevant SDGs. Categorize each as High, Medium, or Low priority.  
For each SDG include:
- SDG number and title
- Target numbers (e.g., Target 1.1, Target 4.1)
- Indicator numbers (e.g., Indicator 1.1.1, Indicator 4.1.1)]
Format strictly:
[High: "SDG X: Title" | Targets: ... | Indicators: ...]
[Medium: "SDG Y: Title" | Targets: ... | Indicators: ...]
[Low: "SDG Z: Title" | Targets: ... | Indicators: ...]




SDG IMPACT:
[For each SDG,
- Do not include targets or indicators here.  
- choose one: Direct Positive Impact/Indirect Positive Impact/No Impact/Indirect Negative Impact/Direct Negative Impact/More info needed.]

AWESOME DIMENSIONS:
[Identify relevant dimensions from the AWESOME Framework.circle bullet (●)]


REASONING DIMENSIONS:
[Give 1–2 concise sentences on why each dimension is relevant.  
- Use academic, evidence-based reasoning.  
- Present each explanation as points. ]



AWESOME DOMAINS:
[Identify relevant domains from the AWESOME Framework.]

REASONING DOMAINS:
[Give 1–2 concise sentences on why each domain is relevant.  
- Use academic, evidence-based reasoning.  
- Present each explanation as a circle bullet (●).  ]


FACTOR TYPE:
[Map the interview into concise cause–effect statements, when relevant. 
- Cause = main driver or condition.  
- Effect = resulting outcome.  
- Use simple academic verbs (supports, allows, improves, prevents, restricts, hinders).  
- Avoid complex phrasing, quotations e.g "the individual".  
- Write one plain sentence per cause.  
- Keep sentences brief and easy to understand.  ]  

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
            print("🤖 Calling Gemini LLM...")
            response = llm.invoke([HumanMessage(content=mapping_prompt)])
            print("✅ LLM call succeeded")
        except Exception as e:
            error_msg = str(e)
            print("🔥 Exception caught in LLM:", repr(error_msg))
            if "429" in error_msg or "per-minute" in error_msg:
                print("⚠️ Rate limit exceeded during LLM call. Waiting before retry...")
                time.sleep(60)
                try:
                    response = llm.invoke([HumanMessage(content=mapping_prompt)])
                    print("✅ Retry worked for LLM")
                except Exception as e2:
                    print("❌ Retry failed in LLM:", repr(e2))
                    return f"Error in LLM: {str(e2)}", "", "", 0, 0, 0, 0.0
            else:
                print("❌ Non-rate-limit error in LLM:", repr(e))
                return f"Error in LLM: {str(e)}", "", "", 0, 0, 0, 0.0

        end_time = time.time()

        # ---- Token usage
        usage = getattr(response, "usage_metadata", {}) or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        total_tokens = usage.get("total_tokens", input_tokens + output_tokens)

        return (
            response.content,
            sdg_knowledge,
            framework_knowledge,
            input_tokens,
            output_tokens,
            total_tokens,
            round(end_time - start_time, 2),
        )

    except Exception as e:
        print("❌ Fatal error in map_single_interview_to_sdg:", repr(e))
        return f"Error in mapping: {str(e)}", "", "", 0, 0, 0, 0.0



def clean_text_list(text: str) -> str:
    """
    Clean extracted section text by removing bullets, numbers, and extra spaces.
    Returns cleaned text as plain sentences separated by semicolons.
    """
    cleaned_lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Remove common bullets/numbers (●, -, *, 1., 2), etc.)
        line = re.sub(r'^[\u2022●\-\*\d\.\)\s]+', '', line)
        cleaned_lines.append(line)
    return "; ".join(cleaned_lines)


def process_excel_rows_for_sdg_mapping(df, text_column, mapping_store, gemini_api_key):
    """Process each row in the Excel file for SDG mapping with updated column extraction"""
    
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
                # Fill all columns with N/A for empty content
                empty_columns = [
                    'SDG_Number', 'SDG_Title', 'SDG_Target_Number', 'SDG_Indicator_Number',
                    'SDG_Mapping_Priority_Ranking', 'Reasoning_SDG_Targets', 
                    'SDG_Impact_Assessment',
                    'AWESOME_Framework_Dimensions', 'Reasoning_Dimensions', 
                    'AWESOME_Framework_Domains', 'Reasoning_Domains', 
                    'Factor_Type_Explanation', 
                    'SDG_Knowledge_Used', 'Framework_Knowledge_Used', 'Final_Prompt'
                ]
                
                for col in empty_columns:
                    if col in ['SDG_Mapping_Priority_Ranking', 'Final_Prompt']:
                        df.at[index, col] = "No content to analyze"
                    else:
                        df.at[index, col] = "N/A"
                continue
            
            # Get SDG mapping for this interview text
            # mapping_result, sdg_knowledge_used, framework_knowledge_used = map_single_interview_to_sdg(
            #     interview_text, mapping_store, gemini_api_key
            # )

            mapping_result, sdg_knowledge_used, framework_knowledge_used, input_tokens, output_tokens, total_tokens, time_taken = map_single_interview_to_sdg(
                interview_text, mapping_store, gemini_api_key
            )

            # Save values into dataframe
            df.at[index, 'Input_Tokens'] = input_tokens
            df.at[index, 'Output_Tokens'] = output_tokens
            df.at[index, 'Total_Tokens'] = total_tokens
            df.at[index, 'Time_Taken_Seconds'] = time_taken


            
            # Store the knowledge used in columns
            df.at[index, 'SDG_Knowledge_Used'] = sdg_knowledge_used if sdg_knowledge_used else "No SDG knowledge retrieved"
            df.at[index, 'Framework_Knowledge_Used'] = framework_knowledge_used if framework_knowledge_used else "No framework knowledge retrieved"
            df.at[index, 'Final_Prompt'] = mapping_result
            
            # Parse the mapping result to extract components
            try:
                # Extract SDG Mapping with Priority Ranking (original combined format)
                if "SDG MAPPING:" in mapping_result:
                    sdg_section = extract_section(mapping_result, "SDG MAPPING:", "SDG IMPACT:")
                    # df.at[index, 'Reasoning_SDG_Targets'] = sdg_section
                   
                    
                    # Extract detailed SDG information from the mapping section
                    sdg_numbers, sdg_titles_list, target_numbers, indicator_numbers = extract_sdg_details(sdg_section)
                    
                    df.at[index, 'SDG_Number'] = sdg_numbers if sdg_numbers else "Not specified"
                    df.at[index, 'SDG_Title'] = sdg_titles_list if sdg_titles_list else "Not specified"
                    df.at[index, 'SDG_Target_Number'] = target_numbers if target_numbers else "Not specified"
                    df.at[index, 'SDG_Indicator_Number'] = indicator_numbers if indicator_numbers else "Not specified"
                else:
                    df.at[index, 'Reasoning_SDG_Targets'] = "Reasoning not available"
                    df.at[index, 'SDG_Number'] = "Unable to identify"
                    df.at[index, 'SDG_Title'] = "Unable to identify"
                    df.at[index, 'SDG_Target_Number'] = "Unable to identify"
                    df.at[index, 'SDG_Indicator_Number'] = "Unable to identify"


                # Extract SDG Mapping with Priority Ranking
                if "SDG MAPPING:" in mapping_result:
                    sdg_section = extract_section(
                        mapping_result,
                        "SDG MAPPING:",
                        "SDG IMPACT:"
                    )
                    df.at[index, 'SDG_Mapping_Priority_Ranking'] = sdg_section
                else:
                    df.at[index, 'SDG_Mapping_Priority_Ranking'] = "Unable to identify specific SDG"
                
                # # Extract other sections
                # if "REASONING:" in mapping_result:
                #     reasoning_section = extract_section(mapping_result, "REASONING (SDG TARGETS):",  "SDG IMPACT:")
                #     df.at[index, 'Reasoning_SDG_Targets'] = reasoning_section
                # else:
                #     df.at[index, 'Reasoning_SDG_Targets'] = "Reasoning not available"
                
            
              # Extract SDG Impact Assessment
                if "SDG IMPACT:" in mapping_result:
                    impact_section = extract_section(
                        mapping_result,
                        "SDG IMPACT:",
                        "AWESOME DIMENSIONS:"
                    )
                    df.at[index, 'SDG_Impact_Assessment'] = impact_section.strip()
                else:
                    df.at[index, 'SDG_Impact_Assessment'] = "Not assessed"
                
                                # Extract AWESOME Dimensions
                if "AWESOME DIMENSIONS:" in mapping_result:
                    dimensions_section = extract_section(
                        mapping_result,
                        "AWESOME DIMENSIONS:",
                        "REASONING DIMENSIONS:"
                    ).strip()
                    df.at[index, 'AWESOME_Framework_Dimensions'] = clean_text_list(dimensions_section)
                else:
                    df.at[index, 'AWESOME_Framework_Dimensions'] = "Not specified"


                # Extract Reasoning for Dimensions
                if "REASONING DIMENSIONS:" in mapping_result:
                    reasoning_dim_section = extract_section(
                        mapping_result,
                        "REASONING DIMENSIONS:",
                        "AWESOME DOMAINS:"
                    ).strip()
                    df.at[index, 'Reasoning_Dimensions'] = reasoning_dim_section
                else:
                    df.at[index, 'Reasoning_Dimensions'] = "Not specified"


                # Extract AWESOME Domains
                if "AWESOME DOMAINS:" in mapping_result:
                    domains_section = extract_section(
                        mapping_result,
                        "AWESOME DOMAINS:",
                        "REASONING DOMAINS:"
                    ).strip()
                    df.at[index, 'AWESOME_Framework_Domains'] = clean_text_list(domains_section)
                else:
                    df.at[index, 'AWESOME_Framework_Domains'] = "Not specified"


                # Extract Reasoning for Domains
                if "REASONING DOMAINS:" in mapping_result:
                    reasoning_dom_section = extract_section(
                        mapping_result,
                        "REASONING DOMAINS:",
                        "FACTOR TYPE:"
                    ).strip()
                    df.at[index, 'Reasoning_Domains'] = reasoning_dom_section
                else:
                    df.at[index, 'Reasoning_Domains'] = "Not specified"


                                
                if "FACTOR TYPE:" in mapping_result:
                    factor_section = extract_section(mapping_result, "FACTOR TYPE:", None)
                    df.at[index, 'Factor_Type_Explanation'] = factor_section
                else:
                    df.at[index, 'Factor_Type_Explanation'] = "Not specified"
                
             
                
            except Exception as parse_error:
                # If parsing fails, store basic information
                df.at[index, 'SDG_Number'] = "Parsing error"
                df.at[index, 'SDG_Title'] = "See Final_Prompt"
                df.at[index, 'SDG_Target_Number'] = "See Final_Prompt"
                df.at[index, 'SDG_Indicator_Number'] = "See Final_Prompt"
                df.at[index, 'SDG_Mapping_Priority_Ranking'] = "Parsing error - see Final_Prompt"
                df.at[index, 'Reasoning_SDG_Targets'] = "See Final_Prompt for details"
                df.at[index, 'SDG_Impact_Assessment'] = "See Final_Prompt"
                df.at[index, 'AWESOME_Framework_Dimensions'] = "See Final_Prompt"
                df.at[index, 'Reasoning_Dimensions'] = "See Final_Prompt"
                df.at[index, 'AWESOME_Framework_Domains'] = "See Final_Prompt"
                df.at[index, 'Reasoning_Domains'] = "See Final_Prompt"
                df.at[index, 'Factor_Type_Explanation'] = "See Final_Prompt"
              
            
        except Exception as e:
            # Handle processing errors
            error_columns = [
                'SDG_Number', 'SDG_Title', 'SDG_Target_Number', 'SDG_Indicator_Number',
                'SDG_Mapping_Priority_Ranking', 'Reasoning_SDG_Targets', 
                 'SDG_Impact_Assessment',
                'AWESOME_Framework_Dimensions', 'Reasoning_Dimensions', 
                'AWESOME_Framework_Domains', 'Reasoning_Domains', 
                'Factor_Type_Explanation', 
                'SDG_Knowledge_Used', 'Framework_Knowledge_Used'
            ]
            
            for col in error_columns:
                df.at[index, col] = "Error"
            
            df.at[index, 'Final_Prompt'] = f"Error occurred during processing: {str(e)}"
    
    progress_bar.progress(1.0)
    status_text.text("Processing completed!")
    
    return df


def extract_section(text, start_marker, end_marker):
    """Helper function to extract text between two markers"""
    try:
        if start_marker not in text:
            return "Not found"
        
        start_pos = text.find(start_marker) + len(start_marker)
        
        if end_marker and end_marker in text:
            end_pos = text.find(end_marker, start_pos)
            section_text = text[start_pos:end_pos].strip()
        else:
            # If no end marker or it's the last section
            section_text = text[start_pos:].strip()
        
        return section_text if section_text else "Empty section"
        
    except Exception as e:
        return f"Extraction error: {str(e)}"

def create_downloadable_excel(df, original_filename):
    """Create downloadable Excel file with timestamp and updated column structure"""
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    file_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # Add Date & Time to all rows
    df['Date_Time'] = current_time
    
    # Updated column order with new structure (removed SDG_Priority, SDG_Target_Description)
    column_order = [
        'Interview_Segment',
        'SDG_Number',                    # e.g., "SDG 1"
        'SDG_Title',                     # e.g., "No Poverty"
        'SDG_Target_Number',             # e.g., "1.1"
        'SDG_Indicator_Number',          # NEW: e.g., "1.1.1"
        'SDG_Mapping_Priority_Ranking',  # Original combined (for compatibility)
        'Reasoning_SDG_Targets',
        'SDG_Impact_Assessment',         # NEW: Impact categorization
        'AWESOME_Framework_Dimensions',
        'Reasoning_Dimensions',
        'AWESOME_Framework_Domains', 
        'Reasoning_Domains',
        'Factor_Type_Explanation',
  
        'SDG_Knowledge_Used',
        'Framework_Knowledge_Used',
        'Final_Prompt',
        'Date_Time'
    ]
    
    # Keep original columns that aren't in our new format
    original_columns = [col for col in df.columns if col not in column_order]
    final_column_order = original_columns + column_order
    
    # Reorder dataframe columns
    df_final = df.reindex(columns=[col for col in final_column_order if col in df.columns])
    
    # Create filename with timestamp
    base_name = original_filename.split('.')[0]
    new_filename = f"{base_name}_SDG_Enhanced_{file_timestamp}.xlsx"
    
    # Convert to Excel bytes
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df_final.to_excel(writer, index=False, sheet_name='SDG_Enhanced_Data')
        
        # Get the workbook and worksheet
        workbook = writer.book
        worksheet = writer.sheets['SDG_Enhanced_Data']
        
        # Auto-adjust column widths for better readability
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            
            # Set column width (with some padding and maximum limit)
            adjusted_width = min(max_length + 2, 50)
            worksheet.column_dimensions[column_letter].width = adjusted_width
    
    excel_data = output.getvalue()
    
    return excel_data, new_filename

def main():
    """Main function to run the Streamlit app"""
    
    st.set_page_config(
        page_title="SDG Excel Mapper Enhanced",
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
        <h1>🌍 SDG Excel Mapper Enhanced</h1>
        <p>Upload Excel file with interview data • Enhanced mapping with indicators, evidence, and impact assessment</p>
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
            mapping_store, bm25_retriever, status = initialize_sdg_mapping_store(gemini_api_key)

            if status == "error":
                st.error("Failed to initialize mapping store.")
            elif status == "no_docs":
                st.warning("No documents found for FAISS index.")


           

            if not mapping_store:
                st.warning("⚠️ Could not load SDG framework. Please ensure documents are available.")
                return

            # Store both in session
            st.session_state.sdg_mapping_store = mapping_store
            st.session_state.sdg_bm25_retriever = bm25_retriever
            st.session_state.sdg_mapping_initialized = True

            if bm25_retriever:
                st.success("✅ SDG Framework (Dense + BM25) loaded successfully!")
            else:
                st.info("✅ SDG Framework loaded (Dense only).")


          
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
                if st.button("🚀 Start Enhanced SDG Mapping", type="primary", use_container_width=True):
                    if st.session_state.sdg_mapping_store:
                        
                        st.subheader("⚙️ Processing Status")
                        
                        # Process the Excel file
                        with st.spinner("Processing Excel file for enhanced SDG mapping..."):
                            df_processed, selected_column = process_excel_for_mapping(
                                uploaded_file, text_column, gemini_api_key
                            )
                        
                        if df_processed is not None:
                            st.success("✅ Excel file prepared for enhanced processing!")
                            
                            # Process each row
                            st.info("🔄 Starting enhanced SDG mapping for each row...")
                            df_final = process_excel_rows_for_sdg_mapping(
                                df_processed, 
                                selected_column, 
                                st.session_state.sdg_mapping_store, 
                                gemini_api_key
                            )
                            
                            # Show results
                            st.subheader("📋 Enhanced Processing Results")
                            
                            # Summary statistics
                            col_a, col_b, col_c, col_d = st.columns(4)
                            with col_a:
                                st.metric("Total Rows", len(df_final))
                            with col_b:
                                mapped_count = len(df_final[~df_final['SDG_Number'].str.contains('Error|Unable|N/A', na=False)])
                                st.metric("Successfully Mapped", mapped_count)
                            with col_c:
                                error_count = len(df_final[df_final['SDG_Number'].str.contains('Error', na=False)])
                                st.metric("Errors", error_count)
                            with col_d:
                                with_indicators = len(df_final[~df_final['SDG_Indicator_Number'].str.contains('Not specified|Unable|N/A', na=False)])
                                st.metric("With Indicators", with_indicators)
                            
                            # Show preview of enhanced results
                            st.subheader("🔍 Enhanced Results Preview")
                            
                            # Display key enhanced columns
                            display_columns = [
                                'Interview_Segment', 
                                'SDG_Number',
                                'SDG_Title', 
                                'SDG_Target_Number',
                                'SDG_Indicator_Number',
                            
                                'SDG_Impact_Assessment'
                            ]
                            available_columns = [col for col in display_columns if col in df_final.columns]
                            
                            st.dataframe(
                                df_final[available_columns].head(10),
                                use_container_width=True
                            )
                            
                            # Show SDG distribution
                            if 'SDG_Number' in df_final.columns:
                                st.subheader("📈 SDG Distribution")
                                sdg_counts = df_final['SDG_Number'].value_counts()
                                if len(sdg_counts) > 0:
                                    st.bar_chart(sdg_counts.head(10))
                            
                            # Create download
                            excel_data, filename = create_downloadable_excel(df_final, uploaded_file.name)
                            
                            st.download_button(
                                label="📥 Download Enhanced Excel File",
                                data=excel_data,
                                file_name=filename,
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                use_container_width=True
                            )
                            
                            st.success(f"✅ Enhanced processing completed! Download: {filename}")
                    else:
                        st.error("❌ SDG mapping framework not available. Please refresh the page.")
            
            except Exception as e:
                st.error(f"❌ Error processing file: {str(e)}")
    
    with col2:
        st.subheader("ℹ️ Enhanced Features")
        
        # Status indicators
        if st.session_state.get("sdg_mapping_initialized", False):
            st.success("✅ SDG Framework Ready")
        else:
            st.warning("⚠️ Loading SDG Framework...")
        
        # Instructions
        st.markdown("""
        **Enhanced Mapping Features:**
        
        🆕 **Complete SDG Analysis:**
        - `SDG_Number`: e.g., "SDG 1, SDG 4"
        - `SDG_Title`: e.g., "No Poverty, Quality Education"
        - `SDG_Target_Number`: e.g., "1.1, 4.1"
        - `SDG_Indicator_Number`: e.g., "1.1.1, 4.1.1"
        - `Evidence`: Direct quotes from interview text
        - `Reasoning`: Explanation of evidence-to-mapping logic
        - `SDG_Impact_Assessment`: Impact categorization
        
        **How to use:**
        
        1. **Upload Excel File**: Choose your Excel file
        2. **Select Column**: Pick interview/text column
        3. **Start Processing**: Maps to ALL relevant SDGs with full analysis
        4. **Download Results**: Get comprehensive SDG mapping with evidence
        
        **Key Features:**
        - **Indicator Mapping**: Maps to specific SDG indicators
        - **Evidence Extraction**: Direct quotes supporting mapping
        - **Impact Assessment**: Categorizes impact type and direction
        - **Comprehensive Analysis**: Full chain from goals to indicators
        
        **Perfect For:**
        - Evidence-based SDG research
        - Impact assessment studies
        - Detailed SDG reporting
        - Academic research validation
        """)
        
        # Enhanced output format
        with st.expander("📋 Updated Output Format"):
            st.markdown("""
            **Updated Column Structure:**
            
            | Column | Example | Description |
            |--------|---------|-------------|
            | `SDG_Indicator_Number` | "1.1.1, 4.1.1" | Specific SDG indicators |
            | `Evidence` | "We lack access to clean water..." | Direct quotes from text |
            | `Reasoning` | "Quote directly relates to water access issues..." | Evidence explanation |
            | `SDG_Impact_Assessment` | "Direct positive impact on SDG 6..." | Impact categorization |
            
            **Removed Columns:**
            - `SDG_Priority` (simplified structure)
            - `SDG_Target_Description` (focused on numbers)
            
            **Impact Categories:**
            - Direct positive impact
            - Indirect positive impact
            - No impact
            - Indirect negative impact
            - Direct negative impact
            - More knowledge needed
            """)
        
        # Sample enhanced data
        with st.expander("📊 Sample Enhanced Output"):
            sample_enhanced = pd.DataFrame({
                'SDG_Number': ['SDG 1, SDG 6', 'SDG 4, SDG 5'],
                'SDG_Indicator_Number': ['1.1.1, 6.1.1', '4.1.1, 5.1.1'],
             
                'SDG_Impact_Assessment': ['Direct positive impact', 'Indirect negative impact']
            })
            st.dataframe(sample_enhanced, use_container_width=True)
        
        # Impact assessment guide
        with st.expander("📈 Impact Assessment Guide"):
            st.markdown("""
            **Impact Assessment Categories:**
            
            ✅ **Direct Positive Impact**: Immediate beneficial effect on SDG implementation
            
            📈 **Indirect Positive Impact**: Secondary beneficial effect through cause-effect chain
            
            ⚪ **No Impact**: No significant effect on SDG
            
            📉 **Indirect Negative Impact**: Secondary harmful effect through cause-effect chain
            
            ❌ **Direct Negative Impact**: Immediate harmful effect counteracting SDG
            
            ❓ **More Knowledge Needed**: Insufficient information to assess impact
            
            **Example:**
            - Digging a well → Direct positive impact on SDG 6
            - Clean water → Indirect positive impact on SDG 3 (health)
            """)


if __name__ == "__main__":
    main()
