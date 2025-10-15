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
import re

from dotenv import load_dotenv
load_dotenv()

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
    """Process uploaded Excel file for SDG mapping with enhanced columns"""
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
        
        # Add new columns for mapping results in the specified order with enhanced SDG columns
        df['SDG_Number'] = ""  # NEW: e.g., "SDG 1"
        df['SDG_Title'] = ""   # NEW: e.g., "No Poverty"
        df['SDG_Priority'] = ""  # NEW: e.g., "High/Medium/Low"
        df['SDG_Target_Number'] = ""  # NEW: e.g., "1.1", "1.3"
        df['SDG_Target_Description'] = ""  # NEW: Target description
        df['SDG_Mapping_Priority_Ranking'] = ""  # Original combined column (kept for backward compatibility)
        df['Reasoning_SDG_Targets'] = ""
        df['AWESOME_Framework_Dimensions'] = ""
        df['Reasoning_Dimensions'] = ""
        df['AWESOME_Framework_Domains'] = ""
        df['Reasoning_Domains'] = ""
        df['Factor_Type_Explanation'] = ""
        df['Confidence_Level'] = ""
        df['SDG_Knowledge_Used'] = ""
        df['Framework_Knowledge_Used'] = ""
        df['Final_Prompt'] = ""
        df['Date_Time'] = ""  # Will be filled during download
        
        return df, 'Interview_Segment'
        
    except Exception as e:
        st.error(f"Error processing Excel file: {str(e)}")
        return None, None

def extract_sdg_details(sdg_text):
    """Extract ALL related SDG numbers, titles, priorities, and target information from SDG mapping text"""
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
        
        # Extract priority - look for priority indicators (use first found priority)
        priority_match = re.search(r'Priority:\s*(High|Medium|Low)', sdg_text, re.IGNORECASE)
        if priority_match:
            sdg_priority = priority_match.group(1).capitalize()
        else:
            # Try to infer priority from context
            if re.search(r'primary|main|key|high', sdg_text, re.IGNORECASE):
                sdg_priority = "High"
            elif re.search(r'secondary|medium|moderate', sdg_text, re.IGNORECASE):
                sdg_priority = "Medium"
            elif re.search(r'tertiary|low|minor', sdg_text, re.IGNORECASE):
                sdg_priority = "Low"
            else:
                sdg_priority = ""
        
        # Extract ALL target numbers - look for patterns like "Target X.X" or "X.X"
        target_matches = re.findall(r'Target\s*(\d+\.\d+)', sdg_text, re.IGNORECASE)
        if not target_matches:
            # Fallback to finding standalone target numbers
            target_matches = re.findall(r'(\d+\.\d+)', sdg_text)
        
        if target_matches:
            # Remove duplicates while preserving order
            unique_targets = list(dict.fromkeys(target_matches))
            target_numbers = ", ".join(unique_targets)
            
            # Try to extract target descriptions for each target
            target_descriptions = []
            for target_num in unique_targets:
                desc_pattern = rf'Target\s*{re.escape(target_num)}[:\-\s]*([^.]*(?:\.[^.]*)*?)(?:Target|\n|SDG|$)'
                desc_match = re.search(desc_pattern, sdg_text, re.IGNORECASE | re.DOTALL)
                if desc_match:
                    description = desc_match.group(1).strip()
                    # Clean up the description
                    description = re.sub(r'\s+', ' ', description)
                    if len(description) > 150:  # Shorter per target to fit multiple
                        description = description[:150] + "..."
                    if description:
                        target_descriptions.append(f"Target {target_num}: {description}")
            
            target_description = " | ".join(target_descriptions) if target_descriptions else ""
        else:
            target_numbers = ""
            target_description = ""
        
        return sdg_numbers, sdg_titles_list, sdg_priority, target_numbers, target_description
        
    except Exception as e:
        return "", "", "", "", ""

def map_single_interview_to_sdg(interview_text, mapping_store, gemini_api_key):
    """Map a single interview text to SDG goals using framework knowledge with enhanced target information"""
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
        sdg_docs = sdg_retriever.get_relevant_documents(f"SDG goals targets indicators related to: {interview_text[:200]}")
        sdg_knowledge = "\n\n".join([doc.page_content for doc in sdg_docs])
        
        # Get framework research for domain classification
        framework_docs = sdg_retriever.get_relevant_documents("AWESOME Framework components")
        framework_knowledge = "\n\n".join([doc.page_content for doc in framework_docs])
        
        # Enhanced mapping prompt for single interview
        mapping_prompt = f"""
Your Role is to provide critical and unbiased annotation of the interview data . Analyze the following interview text and map it to ALL relevant UN Sustainable Development Goals using the AWESOME Framework.

**INTERVIEW TEXT TO ANALYZE:**
{interview_text}

**SDG FRAMEWORK KNOWLEDGE:**
{sdg_knowledge}

**AWESOME FRAMEWORK KNOWLEDGE:**
{framework_knowledge}

**INSTRUCTIONS:**
Provide a detailed analysis with the following specific sections. Use exactly these headers and format:

**SDG MAPPING (WITH PRIORITY RANKING):**
[List ALL relevant SDG goals with specific format. Include multiple SDGs if applicable:]
[Primary: "SDG X: Title (Priority: High)"]
[Secondary: "SDG Y: Title (Priority: Medium)"] 
[Tertiary: "SDG Z: Title (Priority: Low)"]
[Include specific TARGET numbers and descriptions for each relevant SDG, e.g., "Target 1.1: Eradicate extreme poverty", "Target 4.1: Ensure inclusive education"]

**REASONING (BASED ON SDG TARGETS):**
[Detailed explanation covering ALL identified SDGs and their specific targets - reference exact target numbers - 3-4 sentences covering multiple SDGs]

**AWESOME FRAMEWORK DIMENSIONS:**
[Identify relevant dimensions from the AWESOME Framework]

**REASONING DIMENSIONS:**
[Explain why these dimensions apply - 1-2 sentences]

**AWESOME FRAMEWORK DOMAINS:**
[Identify relevant domains from the AWESOME Framework]

**REASONING DOMAINS:**
[Explain why these domains apply - 1-2 sentences]

**FACTOR TYPE (WITH EXPLANATION):**
[Identify factor type and provide brief explanation]

**CONFIDENCE (HIGH/MEDIUM/LOW):**
[State confidence level with brief justification]

**IMPORTANT:** 
- Identify ALL relevant SDG goals, not just one primary goal
- Include specific target numbers (e.g., 1.1, 1.3, 2.2, 4.1) for each SDG
- Rank SDGs by relevance (Primary/Secondary/Tertiary)
- Be comprehensive in your SDG identification

Please provide the complete analysis following this exact format:
"""
        
        # Generate mapping response
        response = llm.invoke([HumanMessage(content=mapping_prompt)])
        
        # Return response content along with the knowledge used
        return response.content, sdg_knowledge, framework_knowledge
        
    except Exception as e:
        return f"Error in mapping: {str(e)}", "", ""

def process_excel_rows_for_sdg_mapping(df, text_column, mapping_store, gemini_api_key):
    """Process each row in the Excel file for SDG mapping with enhanced column extraction"""
    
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
                    'SDG_Number', 'SDG_Title', 'SDG_Priority', 'SDG_Target_Number', 
                    'SDG_Target_Description', 'SDG_Mapping_Priority_Ranking', 
                    'Reasoning_SDG_Targets', 'AWESOME_Framework_Dimensions', 
                    'Reasoning_Dimensions', 'AWESOME_Framework_Domains', 
                    'Reasoning_Domains', 'Factor_Type_Explanation', 
                    'Confidence_Level', 'SDG_Knowledge_Used', 
                    'Framework_Knowledge_Used', 'Final_Prompt'
                ]
                
                for col in empty_columns:
                    if col in ['SDG_Mapping_Priority_Ranking', 'Final_Prompt']:
                        df.at[index, col] = "No content to analyze"
                    else:
                        df.at[index, col] = "N/A"
                continue
            
            # Get SDG mapping for this interview text
            mapping_result, sdg_knowledge_used, framework_knowledge_used = map_single_interview_to_sdg(
                interview_text, mapping_store, gemini_api_key
            )
            
            # Store the knowledge used in columns
            df.at[index, 'SDG_Knowledge_Used'] = sdg_knowledge_used if sdg_knowledge_used else "No SDG knowledge retrieved"
            df.at[index, 'Framework_Knowledge_Used'] = framework_knowledge_used if framework_knowledge_used else "No framework knowledge retrieved"
            df.at[index, 'Final_Prompt'] = mapping_result
            
            # Parse the mapping result to extract components
            try:
                # Extract SDG Mapping with Priority Ranking (original combined format)
                if "**SDG MAPPING (WITH PRIORITY RANKING):**" in mapping_result:
                    sdg_section = extract_section(mapping_result, "**SDG MAPPING (WITH PRIORITY RANKING):**", "**REASONING (BASED ON SDG TARGETS):**")
                    df.at[index, 'SDG_Mapping_Priority_Ranking'] = sdg_section
                    
                    # Extract detailed SDG information from the mapping section
                    sdg_numbers, sdg_titles_list, sdg_priority, target_numbers, target_descriptions = extract_sdg_details(sdg_section)
                    
                    df.at[index, 'SDG_Number'] = sdg_numbers if sdg_numbers else "Not specified"
                    df.at[index, 'SDG_Title'] = sdg_titles_list if sdg_titles_list else "Not specified"
                    df.at[index, 'SDG_Priority'] = sdg_priority if sdg_priority else "Not specified"
                    df.at[index, 'SDG_Target_Number'] = target_numbers if target_numbers else "Not specified"
                    df.at[index, 'SDG_Target_Description'] = target_descriptions if target_descriptions else "Not specified"
                else:
                    df.at[index, 'SDG_Mapping_Priority_Ranking'] = "Unable to identify specific SDG"
                    df.at[index, 'SDG_Number'] = "Unable to identify"
                    df.at[index, 'SDG_Title'] = "Unable to identify"
                    df.at[index, 'SDG_Priority'] = "Unable to identify"
                    df.at[index, 'SDG_Target_Number'] = "Unable to identify"
                    df.at[index, 'SDG_Target_Description'] = "Unable to identify"
                
                # Extract other sections (same as before)
                if "**REASONING (BASED ON SDG TARGETS):**" in mapping_result:
                    reasoning_section = extract_section(mapping_result, "**REASONING (BASED ON SDG TARGETS):**", "**AWESOME FRAMEWORK DIMENSIONS:**")
                    df.at[index, 'Reasoning_SDG_Targets'] = reasoning_section
                else:
                    df.at[index, 'Reasoning_SDG_Targets'] = "Reasoning not available"
                
                if "**AWESOME FRAMEWORK DIMENSIONS:**" in mapping_result:
                    dimensions_section = extract_section(mapping_result, "**AWESOME FRAMEWORK DIMENSIONS:**", "**REASONING DIMENSIONS:**")
                    df.at[index, 'AWESOME_Framework_Dimensions'] = dimensions_section
                else:
                    df.at[index, 'AWESOME_Framework_Dimensions'] = "Not specified"
                
                if "**REASONING DIMENSIONS:**" in mapping_result:
                    reasoning_dim_section = extract_section(mapping_result, "**REASONING DIMENSIONS:**", "**AWESOME FRAMEWORK DOMAINS:**")
                    df.at[index, 'Reasoning_Dimensions'] = reasoning_dim_section
                else:
                    df.at[index, 'Reasoning_Dimensions'] = "Not specified"
                
                if "**AWESOME FRAMEWORK DOMAINS:**" in mapping_result:
                    domains_section = extract_section(mapping_result, "**AWESOME FRAMEWORK DOMAINS:**", "**REASONING DOMAINS:**")
                    df.at[index, 'AWESOME_Framework_Domains'] = domains_section
                else:
                    df.at[index, 'AWESOME_Framework_Domains'] = "Not specified"
                
                if "**REASONING DOMAINS:**" in mapping_result:
                    reasoning_dom_section = extract_section(mapping_result, "**REASONING DOMAINS:**", "**FACTOR TYPE (WITH EXPLANATION):**")
                    df.at[index, 'Reasoning_Domains'] = reasoning_dom_section
                else:
                    df.at[index, 'Reasoning_Domains'] = "Not specified"
                
                if "**FACTOR TYPE (WITH EXPLANATION):**" in mapping_result:
                    factor_section = extract_section(mapping_result, "**FACTOR TYPE (WITH EXPLANATION):**", "**CONFIDENCE (HIGH/MEDIUM/LOW):**")
                    df.at[index, 'Factor_Type_Explanation'] = factor_section
                else:
                    df.at[index, 'Factor_Type_Explanation'] = "Not specified"
                
                if "**CONFIDENCE (HIGH/MEDIUM/LOW):**" in mapping_result:
                    confidence_section = extract_section(mapping_result, "**CONFIDENCE (HIGH/MEDIUM/LOW):**", None)
                    df.at[index, 'Confidence_Level'] = confidence_section
                else:
                    df.at[index, 'Confidence_Level'] = "Not specified"
                
            except Exception as parse_error:
                # If parsing fails, store basic information
                df.at[index, 'SDG_Number'] = "Parsing error"
                df.at[index, 'SDG_Title'] = "See Final_Prompt"
                df.at[index, 'SDG_Priority'] = "See Final_Prompt"
                df.at[index, 'SDG_Target_Number'] = "See Final_Prompt"
                df.at[index, 'SDG_Target_Description'] = "See Final_Prompt"
                df.at[index, 'SDG_Mapping_Priority_Ranking'] = "Parsing error - see Final_Prompt"
                df.at[index, 'Reasoning_SDG_Targets'] = "See Final_Prompt for details"
                df.at[index, 'AWESOME_Framework_Dimensions'] = "See Final_Prompt"
                df.at[index, 'Reasoning_Dimensions'] = "See Final_Prompt"
                df.at[index, 'AWESOME_Framework_Domains'] = "See Final_Prompt"
                df.at[index, 'Reasoning_Domains'] = "See Final_Prompt"
                df.at[index, 'Factor_Type_Explanation'] = "See Final_Prompt"
                df.at[index, 'Confidence_Level'] = "See Final_Prompt"
            
        except Exception as e:
            # Handle processing errors
            error_columns = [
                'SDG_Number', 'SDG_Title', 'SDG_Priority', 'SDG_Target_Number', 
                'SDG_Target_Description', 'SDG_Mapping_Priority_Ranking', 
                'Reasoning_SDG_Targets', 'AWESOME_Framework_Dimensions', 
                'Reasoning_Dimensions', 'AWESOME_Framework_Domains', 
                'Reasoning_Domains', 'Factor_Type_Explanation', 
                'Confidence_Level', 'SDG_Knowledge_Used', 
                'Framework_Knowledge_Used'
            ]
            
            for col in error_columns:
                df.at[index, col] = "Error"
            
            df.at[index, 'Final_Prompt'] = f"Error occurred during processing: {str(e)}"
    
    progress_bar.progress(1.0)
    status_text.text("✅ Processing completed!")
    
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
    """Create downloadable Excel file with timestamp and enhanced column structure"""
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    file_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    
    # Add Date & Time to all rows
    df['Date_Time'] = current_time
    
    # Enhanced column order with new SDG detail columns
    column_order = [
        'Interview_Segment',
        'SDG_Number',                    # NEW: e.g., "SDG 1"
        'SDG_Title',                     # NEW: e.g., "No Poverty"
        'SDG_Priority',                  # NEW: e.g., "High"
        'SDG_Target_Number',             # NEW: e.g., "1.1"
        'SDG_Target_Description',        # NEW: Target description
        'SDG_Mapping_Priority_Ranking',  # Original combined (for compatibility)
        'Reasoning_SDG_Targets',
        'AWESOME_Framework_Dimensions',
        'Reasoning_Dimensions',
        'AWESOME_Framework_Domains', 
        'Reasoning_Domains',
        'Factor_Type_Explanation',
        'Confidence_Level',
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
        <p>Upload Excel file with interview data • Enhanced mapping with separate SDG columns and target information</p>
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
                                with_targets = len(df_final[~df_final['SDG_Target_Number'].str.contains('Not specified|Unable|N/A', na=False)])
                                st.metric("With Targets", with_targets)
                            
                            # Show preview of enhanced results
                            st.subheader("🔍 Enhanced Results Preview")
                            
                            # Display key enhanced columns
                            display_columns = [
                                'Interview_Segment', 
                                'SDG_Number',
                                'SDG_Title', 
                                'SDG_Priority',
                                'SDG_Target_Number',
                                'SDG_Target_Description',
                                'Confidence_Level'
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
        
        🆕 **Multiple SDG Mapping:**
        - `SDG_Number`: e.g., "SDG 1, SDG 4, SDG 6"
        - `SDG_Title`: e.g., "No Poverty, Quality Education, Clean Water"
        - `SDG_Priority`: Overall priority level
        - `SDG_Target_Number`: e.g., "1.1, 4.1, 6.1"
        - `SDG_Target_Description`: All relevant target descriptions
        
        **How to use:**
        
        1. **Upload Excel File**: Choose your Excel file
        2. **Select Column**: Pick interview/text column
        3. **Start Processing**: Maps to ALL relevant SDGs
        4. **Download Results**: Get comprehensive SDG mapping
        
        **Key Features:**
        - **Comprehensive Mapping**: Identifies all related SDGs
        - **Multiple Targets**: All relevant targets per interview
        - **Priority Ranking**: Primary/Secondary/Tertiary classification
        - **Comma-Separated**: Easy to parse and analyze
        
        **Perfect For:**
        - Multi-SDG impact analysis
        - Cross-goal alignment studies
        - Comprehensive SDG reporting
        - Thematic SDG clustering
        """)
        
        # Enhanced output format
        with st.expander("📋 Enhanced Output Format"):
            st.markdown("""
            **Enhanced Column Structure:**
            
            | Column | Example | Description |
            |--------|---------|-------------|
            | `SDG_Number` | "SDG 1, SDG 4, SDG 6" | All related SDG identifiers |
            | `SDG_Title` | "No Poverty, Quality Education, Clean Water" | All corresponding titles |
            | `SDG_Priority` | "High" | Overall mapping priority |
            | `SDG_Target_Number` | "1.1, 4.1, 6.1" | All relevant target numbers |
            | `SDG_Target_Description` | "Target 1.1: Eradicate poverty | Target 4.1: Inclusive education..." | All target descriptions |
            
            **Multi-SDG Benefits:**
            - Comprehensive SDG coverage
            - Cross-goal relationship analysis  
            - Multiple target identification
            - Thematic clustering capabilities
            - Enhanced research insights
            """)
        
        # Sample enhanced data
        with st.expander("📊 Sample Enhanced Output"):
            sample_enhanced = pd.DataFrame({
                'SDG_Number': ['SDG 1, SDG 10', 'SDG 4, SDG 5', 'SDG 6, SDG 3, SDG 11'],
                'SDG_Title': ['No Poverty, Reduced Inequalities', 'Quality Education, Gender Equality', 'Clean Water, Health, Sustainable Cities'],
                'SDG_Priority': ['High', 'Medium', 'High'],
                'SDG_Target_Number': ['1.1, 10.2', '4.1, 5.1', '6.1, 3.8, 11.1'],
                'Confidence_Level': ['High', 'Medium', 'High']
            })
            st.dataframe(sample_enhanced, use_container_width=True)
        
        # Analysis benefits
        with st.expander("📈 Analysis Benefits"):
            st.markdown("""
            **Multi-SDG Analysis Capabilities:**
            
            ✅ **Comprehensive Mapping**: Map to ALL relevant SDGs per interview
            ✅ **Cross-Goal Analysis**: Identify SDG interconnections
            ✅ **Multi-Target Tracking**: All relevant targets captured
            ✅ **Thematic Clustering**: Group interviews by SDG combinations
            ✅ **Priority Ranking**: Understand primary vs secondary SDG relevance
            ✅ **Advanced Filtering**: Filter by any SDG in the comma-separated list
            
            **Perfect for:**
            - Comprehensive impact assessment
            - Multi-sectoral analysis
            - SDG interlinkage studies
            - Holistic development planning
            - Cross-goal reporting
            - Research publications
            """)


if __name__ == "__main__":
    main()