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

# Visualization libraries
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as pltpip 
import seaborn as sns
import numpy as np
import altair as alt
from wordcloud import WordCloud
import networkx as nx
import plotly.figure_factory as ff
from collections import Counter
import squarify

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
    page_title="SDG Chat Mapper with Visualizations",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS for better UI with visualization containers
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
    
    .viz-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #007ACC;
    }
    
    .status-success {
        color: #4CAF50;
        font-weight: bold;
    }
    
    .status-error {
        color: #f44336;
        font-weight: bold;
    }

    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# SDG Colors and Information
SDG_COLORS = {
    1: '#E5243B', 2: '#DDA63A', 3: '#4C9F38', 4: '#C5192D', 5: '#FF3A21',
    6: '#26BDE2', 7: '#FCC30B', 8: '#A21942', 9: '#FD6925', 10: '#DD1367',
    11: '#FD9D24', 12: '#BF8B2E', 13: '#3F7E44', 14: '#0A97D9', 15: '#56C02B',
    16: '#00689D', 17: '#19486A'
}

SDG_TITLES = {
    1: 'No Poverty', 2: 'Zero Hunger', 3: 'Good Health and Well-being',
    4: 'Quality Education', 5: 'Gender Equality', 6: 'Clean Water and Sanitation',
    7: 'Affordable and Clean Energy', 8: 'Decent Work and Economic Growth',
    9: 'Industry, Innovation and Infrastructure', 10: 'Reduced Inequalities',
    11: 'Sustainable Cities and Communities', 12: 'Responsible Consumption and Production',
    13: 'Climate Action', 14: 'Life Below Water', 15: 'Life on Land',
    16: 'Peace, Justice and Strong Institutions', 17: 'Partnerships for the Goals'
}

# Keep all the existing functions (load_sdg_framework_knowledge, process_excel_file, etc.)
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
                print(f"🔍 Found Excel file: {file_path}")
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

def colorize_output(text: str) -> str:
    """Convert plain text into HTML with colors for Streamlit."""
    text = re.sub(r'(\d+\.\s*SDG)', r'<br>\1', text)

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

    text = text.replace("Targets:", '<span style="color:#ad8911;font-weight:bold;">Targets:</span>')
    text = text.replace("Indicators:", '<span style="color:#00b19a;font-weight:bold;">Indicators:</span>')

    return text

# NEW VISUALIZATION FUNCTIONS
def parse_sdg_analysis(result_text):
    """Parse the SDG analysis result to extract structured data for visualizations"""
    parsed_data = {
        'sdgs': [],
        'awesome_dimensions': [],
        'awesome_domains': [],
        'factor_types': [],
        'impact_distribution': Counter()
    }
    
    lines = result_text.split('\n')
    current_section = None
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Identify sections
        if 'SDG MAPPING:' in line:
            current_section = 'sdg'
        elif 'AWESOME DIMENSIONS:' in line:
            current_section = 'dimensions'
        elif 'AWESOME DOMAINS:' in line:
            current_section = 'domains'
        elif 'FACTOR TYPE:' in line:
            current_section = 'factors'
        elif any(keyword in line.upper() for keyword in ['REASONING']):
            current_section = None
            
        # Parse SDG entries
        if current_section == 'sdg' and re.match(r'^\d+\.', line):
            sdg_match = re.search(r'SDG (\d+)', line)
            impact_match = re.search(r'Impact: (.*?)(?:\.|$)', line)
            targets_match = re.search(r'Targets: (.*?),', line)
            
            if sdg_match:
                sdg_num = int(sdg_match.group(1))
                impact = impact_match.group(1) if impact_match else 'Unknown'
                targets = targets_match.group(1) if targets_match else ''
                
                parsed_data['sdgs'].append({
                    'sdg_number': sdg_num,
                    'title': SDG_TITLES.get(sdg_num, f'SDG {sdg_num}'),
                    'impact': impact.strip(),
                    'targets': targets.strip(),
                    'color': SDG_COLORS.get(sdg_num, '#333333')
                })
                parsed_data['impact_distribution'][impact.strip()] += 1
                
        # Parse AWESOME dimensions and domains
        elif current_section == 'dimensions' and re.match(r'^\d+\.', line):
            dimension = re.sub(r'^\d+\.\s*', '', line)
            parsed_data['awesome_dimensions'].append(dimension.strip())
            
        elif current_section == 'domains' and re.match(r'^\d+\.', line):
            domain = re.sub(r'^\d+\.\s*', '', line)
            parsed_data['awesome_domains'].append(domain.strip())
            
        elif current_section == 'factors' and re.match(r'^\d+\.', line):
            factor = re.sub(r'^\d+\.\s*', '', line)
            parsed_data['factor_types'].append(factor.strip())
    
    return parsed_data

def create_sdg_impact_donut_chart(parsed_data):
    """Create a donut chart for SDG impact distribution"""
    if not parsed_data['impact_distribution']:
        return None
        
    impact_colors = {
        'Direct Positive Impact': '#00C851',
        'Indirect Positive Impact': '#39CCCC',
        'No Impact': '#FFBB33',
        'Direct Negative Impact': '#FF4444',
        'Indirect Negative Impact': '#FF8800',
        'More info needed': '#AA66CC'
    }
    
    labels = list(parsed_data['impact_distribution'].keys())
    values = list(parsed_data['impact_distribution'].values())
    colors = [impact_colors.get(label, '#333333') for label in labels]
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=.4,
        marker_colors=colors,
        textinfo='label+percent',
        textfont_size=12,
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>"
    )])
    
    fig.update_layout(
        title={
            'text': "SDG Impact Distribution",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'family': 'Arial Black'}
        },
        showlegend=True,
        height=400,
        margin=dict(t=60, b=60, l=60, r=60)
    )
    
    return fig

def create_sdg_radar_chart(parsed_data):
    """Create a radar chart for SDG coverage"""
    if not parsed_data['sdgs']:
        return None
        
    # Create a mapping of all SDGs to their presence
    sdg_presence = {i: 0 for i in range(1, 18)}
    impact_weights = {
        'Direct Positive Impact': 5,
        'Indirect Positive Impact': 3,
        'No Impact': 0,
        'Direct Negative Impact': -3,
        'Indirect Negative Impact': -1,
        'More info needed': 1
    }
    
    for sdg in parsed_data['sdgs']:
        weight = impact_weights.get(sdg['impact'], 0)
        sdg_presence[sdg['sdg_number']] = max(weight, 0)  # Keep only positive impacts for radar
    
    categories = [f"SDG {i}" for i in range(1, 18)]
    values = list(sdg_presence.values())
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='SDG Coverage',
        line_color='rgb(180, 151, 231)',
        fillcolor='rgba(180, 151, 231, 0.6)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 5]
            )),
        showlegend=True,
        title={
            'text': "SDG Coverage Radar",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'family': 'Arial Black'}
        },
        height=500
    )
    
    return fig

def create_awesome_dimensions_bar_chart(parsed_data):
    """Create a horizontal bar chart for AWESOME dimensions"""
    if not parsed_data['awesome_dimensions']:
        return None
        
    # Count occurrences and create chart
    dimensions = parsed_data['awesome_dimensions'][:10]  # Limit to top 10
    
    fig = go.Figure([go.Bar(
        y=dimensions,
        x=[1] * len(dimensions),  # Equal weight for presence
        orientation='h',
        marker_color='rgba(55, 83, 109, 0.8)',
        text=dimensions,
        textposition='inside',
        textfont=dict(color='white', size=12)
    )])
    
    fig.update_layout(
        title={
            'text': "AWESOME Framework Dimensions",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'family': 'Arial Black'}
        },
        xaxis_title="Relevance",
        yaxis_title="Dimensions",
        height=max(300, len(dimensions) * 40),
        margin=dict(l=200, r=60, t=60, b=60)
    )
    
    return fig

def create_network_graph(parsed_data):
    """Create a network graph showing relationships between SDGs and AWESOME dimensions"""
    if not parsed_data['sdgs'] or not parsed_data['awesome_dimensions']:
        return None
        
    # Create network
    G = nx.Graph()
    
    # Add SDG nodes
    for sdg in parsed_data['sdgs']:
        G.add_node(f"SDG {sdg['sdg_number']}", 
                   type='sdg', 
                   color=sdg['color'],
                   impact=sdg['impact'])
    
    # Add AWESOME dimension nodes
    for dim in parsed_data['awesome_dimensions'][:5]:  # Limit for clarity
        G.add_node(dim[:20] + "..." if len(dim) > 20 else dim, 
                   type='dimension', 
                   color='#FFA500')
    
    # Add edges (connections) - simplified for visualization
    sdg_nodes = [n for n in G.nodes() if n.startswith('SDG')]
    dim_nodes = [n for n in G.nodes() if not n.startswith('SDG')]
    
    # Connect each dimension to relevant SDGs (simplified logic)
    for dim in dim_nodes[:3]:  # Limit connections
        for sdg in sdg_nodes[:3]:
            G.add_edge(dim, sdg)
    
    # Generate layout
    pos = nx.spring_layout(G, k=3, iterations=50)
    
    # Create traces
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    node_x = []
    node_y = []
    node_text = []
    node_colors = []
    
    for node in G.nodes(data=True):
        x, y = pos[node[0]]
        node_x.append(x)
        node_y.append(y)
        node_text.append(node[0])
        node_colors.append(node[1].get('color', '#888888'))
    
    # Create figure
    fig = go.Figure()
    
    # Add edges
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y,
                            line=dict(width=1, color='#888'),
                            hoverinfo='none',
                            mode='lines'))
    
    # Add nodes
    fig.add_trace(go.Scatter(x=node_x, y=node_y,
                            mode='markers+text',
                            hoverinfo='text',
                            text=node_text,
                            textposition="middle center",
                            marker=dict(size=30,
                                       color=node_colors,
                                       line=dict(width=2, color='white'))))
    
    fig.update_layout(title={
        'text': "SDG-AWESOME Network",
        'x': 0.5,
        'xanchor': 'center',
        'font': {'size': 18, 'family': 'Arial Black'}
    },
                     showlegend=False,
                     hovermode='closest',
                     margin=dict(b=20,l=5,r=5,t=40),
                     annotations=[ dict(
                         text="Network showing relationships between SDGs and AWESOME dimensions",
                         showarrow=False,
                         xref="paper", yref="paper",
                         x=0.005, y=-0.002,
                         xanchor='left', yanchor='bottom',
                         font=dict(color='#888888', size=12)
                     )],
                     xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                     yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                     height=500)
    
    return fig

def create_treemap_visualization(parsed_data):
    """Create a treemap for SDG distribution"""
    if not parsed_data['sdgs']:
        return None
        
    # Prepare data for treemap
    sdg_data = []
    for sdg in parsed_data['sdgs']:
        impact_weight = {
            'Direct Positive Impact': 10,
            'Indirect Positive Impact': 7,
            'No Impact': 3,
            'Direct Negative Impact': 8,
            'Indirect Negative Impact': 5,
            'More info needed': 4
        }.get(sdg['impact'], 3)
        
        sdg_data.append({
            'label': f"SDG {sdg['sdg_number']}\n{sdg['title'][:20]}...",
            'value': impact_weight,
            'color': sdg['color'],
            'impact': sdg['impact']
        })
    
    # Create treemap
    labels = [item['label'] for item in sdg_data]
    values = [item['value'] for item in sdg_data]
    colors = [item['color'] for item in sdg_data]
    
    fig = go.Figure(go.Treemap(
        labels=labels,
        values=values,
        parents=[""] * len(labels),
        marker_colors=colors,
        textinfo="label+value",
        textfont_size=12,
        hovertemplate="<b>%{label}</b><br>Impact Weight: %{value}<extra></extra>"
    ))
    
    fig.update_layout(
        title={
            'text': "SDG Impact Treemap",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'family': 'Arial Black'}
        },
        height=400
    )
    
    return fig

def create_wordcloud_visualization(text_input):
    """Create a word cloud from the input text"""
    try:
        # Clean text
        cleaned_text = re.sub(r'[^\w\s]', ' ', text_input.lower())
        cleaned_text = ' '.join([word for word in cleaned_text.split() if len(word) > 3])
        
        if not cleaned_text.strip():
            return None
            
        # Generate word cloud
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            colormap='viridis',
            max_words=50,
            relative_scaling=0.5,
            random_state=42
        ).generate(cleaned_text)
        
        # Convert to plotly figure
        fig = px.imshow(wordcloud.to_array())
        fig.update_layout(
            title={
                'text': "Input Text Word Cloud",
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 18, 'family': 'Arial Black'}
            },
            xaxis={'visible': False},
            yaxis={'visible': False},
            height=400
        )
        
        return fig
    except Exception as e:
        return None

def create_timeline_chart(parsed_data):
    """Create a timeline chart for factor types (cause-effect relationships)"""
    if not parsed_data['factor_types']:
        return None
        
    # Create timeline data
    timeline_data = []
    for i, factor in enumerate(parsed_data['factor_types'][:8]):  # Limit to 8 for clarity
        timeline_data.append({
            'Task': f'Factor {i+1}',
            'Start': i,
            'Finish': i + 0.8,
            'Resource': factor[:50] + "..." if len(factor) > 50 else factor
        })
    
    fig = px.timeline(timeline_data, 
                     x_start="Start", 
                     x_end="Finish", 
                     y="Task",
                     color="Resource",
                     title="Factor Type Timeline")
    
    fig.update_layout(
        title={
            'text': "Cause-Effect Factor Timeline",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'family': 'Arial Black'}
        },
        xaxis_title="Sequence",
        height=max(300, len(timeline_data) * 40),
        showlegend=False
    )
    
    return fig

def create_gauge_chart(parsed_data):
    """Create gauge charts for different metrics"""
    if not parsed_data['sdgs']:
        return None
        
    # Calculate SDG coverage percentage
    sdg_coverage = len(parsed_data['sdgs']) / 17 * 100
    
    # Calculate positive impact percentage
    positive_impacts = sum(1 for sdg in parsed_data['sdgs'] 
                          if 'Positive' in sdg['impact'])
    positive_percentage = positive_impacts / len(parsed_data['sdgs']) * 100 if parsed_data['sdgs'] else 0
    
    # Create subplot with gauges
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{'type': 'indicator'}, {'type': 'indicator'}]],
        subplot_titles=("SDG Coverage", "Positive Impact")
    )
    
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=sdg_coverage,
        title={'text': "Coverage %"},
        gauge={'axis': {'range': [None, 100]},
               'bar': {'color': "darkblue"},
               'steps': [
                   {'range': [0, 25], 'color': "lightgray"},
                   {'range': [25, 50], 'color': "gray"},
                   {'range': [50, 75], 'color': "lightgreen"},
                   {'range': [75, 100], 'color': "green"}],
               'threshold': {'line': {'color': "red", 'width': 4},
                           'thickness': 0.75,
                           'value': 90}}),
        row=1, col=1)
    
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=positive_percentage,
        title={'text': "Positive %"},
        gauge={'axis': {'range': [None, 100]},
               'bar': {'color': "green"},
               'steps': [
                   {'range': [0, 30], 'color': "lightgray"},
                   {'range': [30, 70], 'color': "yellow"},
                   {'range': [70, 100], 'color': "lightgreen"}]},
        row=1, col=2))
    
    fig.update_layout(
        title={
            'text': "Analysis Metrics Dashboard",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'family': 'Arial Black'}
        },
        height=400
    )
    
    return fig

def create_sunburst_chart(parsed_data):
    """Create a sunburst chart for hierarchical SDG data"""
    if not parsed_data['sdgs']:
        return None
        
    # Prepare hierarchical data
    labels = ["SDG Analysis"]
    parents = [""]
    values = [len(parsed_data['sdgs'])]
    colors = ["#ffffff"]
    
    # Group by impact type
    impact_groups = {}
    for sdg in parsed_data['sdgs']:
        impact = sdg['impact']
        if impact not in impact_groups:
            impact_groups[impact] = []
        impact_groups[impact].append(sdg)
    
    # Add impact type level
    for impact, sdgs in impact_groups.items():
        labels.append(impact)
        parents.append("SDG Analysis")
        values.append(len(sdgs))
        impact_color = {
            'Direct Positive Impact': '#00C851',
            'Indirect Positive Impact': '#39CCCC',
            'No Impact': '#FFBB33',
            'Direct Negative Impact': '#FF4444',
            'Indirect Negative Impact': '#FF8800',
            'More info needed': '#AA66CC'
        }.get(impact, '#888888')
        colors.append(impact_color)
        
        # Add individual SDGs
        for sdg in sdgs:
            labels.append(f"SDG {sdg['sdg_number']}")
            parents.append(impact)
            values.append(1)
            colors.append(sdg['color'])
    
    fig = go.Figure(go.Sunburst(
        labels=labels,
        parents=parents,
        values=values,
        branchvalues="total",
        marker=dict(colors=colors),
        hovertemplate="<b>%{label}</b><br>Count: %{value}<extra></extra>"
    ))
    
    fig.update_layout(
        title={
            'text': "SDG Analysis Hierarchy",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'family': 'Arial Black'}
        },
        height=500
    )
    
    return fig

def create_heatmap_correlation(parsed_data):
    """Create a heatmap showing SDG correlations (simplified)"""
    if not parsed_data['sdgs'] or len(parsed_data['sdgs']) < 2:
        return None
        
    # Create a simple correlation matrix based on co-occurrence
    sdg_numbers = [sdg['sdg_number'] for sdg in parsed_data['sdgs']]
    unique_sdgs = sorted(list(set(sdg_numbers)))
    
    if len(unique_sdgs) < 2:
        return None
        
    # Simple correlation matrix (all identified SDGs have correlation of 1 with each other)
    corr_matrix = np.ones((len(unique_sdgs), len(unique_sdgs)))
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix,
        x=[f'SDG {sdg}' for sdg in unique_sdgs],
        y=[f'SDG {sdg}' for sdg in unique_sdgs],
        colorscale='RdYlBu',
        hovertemplate="SDG %{x} vs SDG %{y}<br>Correlation: %{z}<extra></extra>"
    ))
    
    fig.update_layout(
        title={
            'text': "SDG Correlation Heatmap",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 18, 'family': 'Arial Black'}
        },
        height=400
    )
    
    return fig

# Enhanced mapping function with visualization data parsing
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
        elif word_count < 50:
            k = 5
        else:
            k = 15  # default number of candidates

        # ---- SDG Retriever
        sdg_retriever = mapping_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k, "filter": {"source_type": "sdg_framework"}},
        )

        threshold = get_dynamic_threshold(interview_text)

        try:
            sdg_docs = sdg_retriever.invoke(f"Find SDG goals targets indicators most related to :{interview_text}")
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
Present each SDG as numbered list (one per line).
Do NOT put multiple SDGs on the same line.  

Example:
1. SDG X: Title, Targets: ..., Indicators: ..., Impact: ...
2. SDG Y: Title, Targets: ..., Indicators: ..., Impact: ...
3. SDG Z: Title, Targets: ..., Indicators: ..., Impact: ...

AWESOME DIMENSIONS:
[Identify relevant dimensions from the AWESOME Framework. presented as numbered list of the dimensions (one per line). No Domains.]

REASONING DIMENSIONS:
[Give 1–2 concise sentences on why each dimension is relevant.  
- Use academic, evidence-based reasoning.  
- Present each explanation as numbered list (one per line). ]

AWESOME DOMAINS:
[Identify relevant domains from the AWESOME Framework. presented as numbered list (one per line)]

REASONING DOMAINS:
[Give 1–2 concise sentences on why each domain is relevant.  
- Use academic, evidence-based reasoning.  
- Present each explanation as numbered list (one per line)]

FACTOR TYPE:
[Map the interview into concise cause–effect statements, when relevant. 
- Cause = main driver or condition.  
- Effect = resulting outcome.  
- Use simple academic verbs (supports, allows, improves, prevents, restricts, hinders).  
- Avoid complex phrasing, quotations e.g "the individual".  
- Write one plain sentence per cause.  
- Keep sentences brief and easy to understand. presented as numbered list (one per line).]  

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
                    return f"Error in LLM: {str(e2)}", "", "", 0, 0, 0, 0.0, None
            else:
                return f"Error in LLM: {str(e)}", "", "", 0, 0, 0, 0.0, None

        end_time = time.time()

        # ---- Token usage
        usage = getattr(response, "usage_metadata", {}) or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        total_tokens = usage.get("total_tokens", input_tokens + output_tokens)
        colored_response = colorize_output(response.content)
        
        # Parse response for visualizations
        parsed_data = parse_sdg_analysis(response.content)

        return (
            colored_response,
            sdg_knowledge,
            framework_knowledge,
            input_tokens,
            output_tokens,
            total_tokens,
            round(end_time - start_time, 2),
            parsed_data
        )

    except Exception as e:
        return f"Error in mapping: {str(e)}", "", "", 0, 0, 0, 0.0, None

# Updated main function with enhanced visualizations
def main():
    """Main function to run the enhanced Streamlit app with visualizations"""
    
    # Page header
    st.markdown('''
    <div class="main-header">
        <h1>🌍 SDG Chat Mapper with Advanced Visualizations</h1>
        <p>Enter text or interview content for real-time SDG mapping, analysis, and interactive visualizations</p>
    </div>
    ''', unsafe_allow_html=True)
    
    # Initialize session state
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'visualization_data' not in st.session_state:
        st.session_state.visualization_data = []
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
        with st.spinner("🔥 Initializing SDG mapping framework..."):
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

            st.session_state.sdg_mapping_store = mapping_store
            st.session_state.sdg_mapping_initialized = True
            st.success("✅ SDG Framework loaded successfully!")

    # Create tabs for different views
    tab1, tab2, tab3 = st.tabs(["💬 Chat Analysis", "📊 Visualizations Dashboard", "📈 Advanced Analytics"])
    
    with tab1:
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
                            with st.spinner("🔥 Analyzing text for SDG mapping..."):
                                # Get mapping result with visualization data
                                result, sdg_knowledge, framework_knowledge, input_tokens, output_tokens, total_tokens, time_taken, parsed_data = map_single_interview_to_sdg(
                                    user_input, st.session_state.sdg_mapping_store, gemini_api_key
                                )
                                
                                # Add to chat history and visualization data
                                timestamp = datetime.now().strftime("%H:%M")
                                st.session_state.chat_history.append((user_input, result, timestamp))
                                
                                if parsed_data:
                                    st.session_state.visualization_data.append({
                                        'timestamp': timestamp,
                                        'input_text': user_input,
                                        'parsed_data': parsed_data
                                    })
                       
                                # Display result
                                st.markdown(f'<div class="mapping-result">', unsafe_allow_html=True)
                                st.markdown(f"**Latest SDG Analysis ({timestamp}):**")
                                st.markdown(result, unsafe_allow_html=True)
                                st.markdown('</div>', unsafe_allow_html=True)

                                # Show statistics
                                st.markdown(f"**Processing Stats:** {time_taken}s | Tokens: {total_tokens} (In: {input_tokens}, Out: {output_tokens})")
                                
                                st.rerun()
                        else:
                            st.error("❌ SDG mapping framework not initialized.")
                    else:
                        st.warning("Please enter some text to analyze.")
            
            with col_btn2:
                if st.button("🗑️ Clear Chat"):
                    st.session_state.chat_history = []
                    st.session_state.visualization_data = []
                    st.rerun()
            
            # Sample texts
            st.subheader("📝 Sample Texts")
            sample_texts = {
                "Education Access": "Many children in rural areas lack access to quality education due to insufficient infrastructure and limited internet connectivity. The nearest school is 10 kilometers away, making daily attendance challenging.",
                "Water Scarcity": "Our community struggles with clean water access. The local well dried up last year, forcing residents to walk several hours to fetch water from distant sources.",
                "Healthcare Barriers": "Pregnant women in our village have difficulty accessing prenatal care due to lack of transportation and absence of trained healthcare workers in the area.",
                "Climate Change Impact": "Rising temperatures and unpredictable rainfall patterns have severely affected crop yields in our farming community. Many families are struggling to maintain their livelihoods as traditional farming methods are no longer effective.",
                "Gender Inequality": "Women in our community face significant barriers in accessing financial services and starting businesses. Cultural norms often prevent them from participating in decision-making processes that affect their lives."
            }
            
            selected_sample = st.selectbox("Try a sample text:", ["Select sample..."] + list(sample_texts.keys()))
            if selected_sample != "Select sample...":
                if st.button(f"Use '{selected_sample}' sample"):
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
            
            # Analytics summary
            st.markdown("**Analytics Summary:**")
            total_analyses = len(st.session_state.visualization_data)
            st.metric("Total Analyses", total_analyses)
            
            if st.session_state.visualization_data:
                latest_data = st.session_state.visualization_data[-1]['parsed_data']
                st.metric("SDGs Identified (Latest)", len(latest_data['sdgs']))
                st.metric("AWESOME Dimensions", len(latest_data['awesome_dimensions']))
            
            # Quick visualization preview
            if st.session_state.visualization_data:
                st.markdown("**Quick Preview:**")
                latest_parsed = st.session_state.visualization_data[-1]['parsed_data']
                
                # Mini impact distribution
                impact_dist = latest_parsed['impact_distribution']
                if impact_dist:
                    st.markdown("**Impact Types:**")
                    for impact, count in impact_dist.most_common(3):
                        st.markdown(f"• {impact}: {count}")
    
    with tab2:
        st.header("📊 Visualizations Dashboard")
        
        if not st.session_state.visualization_data:
            st.info("👆 Analyze some text in the Chat tab to see visualizations here!")
            return
        
        # Get latest analysis data
        latest_analysis = st.session_state.visualization_data[-1]
        parsed_data = latest_analysis['parsed_data']
        input_text = latest_analysis['input_text']
        
        st.markdown(f"**Showing visualizations for analysis at {latest_analysis['timestamp']}**")
        
        # Create visualization columns
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            # SDG Impact Donut Chart
            donut_fig = create_sdg_impact_donut_chart(parsed_data)
            if donut_fig:
                st.plotly_chart(donut_fig, use_container_width=True)
            
            # AWESOME Dimensions Bar Chart
            bar_fig = create_awesome_dimensions_bar_chart(parsed_data)
            if bar_fig:
                st.plotly_chart(bar_fig, use_container_width=True)
                
            # Treemap
            treemap_fig = create_treemap_visualization(parsed_data)
            if treemap_fig:
                st.plotly_chart(treemap_fig, use_container_width=True)
        
        with viz_col2:
            # SDG Radar Chart
            radar_fig = create_sdg_radar_chart(parsed_data)
            if radar_fig:
                st.plotly_chart(radar_fig, use_container_width=True)
            
            # Gauge Chart
            gauge_fig = create_gauge_chart(parsed_data)
            if gauge_fig:
                st.plotly_chart(gauge_fig, use_container_width=True)
                
            # Word Cloud
            wordcloud_fig = create_wordcloud_visualization(input_text)
            if wordcloud_fig:
                st.plotly_chart(wordcloud_fig, use_container_width=True)
        
        # Full-width visualizations
        st.markdown("---")
        
        # Network Graph
        network_fig = create_network_graph(parsed_data)
        if network_fig:
            st.plotly_chart(network_fig, use_container_width=True)
        
        # Timeline Chart
        timeline_fig = create_timeline_chart(parsed_data)
        if timeline_fig:
            st.plotly_chart(timeline_fig, use_container_width=True)
    
    with tab3:
        st.header("📈 Advanced Analytics")
        
        if not st.session_state.visualization_data:
            st.info("👆 Analyze some text to see advanced analytics here!")
            return
        
        # Advanced visualizations
        latest_analysis = st.session_state.visualization_data[-1]
        parsed_data = latest_analysis['parsed_data']
        
        # Two columns for advanced viz
        adv_col1, adv_col2 = st.columns(2)
        
        with adv_col1:
            # Sunburst Chart
            sunburst_fig = create_sunburst_chart(parsed_data)
            if sunburst_fig:
                st.plotly_chart(sunburst_fig, use_container_width=True)
        
        with adv_col2:
            # Heatmap
            heatmap_fig = create_heatmap_correlation(parsed_data)
            if heatmap_fig:
                st.plotly_chart(heatmap_fig, use_container_width=True)
        
        # Historical Analysis (if multiple analyses exist)
        if len(st.session_state.visualization_data) > 1:
            st.markdown("---")
            st.subheader("📈 Historical Analysis Trends")
            
            # Prepare historical data
            historical_data = []
            for i, analysis in enumerate(st.session_state.visualization_data):
                historical_data.append({
                    'Analysis': f'Analysis {i+1}',
                    'Timestamp': analysis['timestamp'],
                    'SDG Count': len(analysis['parsed_data']['sdgs']),
                    'Dimensions': len(analysis['parsed_data']['awesome_dimensions']),
                    'Domains': len(analysis['parsed_data']['awesome_domains']),
                    'Factors': len(analysis['parsed_data']['factor_types'])
                })
            
            hist_df = pd.DataFrame(historical_data)
            
            # Line chart for trends
            fig = px.line(hist_df, x='Analysis', y=['SDG Count', 'Dimensions', 'Domains', 'Factors'],
                         title="Analysis Trends Over Time",
                         labels={'value': 'Count', 'variable': 'Metric'})
            st.plotly_chart(fig, use_container_width=True)
        
        # Detailed Statistics
        st.markdown("---")
        st.subheader("📊 Detailed Statistics")
        
        stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)
        
        with stats_col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Total SDGs", len(parsed_data['sdgs']))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with stats_col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("AWESOME Dimensions", len(parsed_data['awesome_dimensions']))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with stats_col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Domains", len(parsed_data['awesome_domains']))
            st.markdown('</div>', unsafe_allow_html=True)
        
        with stats_col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Factor Types", len(parsed_data['factor_types']))
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Export functionality
        st.markdown("---")
        st.subheader("💾 Export Data")
        
        if st.button("📊 Generate Analysis Report", type="primary"):
            # Create comprehensive report
            report_data = {
                'timestamp': latest_analysis['timestamp'],
                'input_text_preview': latest_analysis['input_text'][:100] + "...",
                'sdg_analysis': {
                    'total_sdgs': len(parsed_data['sdgs']),
                    'sdg_details': parsed_data['sdgs'],
                    'impact_distribution': dict(parsed_data['impact_distribution'])
                },
                'awesome_analysis': {
                    'dimensions': parsed_data['awesome_dimensions'],
                    'domains': parsed_data['awesome_domains'],
                    'factor_types': parsed_data['factor_types']
                }
            }
            
            # Convert to JSON for download
            json_report = json.dumps(report_data, indent=2, ensure_ascii=False)
            
            st.download_button(
                label="💾 Download JSON Report",
                data=json_report,
                file_name=f"sdg_analysis_report_{latest_analysis['timestamp'].replace(':', '-')}.json",
                mime="application/json"
            )
            
            # Also create a CSV summary
            summary_data = []
            for sdg in parsed_data['sdgs']:
                summary_data.append({
                    'SDG_Number': sdg['sdg_number'],
                    'SDG_Title': sdg['title'],
                    'Impact': sdg['impact'],
                    'Targets': sdg['targets'],
                    'Color': sdg['color']
                })
            
            if summary_data:
                summary_df = pd.DataFrame(summary_data)
                csv_data = summary_df.to_csv(index=False)
                
                st.download_button(
                    label="📄 Download CSV Summary",
                    data=csv_data,
                    file_name=f"sdg_summary_{latest_analysis['timestamp'].replace(':', '-')}.csv",
                    mime="text/csv"
                )

def create_analysis_summary_cards(parsed_data):
    """Create summary cards for key metrics"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_sdgs = len(parsed_data['sdgs'])
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 1rem; border-radius: 10px; color: white; text-align: center;">
            <h3 style="margin: 0; color: white;">🎯 SDGs</h3>
            <h2 style="margin: 0.5rem 0; color: white;">{total_sdgs}</h2>
            <p style="margin: 0; color: white;">Identified</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        positive_impacts = sum(1 for sdg in parsed_data['sdgs'] if 'Positive' in sdg['impact'])
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #00C851 0%, #00ff88 100%); 
                    padding: 1rem; border-radius: 10px; color: white; text-align: center;">
            <h3 style="margin: 0; color: white;">✅ Positive</h3>
            <h2 style="margin: 0.5rem 0; color: white;">{positive_impacts}</h2>
            <p style="margin: 0; color: white;">Impacts</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        dimensions_count = len(parsed_data['awesome_dimensions'])
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #FF6B35 0%, #F7931E 100%); 
                    padding: 1rem; border-radius: 10px; color: white; text-align: center;">
            <h3 style="margin: 0; color: white;">🔍 Dimensions</h3>
            <h2 style="margin: 0.5rem 0; color: white;">{dimensions_count}</h2>
            <p style="margin: 0; color: white;">AWESOME</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        coverage = (len(parsed_data['sdgs']) / 17) * 100
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #A770EF 0%, #CF8BF3 100%); 
                    padding: 1rem; border-radius: 10px; color: white; text-align: center;">
            <h3 style="margin: 0; color: white;">📊 Coverage</h3>
            <h2 style="margin: 0.5rem 0; color: white;">{coverage:.1f}%</h2>
            <p style="margin: 0; color: white;">SDG Goals</p>
        </div>
        """, unsafe_allow_html=True)

# Add comparison functionality
def create_comparative_analysis():
    """Create comparative analysis between multiple analyses"""
    if len(st.session_state.visualization_data) < 2:
        st.info("Need at least 2 analyses to show comparative analysis.")
        return
    
    st.subheader("🔄 Comparative Analysis")
    
    # Select analyses to compare
    analysis_options = [f"Analysis {i+1} ({data['timestamp']})" 
                       for i, data in enumerate(st.session_state.visualization_data)]
    
    col1, col2 = st.columns(2)
    with col1:
        analysis1_idx = st.selectbox("Select first analysis:", range(len(analysis_options)), 
                                    format_func=lambda x: analysis_options[x])
    with col2:
        analysis2_idx = st.selectbox("Select second analysis:", range(len(analysis_options)), 
                                    format_func=lambda x: analysis_options[x])
    
    if analysis1_idx != analysis2_idx:
        data1 = st.session_state.visualization_data[analysis1_idx]['parsed_data']
        data2 = st.session_state.visualization_data[analysis2_idx]['parsed_data']
        
        # Comparison metrics
        comparison_data = {
            'Metric': ['Total SDGs', 'Positive Impacts', 'AWESOME Dimensions', 'Domains', 'Factor Types'],
            'Analysis 1': [
                len(data1['sdgs']),
                sum(1 for sdg in data1['sdgs'] if 'Positive' in sdg['impact']),
                len(data1['awesome_dimensions']),
                len(data1['awesome_domains']),
                len(data1['factor_types'])
            ],
            'Analysis 2': [
                len(data2['sdgs']),
                sum(1 for sdg in data2['sdgs'] if 'Positive' in sdg['impact']),
                len(data2['awesome_dimensions']),
                len(data2['awesome_domains']),
                len(data2['factor_types'])
            ]
        }
        
        comp_df = pd.DataFrame(comparison_data)
        comp_df['Difference'] = comp_df['Analysis 2'] - comp_df['Analysis 1']
        
        fig = px.bar(comp_df, x='Metric', y=['Analysis 1', 'Analysis 2'], 
                    title="Comparative Analysis", barmode='group')
        st.plotly_chart(fig, use_container_width=True)
        
        # Show detailed comparison table
        st.dataframe(comp_df, use_container_width=True)

if __name__ == "__main__":
    main()