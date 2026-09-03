import os
import streamlit as st
from rag_engine import RAGEngine
# Set Page Config
st.set_page_config(
    page_title="Aether PDF RAG Chatbot",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)
# Custom Premium CSS Injection
st.markdown("""
<style>
    /* Main Layout Customizations */
    .stApp {
        background: radial-gradient(circle at 50% 50%, #0d0f19 0%, #07080d 100%);
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    
    /* Sidebar glassmorphism styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(13, 16, 27, 0.85) !important;
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Gradient Headings */
    .gradient-text {
        background: linear-gradient(135deg, #a78bfa 0%, #6366f1 50%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 0.5rem;
        text-shadow: 0 0 30px rgba(99, 102, 241, 0.2);
    }
    
    .gradient-subheader {
        color: #94a3b8;
        font-weight: 400;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Document Cards */
    .doc-card {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.8rem;
        backdrop-filter: blur(5px);
        transition: all 0.3s ease;
    }
    .doc-card:hover {
        border-color: rgba(99, 102, 241, 0.4);
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(0, 0, 0, 0.2);
    }
    
    /* Custom buttons */
    .stButton>button {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 1.5rem !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.25) !important;
    }
    .stButton>button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 18px rgba(99, 102, 241, 0.4) !important;
    }
    
    /* Clean chat styling */
    .stChatMessage {
        background-color: rgba(30, 41, 59, 0.2) !important;
        border: 1px solid rgba(255, 255, 255, 0.03) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        margin-bottom: 1rem !important;
    }
    
    .stChatMessage[data-testid="stChatMessageUser"] {
        background-color: rgba(99, 102, 241, 0.1) !important;
        border: 1px solid rgba(99, 102, 241, 0.2) !important;
    }
    
    /* Source citations */
    .source-citation {
        font-size: 0.85rem;
        color: #a78bfa;
        background: rgba(167, 139, 250, 0.1);
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        margin-right: 0.5rem;
        display: inline-block;
        border: 1px solid rgba(167, 139, 250, 0.2);
    }
</style>
""", unsafe_allow_html=True)
# ----------------- SESSION STATE SETUP -----------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []
# Retrieve API Key from Environment or Session
env_api_key = os.environ.get("GEMINI_API_KEY", "")
# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.markdown("<div style='font-size: 2rem; font-weight: 800; color: #a78bfa; margin-bottom: 0.5rem;'>🌌 Aether AI</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size: 0.9rem; color: #94a3b8; margin-bottom: 2rem;'>Advanced Document Intelligence Engine</div>", unsafe_allow_html=True)
    
    st.markdown("---")
    st.subheader("🔑 Authentication")
    
    # API Key Handling
    api_key_input = st.text_input(
        "Google Gemini API Key",
        value=st.session_state.get("api_key", env_api_key),
        type="password",
        help="Get your API key from Google AI Studio. It is processed locally and not saved on any server."
    )
    
    # Initialize RAG Engine on Key Update
    if api_key_input:
        if st.session_state.get("api_key") != api_key_input or st.session_state.rag_engine is None:
            st.session_state.api_key = api_key_input
            st.session_state.rag_engine = RAGEngine(api_key_input)
            st.toast("RAG Engine Initialized!", icon="⚡")
    else:
        st.warning("Please enter your Gemini API Key to proceed.")
        st.markdown("[Get API Key here ↗](https://aistudio.google.com/)")
    st.markdown("---")
    st.subheader("📂 Document Ingestion")
    
    uploaded_files = st.file_uploader(
        "Upload PDF Files", 
        type=["pdf"], 
        accept_multiple_files=True,
        help="Upload one or multiple PDF documents for analysis."
    )
    
    # Check if we have new files to process
    if uploaded_files and st.session_state.rag_engine:
        new_files = [f for f in uploaded_files if f.name not in st.session_state.processed_files]
        if new_files:
            st.info(f"Detected {len(new_files)} new file(s). Click process below to ingest.")
            if st.button("🚀 Process Documents"):
                progress_bar = st.progress(0.0)
                status_text = st.empty()
                
                def update_progress(msg, val):
                    status_text.text(msg)
                    progress_bar.progress(val)
                
                try:
                    num_chunks = st.session_state.rag_engine.process_documents(new_files, on_progress=update_progress)
                    st.session_state.total_chunks += num_chunks
                    for f in new_files:
                        st.session_state.processed_files.add(f.name)
                    st.success(f"Successfully indexed {len(new_files)} files into {num_chunks} chunks!")
                    st.balloons()
                except Exception as e:
                    st.error(f"Ingestion failed: {str(e)}")
                
                # Clear progress widgets
                status_text.empty()
                progress_bar.empty()
    # Database controls
    if st.session_state.processed_files:
        st.markdown("---")
        st.subheader("📊 Document Statistics")
        st.write(f"📁 **Indexed Files:** {len(st.session_state.processed_files)}")
        st.write(f"🧩 **Total Text Chunks:** {st.session_state.total_chunks}")
        
        if st.button("🗑️ Clear Database Index", use_container_width=True):
            if st.session_state.rag_engine:
                st.session_state.rag_engine.clear_database()
            st.session_state.processed_files = set()
            st.session_state.total_chunks = 0
            st.session_state.chat_history = []
            st.session_state.last_sources = []
            st.toast("Database index cleared!", icon="🧹")
            st.rerun()
    st.markdown("---")
    st.subheader("⚙️ Settings")
    top_k = st.slider("Sources to Retrieve (Top K)", min_value=1, max_value=10, value=4)
    temperature = st.slider("LLM Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1, help="Lower values are more factual and precise.")
# ----------------- MAIN APP PANEL -----------------
st.markdown("<div class='gradient-text'>🌌 Aether PDF RAG Chatbot</div>", unsafe_allow_html=True)
st.markdown("<div class='gradient-subheader'>Upload academic papers, user manuals, or reports and chat with them in real-time. Grounded by semantic vector search.</div>", unsafe_allow_html=True)
# Main UI layout branching depending on if files are loaded
if not st.session_state.processed_files:
    # Beautiful onboarding/getting started screen
    st.markdown("""
    <div style='background: rgba(30, 41, 59, 0.3); border: 1px solid rgba(99, 102, 241, 0.2); border-radius: 16px; padding: 2.5rem; margin-top: 1.5rem; backdrop-filter: blur(8px);'>
        <h3 style='color: #a78bfa; margin-top: 0;'>Quick Start Guide 🚀</h3>
        <p style='color: #94a3b8; font-size: 1.05rem;'>Follow these steps to unlock semantic search and intelligent synthesis on your documents:</p>
        <ol style='color: #cbd5e1; line-height: 1.8; font-size: 1.05rem;'>
            <li>Provide your <strong>Gemini API Key</strong> in the sidebar. You can get one from <a href="https://aistudio.google.com/" target="_blank" style="color: #6366f1; text-decoration: none; font-weight: 600;">Google AI Studio</a>.</li>
            <li>Drag & drop one or multiple <strong>PDF files</strong> in the document upload area.</li>
            <li>Click the <strong>Process Documents</strong> button to automatically extract, chunk, and embed the text.</li>
            <li>Ask questions about your documents in the chat window below!</li>
        </ol>
        <div style='display: flex; gap: 10px; margin-top: 1.5rem;'>
            <span style='background: rgba(99, 102, 241, 0.2); border: 1px solid rgba(99, 102, 241, 0.4); padding: 5px 12px; border-radius: 20px; font-size: 0.85rem; color: #a78bfa;'>Fast Embeddings (text-embedding-004)</span>
            <span style='background: rgba(99, 102, 241, 0.2); border: 1px solid rgba(99, 102, 241, 0.4); padding: 5px 12px; border-radius: 20px; font-size: 0.85rem; color: #a78bfa;'>Grounded Answers (gemini-1.5-flash)</span>
            <span style='background: rgba(99, 102, 241, 0.2); border: 1px solid rgba(99, 102, 241, 0.4); padding: 5px 12px; border-radius: 20px; font-size: 0.85rem; color: #a78bfa;'>Zero-Setup In-Memory Vector Store</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    # Display indexed files summary in main layout
    st.markdown("### 📁 Currently Loaded Documents")
    cols = st.columns(min(len(st.session_state.processed_files), 4))
    for idx, fname in enumerate(st.session_state.processed_files):
        col_idx = idx % len(cols)
        with cols[col_idx]:
            st.markdown(f"""
            <div class="doc-card">
                <span style="font-size: 1.5rem; float: left; margin-right: 10px;">📄</span>
                <div style="font-weight: 600; text-overflow: ellipsis; overflow: hidden; white-space: nowrap;" title="{fname}">{fname}</div>
                <div style="font-size: 0.8rem; color: #94a3b8;">Source Ingested</div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown("---")
    # Render Past Chat Messages
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
            # Show sources for assistant messages if saved
            if msg["role"] == "assistant" and "sources" in msg and msg["sources"]:
                with st.expander("🔍 Citations & Retrieved Context Blocks"):
                    for src in msg["sources"]:
                        st.markdown(f"""
                        <div style='background: rgba(15, 23, 42, 0.4); border-left: 3px solid #6366f1; padding: 0.8rem; margin-bottom: 0.6rem; border-radius: 0 8px 8px 0;'>
                            <div style='font-size: 0.85rem; margin-bottom: 0.3rem;'>
                                <span class="source-citation">📄 {src['source']}</span>
                                <span class="source-citation">📖 Page {src['page']}</span>
                                <span class="source-citation">🎯 Relevance Score: {src['score']:.4f}</span>
                            </div>
                            <div style='font-size: 0.9rem; color: #cbd5e1; font-style: italic;'>"{src['text']}"</div>
                        </div>
                        """, unsafe_allow_html=True)
    # Chat Input Field
    user_query = st.chat_input("Ask a question about your documents...")
    if user_query:
        if not st.session_state.rag_engine:
            st.error("RAG Engine is not initialized. Please configure your API key first.")
        else:
            # 1. Display User Message
            with st.chat_message("user"):
                st.markdown(user_query)
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            # 2. Retrieve Relevant Chunks
            with st.spinner("Searching document index..."):
                retrieved_chunks = st.session_state.rag_engine.search_similar_chunks(user_query, top_k=top_k)
                st.session_state.last_sources = retrieved_chunks
            # 3. Generate Answer & Stream
            with st.chat_message("assistant"):
                response_placeholder = st.empty()
                full_response = ""
                
                try:
                    response_stream = st.session_state.rag_engine.generate_answer(
                        query=user_query,
                        context_chunks=retrieved_chunks,
                        chat_history=st.session_state.chat_history[:-1] # Exclude the current query
                    )
                    
                    for chunk in response_stream:
                        if chunk.text:
                            full_response += chunk.text
                            response_placeholder.markdown(full_response + "▌")
                    response_placeholder.markdown(full_response)
                    
                    # Save assistant message to state
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": full_response,
                        "sources": retrieved_chunks
                    })
                    
                    # Re-run page to clean up the cursor cursor layout and render citations perfectly
                    st.rerun()
                    
                except Exception as e:
                    response_placeholder.markdown(f"❌ **Error generating response:** {str(e)}")
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": f"Failed to generate response: {str(e)}"
                    })