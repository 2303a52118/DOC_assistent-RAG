import os
import streamlit as st
from rag_pipeline import build_vectorstore, build_qa_chain, answer_query

st.set_page_config(
    page_title="DocMind",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, .stApp {
    font-family: 'Inter', sans-serif !important;
    background: #f8f7ff !important;
    color: #1a1523 !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #ede9fe !important;
    padding-top: 0 !important;
}
[data-testid="stSidebar"] > div { padding: 0 !important; }

.sidebar-inner { padding: 24px 20px; }

.sidebar-logo {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 28px;
    padding-bottom: 20px;
    border-bottom: 1px solid #ede9fe;
}
.sidebar-logo-icon {
    width: 36px; height: 36px;
    background: linear-gradient(135deg, #7c3aed, #a855f7);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 18px;
}
.sidebar-logo-text { font-size: 18px; font-weight: 700; color: #1a1523; }
.sidebar-logo-sub { font-size: 11px; color: #9ca3af; margin-top: 1px; }

.sidebar-section-label {
    font-size: 11px;
    font-weight: 600;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 10px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #faf5ff !important;
    border: 2px dashed #c4b5fd !important;
    border-radius: 12px !important;
    padding: 8px !important;
}
[data-testid="stFileUploader"] label { color: #7c3aed !important; font-size: 13px !important; }

/* Doc card */
.doc-card {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #faf5ff;
    border: 1px solid #ede9fe;
    border-radius: 10px;
    padding: 10px 12px;
    margin: 6px 0;
}
.doc-card-icon {
    width: 32px; height: 32px;
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px;
    flex-shrink: 0;
}
.doc-card-icon.pdf { background: #fee2e2; }
.doc-card-icon.txt { background: #e0f2fe; }
.doc-card-icon.docx { background: #dbeafe; }
.doc-card-name { font-size: 13px; font-weight: 500; color: #374151; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.doc-card-meta { font-size: 11px; color: #9ca3af; }

/* Build button */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed 0%, #a855f7 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    width: 100% !important;
    padding: 12px !important;
    margin-top: 12px !important;
    cursor: pointer !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.9 !important; }
.stButton > button:disabled { background: #e5e7eb !important; color: #9ca3af !important; }

/* Ready badge */
.ready-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    color: #16a34a;
    border-radius: 20px;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 500;
    margin-top: 10px;
}

/* ── Main area ── */
.main-header {
    text-align: center;
    padding: 40px 20px 24px;
}
.main-header h1 {
    font-size: 32px;
    font-weight: 700;
    background: linear-gradient(135deg, #7c3aed, #a855f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 8px;
}
.main-header p {
    font-size: 15px;
    color: #6b7280;
    margin: 0;
}

/* Empty state */
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 80px 20px;
    text-align: center;
}
.empty-state-icon {
    width: 72px; height: 72px;
    background: linear-gradient(135deg, #ede9fe, #fae8ff);
    border-radius: 20px;
    display: flex; align-items: center; justify-content: center;
    font-size: 32px;
    margin-bottom: 20px;
}
.empty-state h3 { font-size: 18px; font-weight: 600; color: #374151; margin: 0 0 8px; }
.empty-state p { font-size: 14px; color: #9ca3af; margin: 0; }

/* Chat messages */
.chat-wrap { padding: 0 4px; }

.msg-row-user {
    display: flex;
    justify-content: flex-end;
    margin: 12px 0;
}
.msg-row-assistant {
    display: flex;
    justify-content: flex-start;
    align-items: flex-start;
    gap: 10px;
    margin: 12px 0;
}

.avatar {
    width: 32px; height: 32px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 15px;
    flex-shrink: 0;
}
.avatar-ai { background: linear-gradient(135deg, #7c3aed, #a855f7); }
.avatar-user { background: #f3f4f6; }

.bubble-user {
    background: linear-gradient(135deg, #7c3aed, #a855f7);
    color: #ffffff;
    border-radius: 18px 18px 4px 18px;
    padding: 12px 16px;
    max-width: 72%;
    font-size: 14px;
    line-height: 1.6;
    box-shadow: 0 2px 8px rgba(124,58,237,0.25);
}

.bubble-assistant {
    background: #ffffff;
    color: #1a1523;
    border-radius: 18px 18px 18px 4px;
    padding: 14px 16px;
    max-width: 76%;
    font-size: 14px;
    line-height: 1.7;
    border: 1px solid #ede9fe;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}

.sources-tag {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: #faf5ff;
    border: 1px solid #ddd6fe;
    color: #7c3aed;
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 500;
    margin-top: 8px;
}

/* Chat input */
[data-testid="stChatInput"] {
    background: #ffffff !important;
    border: 1.5px solid #ddd6fe !important;
    border-radius: 14px !important;
    box-shadow: 0 2px 8px rgba(124,58,237,0.08) !important;
}
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: #1a1523 !important;
    font-size: 14px !important;
}

/* Hide default streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = []

# ── Sidebar ──
with st.sidebar:
    st.markdown("""
    <div class="sidebar-inner">
        <div class="sidebar-logo">
            <div class="sidebar-logo-icon">🧠</div>
            <div>
                <div class="sidebar-logo-text">DocMind</div>
                <div class="sidebar-logo-sub">RAG Document Assistant</div>
            </div>
        </div>
        <div class="sidebar-section-label">Upload Documents</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload files",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        icons = {".pdf": ("📄", "pdf"), ".txt": ("📝", "txt"), ".docx": ("📋", "docx")}
        cards_html = ""
        for f in uploaded_files:
            ext = os.path.splitext(f.name)[-1].lower()
            icon, cls = icons.get(ext, ("📄", "pdf"))
            size_kb = round(f.size / 1024, 1)
            short_name = f.name if len(f.name) <= 22 else f.name[:19] + "..."
            cards_html += f"""
            <div class="doc-card">
                <div class="doc-card-icon {cls}">{icon}</div>
                <div style="min-width:0">
                    <div class="doc-card-name">{short_name}</div>
                    <div class="doc-card-meta">{size_kb} KB</div>
                </div>
            </div>"""
        st.markdown(cards_html, unsafe_allow_html=True)

    build_btn = st.button("⚡ Build Knowledge Base", disabled=not uploaded_files)

    if st.session_state.indexed_docs:
        st.markdown(f'<div class="ready-badge">✓ {len(st.session_state.indexed_docs)} document(s) indexed</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:32px; padding-top:20px; border-top:1px solid #ede9fe;">
        <div class="sidebar-section-label">How it works</div>
        <div style="font-size:13px; color:#6b7280; line-height:2;">
            📤 Upload your files<br>
            ⚡ Build Knowledge Base<br>
            💬 Ask any question<br>
            🎯 Get grounded answers
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Build ──
if build_btn and uploaded_files:
    os.makedirs("uploaded_docs", exist_ok=True)
    saved_paths = []
    for f in uploaded_files:
        path = os.path.join("uploaded_docs", f.name)
        with open(path, "wb") as out:
            out.write(f.read())
        saved_paths.append(path)

    with st.spinner("Building knowledge base..."):
        try:
            vectorstore = build_vectorstore(saved_paths)
            st.session_state.qa_chain = build_qa_chain(vectorstore)
            st.session_state.chat_history = []
            st.session_state.indexed_docs = [f.name for f in uploaded_files]
            st.rerun()
        except Exception as e:
            st.error(f"Error: {e}")

# ── Main ──
st.markdown("""
<div class="main-header">
    <h1>Ask your documents anything</h1>
    <p>Powered by HuggingFace · ChromaDB · LangChain</p>
</div>
""", unsafe_allow_html=True)

if st.session_state.qa_chain:
    st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f"""
            <div class="msg-row-user">
                <div class="bubble-user">{msg["content"]}</div>
            </div>""", unsafe_allow_html=True)
        else:
            sources_html = ""
            if msg.get("sources"):
                for s in msg["sources"]:
                    sources_html += f'<span class="sources-tag">📎 {s}</span> '
            st.markdown(f"""
            <div class="msg-row-assistant">
                <div class="avatar avatar-ai">🧠</div>
                <div>
                    <div class="bubble-assistant">{msg["content"]}</div>
                    {sources_html}
                </div>
            </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    query = st.chat_input("Ask a question about your documents...")
    if query:
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.spinner("Thinking..."):
            try:
                result = answer_query(st.session_state.qa_chain, query)
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"]
                })
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")
else:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-state-icon">📂</div>
        <h3>No documents loaded</h3>
        <p>Upload PDF, TXT, or DOCX files in the sidebar<br>and click Build Knowledge Base to get started.</p>
    </div>
    """, unsafe_allow_html=True)