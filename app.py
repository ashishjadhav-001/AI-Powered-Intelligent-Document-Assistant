import streamlit as st
import os
from dotenv import load_dotenv

from vector_store import create_vectorstore
from rag_pipeline import ask_question

st.set_page_config(
    page_title="Lexis · RAG Book Assistant",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()

# ─────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,300&display=swap');

/* ── Root Variables ── */
:root {
    --bg:           #0f0f13;
    --surface:      #17171e;
    --surface-2:    #1e1e28;
    --border:       rgba(255,255,255,0.07);
    --accent:       #c9a96e;
    --accent-dim:   rgba(201,169,110,0.15);
    --accent-glow:  rgba(201,169,110,0.35);
    --text:         #e8e4dc;
    --text-muted:   #7d7a73;
    --danger:       #e05c5c;
    --success:      #6ab187;
    --radius:       14px;
    --radius-sm:    8px;
    --font-serif:   'DM Serif Display', Georgia, serif;
    --font-sans:    'DM Sans', system-ui, sans-serif;
    --shadow:       0 8px 32px rgba(0,0,0,0.45);
}

/* ── Global Reset ── */
html, body, [class*="css"] {
    font-family: var(--font-sans) !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* Streamlit chrome cleanup */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ── App background ── */
.stApp {
    background:
        radial-gradient(ellipse 80% 60% at 70% -10%, rgba(201,169,110,0.08) 0%, transparent 60%),
        radial-gradient(ellipse 50% 40% at 10% 90%, rgba(106,177,135,0.04) 0%, transparent 55%),
        var(--bg) !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

/* ── Sidebar header strip ── */
.sidebar-header {
    padding: 0 1.25rem 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.25rem;
}
.sidebar-logo {
    font-family: var(--font-serif);
    font-size: 1.55rem;
    color: var(--accent);
    letter-spacing: 0.02em;
    line-height: 1;
}
.sidebar-tagline {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 4px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* ── Section labels ── */
.section-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 1.25rem 1.25rem 0.5rem;
}

/* ── File pill ── */
.file-pill {
    display: flex;
    align-items: center;
    gap: 8px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 6px 10px;
    margin: 4px 1.25rem;
    font-size: 0.78rem;
    color: var(--text);
    overflow: hidden;
}
.file-pill-icon { color: var(--accent); font-size: 0.9rem; flex-shrink: 0; }
.file-pill-name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* ── Streamlit file uploader ── */
[data-testid="stFileUploader"] {
    margin: 0 0.75rem;
}
[data-testid="stFileUploader"] > div {
    background: var(--surface-2) !important;
    border: 1.5px dashed rgba(201,169,110,0.30) !important;
    border-radius: var(--radius) !important;
    transition: border-color 0.2s, background 0.2s;
}
[data-testid="stFileUploader"] > div:hover {
    border-color: var(--accent) !important;
    background: var(--accent-dim) !important;
}
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] p {
    color: var(--text-muted) !important;
    font-size: 0.82rem !important;
}

/* ── Buttons ── */
.stButton > button {
    font-family: var(--font-sans) !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.55rem 1.1rem !important;
    transition: all 0.2s !important;
    border: none !important;
    cursor: pointer !important;
}

/* Primary (default full-width) */
.stButton > button[kind="primary"],
.stButton > button {
    background: linear-gradient(135deg, #c9a96e 0%, #a8864d 100%) !important;
    color: #0f0f13 !important;
    box-shadow: 0 2px 12px var(--accent-glow) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px var(--accent-glow) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* Secondary clear-chat button override */
.clear-btn .stButton > button {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    color: var(--text-muted) !important;
    box-shadow: none !important;
}
.clear-btn .stButton > button:hover {
    border-color: var(--danger) !important;
    color: var(--danger) !important;
    background: rgba(224,92,92,0.08) !important;
    transform: none !important;
}

/* ── Divider ── */
hr, .stDivider { border-color: var(--border) !important; }

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: transparent !important;
    padding: 0.25rem 0 !important;
}
[data-testid="stChatMessageContent"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 1rem 1.2rem !important;
    font-size: 0.9rem !important;
    line-height: 1.65 !important;
    box-shadow: var(--shadow) !important;
}
/* User bubble accent */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"]) [data-testid="StyledLinkIconContainer"] {
    display: none;
}

/* ── Chat input ── */
[data-testid="stChatInput"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    box-shadow: 0 -4px 24px rgba(0,0,0,0.3) !important;
}
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--text) !important;
    font-family: var(--font-sans) !important;
    font-size: 0.9rem !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: var(--text-muted) !important; }
[data-testid="stChatInput"] button {
    background: var(--accent) !important;
    border-radius: 8px !important;
    color: #0f0f13 !important;
}

/* ── Status / alerts ── */
.stSuccess > div {
    background: rgba(106,177,135,0.12) !important;
    border: 1px solid rgba(106,177,135,0.3) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--success) !important;
    font-size: 0.83rem !important;
}
.stError > div {
    background: rgba(224,92,92,0.10) !important;
    border: 1px solid rgba(224,92,92,0.25) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--danger) !important;
    font-size: 0.83rem !important;
}
.stWarning > div {
    background: rgba(201,169,110,0.10) !important;
    border: 1px solid rgba(201,169,110,0.25) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--accent) !important;
    font-size: 0.83rem !important;
}
.stInfo > div {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-muted) !important;
    font-size: 0.83rem !important;
}

/* ── Spinner ── */
.stSpinner > div { border-top-color: var(--accent) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(201,169,110,0.25); border-radius: 10px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* ── Main page hero ── */
.hero {
    padding: 2.5rem 0 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
}
.hero-title {
    font-family: var(--font-serif);
    font-size: 2.8rem;
    color: var(--text);
    line-height: 1.1;
    margin-bottom: 0.4rem;
}
.hero-title span { color: var(--accent); font-style: italic; }
.hero-subtitle {
    font-size: 0.88rem;
    color: var(--text-muted);
    max-width: 480px;
    line-height: 1.6;
}

/* ── Status badge ── */
.status-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 40px;
    padding: 6px 14px;
    width: fit-content;
    margin-bottom: 1rem;
    font-size: 0.78rem;
    color: var(--text-muted);
}
.status-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
}
.status-dot.ready   { background: var(--success); box-shadow: 0 0 6px var(--success); }
.status-dot.pending { background: var(--accent);  box-shadow: 0 0 6px var(--accent); }
.status-dot.idle    { background: var(--text-muted); }

/* ── Source chips ── */
.source-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: var(--accent-dim);
    border: 1px solid rgba(201,169,110,0.2);
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 0.72rem;
    color: var(--accent);
    margin: 3px 2px;
}

/* ── Caption / debug ── */
.stCaption { color: var(--text-muted) !important; font-size: 0.72rem !important; }

/* ── DB update button column ── */
.update-btn-wrapper { margin-top: 0.5rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
for key, default in {
    "chat_history": [],
    "current_files": [],
    "persist_directory": "/tmp/chroma_db",
    "file_paths": [],
    "db_ready": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

os.makedirs(st.session_state.persist_directory, exist_ok=True)


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:

    # Logo
    st.markdown("""
    <div class="sidebar-header">
        <div class="sidebar-logo">Lexis</div>
        <div class="sidebar-tagline">Document Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Upload PDFs ──
    st.markdown('<div class="section-label">Upload Documents</div>', unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        label="",
        type="pdf",
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Upload one or more PDF files to query"
    )

    # Process uploads
    if uploaded_files:
        os.makedirs("/tmp/temp_files", exist_ok=True)
        new_files_added = False

        for file in uploaded_files:
            path = f"/tmp/temp_files/{file.name}"
            if file.name not in st.session_state.current_files:
                with open(path, "wb") as f:
                    f.write(file.read())
                st.session_state.file_paths.append(path)
                st.session_state.current_files.append(file.name)
                new_files_added = True

        if new_files_added:
            st.session_state.db_ready = False

    # ── Files in DB ──
    if st.session_state.current_files:
        st.markdown('<div class="section-label">Loaded Files</div>', unsafe_allow_html=True)
        for f in st.session_state.current_files:
            st.markdown(f"""
            <div class="file-pill">
                <span class="file-pill-icon">📄</span>
                <span class="file-pill-name">{f}</span>
            </div>
            """, unsafe_allow_html=True)

    # ── Update DB button ──
    st.markdown('<div class="section-label">Vector Database</div>', unsafe_allow_html=True)

    if st.session_state.file_paths:
        with st.container():
            if st.button("⚡ Update Vector Database", use_container_width=True):
                try:
                    with st.spinner("Building knowledge base…"):
                        create_vectorstore(
                            pdf_paths=st.session_state.file_paths,
                            persist_directory=st.session_state.persist_directory
                        ) 
                    st.session_state.db_ready = True
                    st.rerun()
                except Exception as e:
                    st.session_state.db_ready = False
                    st.error(f"Error: {str(e)}")
    else:
        st.info("Upload PDFs to enable indexing.")

    # ── Spacer + Clear Chat ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Session</div>', unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="clear-btn">', unsafe_allow_html=True)
        if st.button("🗑 Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────

# Hero
st.markdown("""
<div class="hero">
    <div class="hero-title">Ask your <span>Documents</span></div>
    <div class="hero-subtitle">
        Upload PDFs, build a knowledge base, and have intelligent conversations
        grounded entirely in your source material.
    </div>
</div>
""", unsafe_allow_html=True)

# Status badge
if st.session_state.db_ready:
    n = len(st.session_state.current_files)
    st.markdown(f"""
    <div class="status-bar">
        <div class="status-dot ready"></div>
        Knowledge base ready · {n} document{'s' if n != 1 else ''} indexed
    </div>
    """, unsafe_allow_html=True)
elif st.session_state.file_paths:
    st.markdown("""
    <div class="status-bar">
        <div class="status-dot pending"></div>
        Files uploaded · click <b style="color:#c9a96e;margin:0 3px">Update Vector Database</b> in sidebar to index
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="status-bar">
        <div class="status-dot idle"></div>
        No documents loaded · upload PDFs in the sidebar to begin
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CHAT
# ─────────────────────────────────────────────
if st.session_state.db_ready:

    # Display history
    for item in st.session_state.chat_history:
        role = item[0]
        if role == "user":
            with st.chat_message("user"):
                st.write(item[1])
        else:
            response, sources = item[1], item[2]
            with st.chat_message("assistant"):
                st.write(response)
                if sources:
                    chips = "".join(
                        f'<span class="source-chip">📄 {s}</span>' for s in sources
                    )
                    st.markdown(
                        f'<div style="margin-top:0.75rem">'
                        f'<span style="font-size:0.72rem;color:var(--text-muted);'
                        f'text-transform:uppercase;letter-spacing:.08em;'
                        f'font-weight:600">Sources</span><br>{chips}</div>',
                        unsafe_allow_html=True
                    )

    # Input
    query = st.chat_input("Ask a question about your documents…")
    if query:
        try:
            with st.spinner("Thinking…"):
                response, sources = ask_question(
                    query=query,
                    persist_directory=st.session_state.persist_directory
                )

            st.session_state.chat_history.append(("user", query))
            st.session_state.chat_history.append(("ai", response, sources))
            st.rerun()

        except Exception as e:
            st.error(f"Error: {str(e)}")

else:
    # Empty state illustration
    st.markdown("""
    <div style="
        display:flex; flex-direction:column; align-items:center;
        justify-content:center; padding:4rem 1rem; gap:1rem;
        color: var(--text-muted); text-align:center;
    ">
        <div style="font-size:3.5rem; opacity:0.25;">📚</div>
        <div style="font-size:0.88rem; max-width:320px; line-height:1.7; opacity:0.6;">
            Upload your PDFs using the sidebar, index them into the vector
            database, and start asking questions.
        </div>
    </div>
    """, unsafe_allow_html=True)