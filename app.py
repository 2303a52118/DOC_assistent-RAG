import os
import uuid
import streamlit as st
from rag_pipeline import build_vectorstore, build_qa_chain, answer_query

st.set_page_config(page_title="DocMind", page_icon="🧠", layout="wide")

UPLOAD_DIR = "uploaded_docs"
MAX_FILE_SIZE_MB = 20

os.makedirs(UPLOAD_DIR, exist_ok=True)

# ---------------- SESSION STATE ----------------

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = []

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🧠 DocMind")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.subheader("Files")

        for f in uploaded_files:
            size_kb = round(f.size / 1024, 1)
            st.write(f"📄 {f.name} ({size_kb} KB)")

    build_clicked = st.button(
        "⚡ Build Knowledge Base",
        disabled=not uploaded_files,
        use_container_width=True
    )

    if st.session_state.indexed_docs:
        st.success(f"{len(st.session_state.indexed_docs)} documents indexed")

    st.divider()

    if st.button("🗑 Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# ---------------- BUILD VECTOR STORE ----------------

if build_clicked and uploaded_files:

    saved_paths = []

    for f in uploaded_files:

        if f.size > MAX_FILE_SIZE_MB * 1024 * 1024:
            st.error(f"{f.name} exceeds {MAX_FILE_SIZE_MB}MB limit")
            continue

        file_id = uuid.uuid4().hex
        path = os.path.join(UPLOAD_DIR, f"{file_id}_{f.name}")

        with open(path, "wb") as out:
            out.write(f.getbuffer())

        saved_paths.append(path)

    with st.spinner("Building knowledge base..."):

        try:

            vectorstore = build_vectorstore(saved_paths)

            st.session_state.qa_chain = build_qa_chain(vectorstore)

            st.session_state.indexed_docs = [f.name for f in uploaded_files]

            st.session_state.chat_history = []

            st.success("Knowledge Base Ready")

        except Exception as e:
            st.error(f"Error: {e}")

# ---------------- MAIN CHAT AREA ----------------

st.title("Ask your documents anything")

if st.session_state.qa_chain:

    for msg in st.session_state.chat_history:

        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])

        else:
            with st.chat_message("assistant"):
                st.markdown(msg["content"])

                if msg.get("sources"):
                    st.caption("Sources: " + ", ".join(msg["sources"]))

    query = st.chat_input("Ask something about your documents...")

    if query:

        st.session_state.chat_history.append({
            "role": "user",
            "content": query
        })

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                result = answer_query(
                    st.session_state.qa_chain,
                    query
                )

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                if sources:
                    st.caption("Sources: " + ", ".join(sources))

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })

else:
    st.info("Upload documents and click **Build Knowledge Base** to begin.")
