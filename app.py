"""
RAG Chatbot – Jobs Domain / Skills Sub-domain
Powered by OpenAI text-embedding-3-small + DeepSeek-Chat + FAISS
"""

import os
import streamlit as st
from openai import OpenAI as OpenAIClient
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# ── knowledge base (hardcoded 3-page document) ──────────────────────────────
from knowledge_base import DOCUMENT_PAGES, FULL_DOCUMENT_TEXT, PAGE_METADATA

# ════════════════════════════════════════════════════════════════════════════
# CONFIG  –  read keys from Streamlit secrets (cloud) or env / .env (local)
# ════════════════════════════════════════════════════════════════════════════
def _get_secret(key: str) -> str:
    """Prefer st.secrets (Streamlit Cloud), fall back to env vars."""
    try:
        return st.secrets[key]
    except (FileNotFoundError, KeyError):
        val = os.environ.get(key, "")
        return val


# ════════════════════════════════════════════════════════════════════════════
# FAISS INDEX  –  built once per session and cached in st.session_state
# ════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="⚙️  Building FAISS index …")
def build_faiss_index(openai_api_key: str) -> FAISS:
    """
    Chunk the hardcoded document, embed with text-embedding-3-small,
    and store in a FAISS vector store.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "],
    )

    docs = []
    for i, (page_title, page_text) in enumerate(DOCUMENT_PAGES.items()):
        chunks = splitter.split_text(page_text)
        meta = PAGE_METADATA[i]
        for j, chunk in enumerate(chunks):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={**meta, "chunk_index": j, "page_title": page_title},
                )
            )

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=openai_api_key,
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore


# ════════════════════════════════════════════════════════════════════════════
# RETRIEVAL + GENERATION
# ════════════════════════════════════════════════════════════════════════════
def retrieve_context(vectorstore: FAISS, query: str, k: int = 5) -> list[Document]:
    return vectorstore.similarity_search(query, k=k)


def build_prompt(context_docs: list[Document], question: str) -> list[dict]:
    context_text = "\n\n---\n\n".join(
        f"[{d.metadata.get('source', 'Unknown')}, chunk {d.metadata.get('chunk_index', '?')}]\n{d.page_content}"
        for d in context_docs
    )
    system_msg = (
        "You are a knowledgeable career and skills advisor. "
        "Answer the user's question ONLY using the provided context. "
        "If the answer cannot be found in the context, say so clearly. "
        "Be specific, structured, and reference which page(s) support your answer."
    )
    user_msg = (
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer (cite the source pages where relevant):"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def call_deepseek(messages: list[dict], deepseek_api_key: str) -> str:
    client = OpenAIClient(
        api_key=deepseek_api_key,
        base_url="https://api.deepseek.com/v1",
    )
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        temperature=0.2,
        max_tokens=1024,
    )
    return response.choices[0].message.content


# ════════════════════════════════════════════════════════════════════════════
# STREAMLIT UI
# ════════════════════════════════════════════════════════════════════════════
def main():
    st.set_page_config(
        page_title="Skills RAG Chatbot",
        page_icon="🧠",
        layout="wide",
    )

    # ── sidebar ─────────────────────────────────────────────────────────────
    with st.sidebar:
        st.title("🧠 Skills RAG Chatbot")
        st.caption("Domain: **Jobs** › Sub-domain: **Skills**")
        st.divider()

        # API Keys (pre-filled from secrets/env, editable locally)
        with st.expander("🔑 API Keys", expanded=False):
            openai_key = st.text_input(
                "OpenAI API Key",
                value=_get_secret("OPENAI_API_KEY"),
                type="password",
                help="Used for text-embedding-3-small",
            )
            deepseek_key = st.text_input(
                "DeepSeek API Key",
                value=_get_secret("DEEPSEEK_API_KEY"),
                type="password",
                help="Used for deepseek-chat LLM",
            )

        st.divider()

        # Retrieval settings
        top_k = st.slider("Top-K chunks retrieved", min_value=2, max_value=8, value=4)

        st.divider()
        st.info(
            "**How it works**\n\n"
            "1. Your query is embedded with **text-embedding-3-small**\n"
            "2. The top-K most relevant chunks are fetched from **FAISS**\n"
            "3. DeepSeek-chat generates an answer **grounded in the retrieved context**"
        )

    # ── validate keys ────────────────────────────────────────────────────────
    openai_key_final = openai_key if openai_key else _get_secret("OPENAI_API_KEY")
    deepseek_key_final = deepseek_key if deepseek_key else _get_secret("DEEPSEEK_API_KEY")

    if not openai_key_final or not deepseek_key_final:
        st.warning(
            "⚠️  Please enter both API keys in the sidebar to get started.",
            icon="🔑",
        )
        st.stop()

    # ── build / load FAISS index ─────────────────────────────────────────────
    try:
        vectorstore = build_faiss_index(openai_key_final)
    except Exception as e:
        st.error(f"Failed to build FAISS index: {e}")
        st.stop()

    # ── main tabs ────────────────────────────────────────────────────────────
    tab_chat, tab_docs, tab_about = st.tabs(["💬 Chat", "📄 View Document", "ℹ️ About"])

    # ════════ TAB 1: CHAT ═══════════════════════════════════════════════════
    with tab_chat:
        st.header("💬 Ask about Jobs & Skills")

        # Suggested questions
        st.caption("**Try these questions:**")
        suggested = [
            "What is the Skills Economy and why does it matter?",
            "What are the top AI/ML skills in demand in 2025?",
            "How does a T-shaped professional differ from a Pi-shaped professional?",
            "What is the LEARN-BUILD-SHOW framework?",
            "Which skill has the highest salary and demand growth?",
            "How often should I do a personal skills audit?",
            "What certifications are most recognised by employers in 2025?",
            "What are frontier skills and can you give examples?",
        ]
        cols = st.columns(2)
        for idx, q in enumerate(suggested):
            if cols[idx % 2].button(q, key=f"sq_{idx}", use_container_width=True):
                st.session_state.pending_query = q

        st.divider()

        # Chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and "sources" in msg:
                    with st.expander("🔍 Retrieved chunks (grounding evidence)", expanded=False):
                        for chunk in msg["sources"]:
                            st.markdown(
                                f"**{chunk['source']} | Chunk {chunk['chunk_index']}**\n\n"
                                f"{chunk['text']}"
                            )
                            st.divider()

        # Input
        user_input = st.chat_input("Ask a question about skills and careers …")

        # Handle suggested question click
        if "pending_query" in st.session_state and st.session_state.pending_query:
            user_input = st.session_state.pending_query
            st.session_state.pending_query = None

        if user_input:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            # Retrieve + Generate
            with st.chat_message("assistant"):
                with st.spinner("Thinking …"):
                    try:
                        context_docs = retrieve_context(vectorstore, user_input, k=top_k)
                        messages_for_llm = build_prompt(context_docs, user_input)
                        answer = call_deepseek(messages_for_llm, deepseek_key_final)

                        st.markdown(answer)

                        sources = [
                            {
                                "source": d.metadata.get("source", "?"),
                                "chunk_index": d.metadata.get("chunk_index", "?"),
                                "text": d.page_content,
                            }
                            for d in context_docs
                        ]
                        with st.expander("🔍 Retrieved chunks (grounding evidence)", expanded=False):
                            for chunk in sources:
                                st.markdown(
                                    f"**{chunk['source']} | Chunk {chunk['chunk_index']}**\n\n"
                                    f"{chunk['text']}"
                                )
                                st.divider()

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": sources,
                            }
                        )
                    except Exception as e:
                        err_msg = f"❌ Error: {e}"
                        st.error(err_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": err_msg}
                        )

        # Clear chat
        if st.session_state.messages:
            if st.button("🗑️ Clear chat", key="clear_chat"):
                st.session_state.messages = []
                st.rerun()

    # ════════ TAB 2: VIEW DOCUMENT ══════════════════════════════════════════
    with tab_docs:
        st.header("📄 Document: Jobs & Skills Knowledge Base")
        st.caption(
            "This is the **hardcoded 3-page document** that the RAG system indexes and searches. "
            "Use it to verify whether the chatbot's answers are grounded in the source material."
        )
        st.divider()

        for page_title, page_text in DOCUMENT_PAGES.items():
            with st.expander(f"📑 {page_title}", expanded=False):
                st.text(page_text)

        st.divider()
        st.subheader("🗂️ FAISS Index Summary")
        total_chunks = sum(
            len(
                RecursiveCharacterTextSplitter(
                    chunk_size=600, chunk_overlap=100
                ).split_text(pt)
            )
            for pt in DOCUMENT_PAGES.values()
        )
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Pages", len(DOCUMENT_PAGES))
        col2.metric("Approx. Total Chunks", total_chunks)
        col3.metric("Embedding Model", "text-embedding-3-small")

    # ════════ TAB 3: ABOUT ══════════════════════════════════════════════════
    with tab_about:
        st.header("ℹ️ About This App")
        st.markdown(
            """
## Skills RAG Chatbot

This application demonstrates a **Retrieval-Augmented Generation (RAG)** pipeline
applied to the domain of **Jobs › Skills**.

### Architecture
```
User Query
    │
    ▼
OpenAI text-embedding-3-small  ──►  Query vector
                                        │
                                        ▼
                              FAISS Vector Store  ──►  Top-K chunks
                                                            │
                                                            ▼
                                              DeepSeek-chat (deepseek-chat)
                                                            │
                                                            ▼
                                                     Grounded Answer
```

### Tech Stack
| Component | Technology |
|---|---|
| Embedding Model | OpenAI `text-embedding-3-small` |
| LLM | DeepSeek `deepseek-chat` |
| Vector Store | Facebook AI Similarity Search (FAISS) |
| Framework | LangChain + Streamlit |
| Deployment | Streamlit Community Cloud |

### Knowledge Base
A **hardcoded 3-page document** covering:
- **Page 1** – The Skills Economy
- **Page 2** – High-Demand Skills (Technical, Soft, Emerging)
- **Page 3** – Building and Showcasing Your Skills Portfolio

### Source Code
Built for the AI Agentathon – Mission 5 RAG and Knowledge Agents.
            """
        )


if __name__ == "__main__":
    main()
