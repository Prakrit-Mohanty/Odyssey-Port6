import base64
from pathlib import Path

import requests
import streamlit as st

from src.auth import verify_token
from src.config import API_BASE_URL, RAW_PDF_DIR, SUGGESTED_PROMPTS
from src.ingest import list_ingested_documents
from src.ingest_client import ingest_document

st.set_page_config(page_title="SmartDoc", page_icon="📄")
st.title("SmartDoc")
st.caption("Hierarchical RAG document Q&A — ask questions grounded in your ingested PDFs.")

PERSONAS = {
    "Priya (Employee)": "priya",
    "Raj (Manager)": "raj",
    "HR Admin": "hr_admin",
}


def _do_login(user_id: str, password: str) -> bool:
    response = requests.post(
        f"{API_BASE_URL}/auth/login", json={"user_id": user_id, "password": password}
    )
    if response.status_code == 401:
        st.error("Incorrect password.")
        return False
    response.raise_for_status()
    token = response.json()["access_token"]
    st.session_state.token = token
    st.session_state.claims = verify_token(token)
    st.session_state.messages = []
    return True


def _do_logout() -> None:
    for key in ("token", "claims", "messages"):
        st.session_state.pop(key, None)


with st.sidebar:
    st.header("Login")
    if "token" not in st.session_state:
        selected_label = st.selectbox("Persona", list(PERSONAS.keys()))
        password = st.text_input("Password", type="password")
        if st.button("Log in"):
            try:
                if _do_login(PERSONAS[selected_label], password):
                    st.rerun()
            except requests.RequestException as exc:
                st.error(f"Login failed — is the API running on {API_BASE_URL}? ({exc})")
    else:
        claims = st.session_state.claims
        st.success(f"Logged in as **{claims['name']}** ({claims['role']})")
        if st.button("Log out"):
            _do_logout()
            st.rerun()

    st.divider()
    st.header("Documents")

    uploaded_files = st.file_uploader(
        "Upload PDFs to ingest", type=["pdf"], accept_multiple_files=True
    )
    if uploaded_files and st.button("Ingest uploaded files"):
        for uploaded in uploaded_files:
            # Persist the original PDF under its own name (not just a throwaway
            # tempfile) so it can be previewed/downloaded later from "Ingested".
            safe_name = Path(uploaded.name).name
            persistent_path = RAW_PDF_DIR / safe_name
            persistent_path.write_bytes(uploaded.getbuffer())

            with st.spinner(f"Ingesting {uploaded.name}..."):
                try:
                    result = ingest_document(str(persistent_path))
                    st.success(
                        f"{result['filename']}: {result['num_sections']} sections, "
                        f"{result['num_chunks']} chunks"
                    )
                except Exception as exc:
                    st.error(f"Failed to ingest {uploaded.name}: {exc}")

    st.divider()
    st.subheader("Ask about")
    ingested_docs = list_ingested_documents()
    scope_options = {"All documents": None}
    for doc in ingested_docs:
        scope_options[doc["filename"]] = doc["document_id"]
    selected_scope = st.selectbox("Scope questions to", list(scope_options.keys()))
    st.session_state.scope_document_id = scope_options[selected_scope]
    if selected_scope != "All documents":
        st.caption("Questions will only search this document.")

    st.divider()
    st.subheader("Ingested")
    for doc in ingested_docs:
        pdf_path = RAW_PDF_DIR / doc["filename"]
        # Checking "Preview inline" triggers a rerun, and st.expander forgets it
        # was open unless told otherwise — key expanded= off the checkbox's own
        # (already-persisted) state so previewing doesn't collapse itself shut.
        stay_open = st.session_state.get(f"preview::{doc['document_id']}", False)
        with st.expander(f"{doc['filename']} — {doc['num_sections']} sections", expanded=stay_open):
            if not pdf_path.exists():
                st.caption("Original file not available (ingested before this feature was added).")
            else:
                pdf_bytes = pdf_path.read_bytes()
                st.download_button(
                    "Download",
                    data=pdf_bytes,
                    file_name=doc["filename"],
                    mime="application/pdf",
                    key=f"download::{doc['document_id']}",
                )
                if st.checkbox("Preview inline", key=f"preview::{doc['document_id']}"):
                    b64 = base64.b64encode(pdf_bytes).decode()
                    st.markdown(
                        f'<iframe src="data:application/pdf;base64,{b64}" '
                        f'width="100%" height="500"></iframe>',
                        unsafe_allow_html=True,
                    )

if "messages" not in st.session_state:
    st.session_state.messages = []


def _render_citations(citations: list[str]) -> None:
    with st.expander("Citations"):
        for citation in citations:
            if citation.startswith("HR system"):
                st.markdown(f"🔒 *{citation}*")
            else:
                st.markdown(f"📄 {citation}")


def _ask(question: str) -> dict:
    """Send a question to the API and append both sides to session history.
    Shared by the chat box and the suggested-prompt buttons so clicking a
    prompt behaves exactly like typing and submitting it."""
    st.session_state.messages.append({"role": "user", "content": question})
    try:
        response = requests.post(
            f"{API_BASE_URL}/query",
            json={
                "question": question,
                "document_id": st.session_state.get("scope_document_id"),
            },
            headers={"Authorization": f"Bearer {st.session_state.token}"},
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as exc:
        result = {"answer": f"Request to the API failed: {exc}", "citations": []}
    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "citations": result.get("citations", [])}
    )
    return result


tab_chat, tab_prompts, tab_history = st.tabs(["Chat", "Suggested Prompts", "History"])

# Suggested Prompts is handled BEFORE Chat renders, even though Chat is the
# first visible tab — tab content all executes every run regardless of which
# tab is active, so a prompt click here has to land in st.session_state.messages
# before the Chat tab's render loop below reads that list, or it'd show up a
# run late.
with tab_prompts:
    st.subheader("Click a prompt to ask it")
    if "token" not in st.session_state:
        st.caption("Log in to see suggestions for your role.")
    else:
        role = st.session_state.claims["role"]
        prompts = SUGGESTED_PROMPTS.get(role, []) + SUGGESTED_PROMPTS["general"]
        for prompt in prompts:
            if st.button(prompt, key=f"suggested::{prompt}", use_container_width=True):
                with st.spinner("Retrieving and generating..."):
                    result = _ask(prompt)
                with st.chat_message("user"):
                    st.markdown(prompt)
                with st.chat_message("assistant"):
                    st.markdown(result["answer"])
                    if result.get("citations"):
                        _render_citations(result["citations"])
                st.caption("Also added to the Chat tab.")

with tab_chat:
    scoped_filename = selected_scope if "token" in st.session_state and selected_scope != "All documents" else None
    st.caption(f"Searching: {scoped_filename}" if scoped_filename else "Searching: all ingested documents")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citations"):
                _render_citations(message["citations"])

    question = st.chat_input("Ask a question...")
    if question:
        if "token" not in st.session_state:
            st.error("Log in from the sidebar first.")
        else:
            with st.spinner("Retrieving and generating..."):
                _ask(question)
            # Rerun so the loop above (which runs before chat_input) picks up
            # the new pair — otherwise it renders below the input box instead
            # of appending to the history above it.
            st.rerun()

with tab_history:
    st.subheader("Your past conversations")
    if "token" not in st.session_state:
        st.caption("Log in to see your history.")
    else:
        try:
            response = requests.get(
                f"{API_BASE_URL}/history",
                headers={"Authorization": f"Bearer {st.session_state.token}"},
                timeout=30,
            )
            response.raise_for_status()
            past_messages = response.json()["messages"]
        except requests.RequestException as exc:
            past_messages = []
            st.error(f"Couldn't load history: {exc}")

        if not past_messages:
            st.caption("No past messages yet.")
        for message in past_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("citations"):
                    _render_citations(message["citations"])
