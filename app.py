# app.py

import streamlit as st
from pathlib import Path
from typing import List

from langchain_community.chat_models import ChatOllama
from langchain.docstore.document import Document

from config import CHAT_MODEL, EMBED_MODEL, TOP_K
from helpers import save_uploaded_pdf_to_disk
from prompts import build_general_prompt, build_hybrid_prompt
from rag import build_or_load_vectorstore, similarity_with_scores, likely_in_file, format_sources


st.set_page_config(page_title="RAG Chatbot", layout="wide")

if "messages" not in st.session_state:
  st.session_state.messages = []
if "vectorstore" not in st.session_state:
  st.session_state.vectorstore = None
if "pdf_name" not in st.session_state:
  st.session_state.pdf_name = None


st.title("RAG Chatbot")

uploaded = st.file_uploader("Upload a PDF (optional)", type=["pdf"])

# File upload 
if uploaded is not None:
  uploads_dir = Path("uploads")
  pdf_path = save_uploaded_pdf_to_disk(uploaded, uploads_dir)
  st.session_state.pdf_name = uploaded.name

  with st.spinner("Processing PDF…"):
    stores_dir = Path("stores")
    st.session_state.vectorstore = build_or_load_vectorstore(
      pdf_path, persist_root=stores_dir, embed_model_name=EMBED_MODEL
    )

  st.toast(f"File embedded and ready: {uploaded.name}")

st.divider()

# Render chat history 
for m in st.session_state.messages:
  with st.chat_message("user" if m['role'] == "user" else "assistant"):
    st.markdown(f"**User**" if m['role'] == "user" else "**Chatbot**")
    st.write(m['content'])

user_msg = st.chat_input("Type your message…")
if user_msg:
  st.session_state.messages.append({"role": "user", "content": user_msg})
  with st.chat_message("human"):
    st.markdown("**User**")
    st.write(user_msg)

  llm = ChatOllama(model=CHAT_MODEL)
  answer_text = ""
  used_context = False
  topdocs: List[Document] = []

  if st.session_state.vectorstore is not None:
    try:
      results = similarity_with_scores(st.session_state.vectorstore, user_msg, k=TOP_K)
      topdocs = [d for d, _ in results]
      context_str = "\n\n---\n\n".join(doc.page_content for doc in topdocs) if topdocs else ""
      used_context = True

      if not topdocs or not likely_in_file(user_msg, topdocs):
        notice = (
          f'The file does not contain information about "{user_msg}". '
          f"However, here’s what I know:\n\n"
        )
        prompt = build_general_prompt(user_msg, history=st.session_state.messages)
        resp = llm.invoke(prompt)
        general_text = getattr(resp, "content", str(resp))
        answer_text = notice + general_text
        used_context = False
      else:
        prompt = build_hybrid_prompt(user_msg, context=context_str)
        resp = llm.invoke(prompt)
        answer_text = getattr(resp, "content", str(resp))

    except Exception:
      used_context = False
      prompt = build_general_prompt(user_msg, history=st.session_state.messages)
      resp = llm.invoke(prompt)
      answer_text = getattr(resp, "content", str(resp))
  else:
    prompt = build_general_prompt(user_msg, history=st.session_state.messages)
    resp = llm.invoke(prompt)
    answer_text = getattr(resp, "content", str(resp))

  if used_context and topdocs:
    srcs = format_sources(topdocs)
    if srcs.strip():
      answer_text += "\n\n**Sources**\n" + srcs

  st.session_state.messages.append({"role": "assistant", "content": answer_text})
  with st.chat_message("assistant"):
    st.markdown(f"**Chatbot**")
    st.write(answer_text)
