# rag.py

from pathlib import Path
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.docstore.document import Document
from helpers import ensure_dir, tokenize

def build_or_load_vectorstore(
  pdf_path, persist_root, embed_model_name
):
  file_hash = Path(pdf_path).read_bytes()
  import hashlib

  file_hash = hashlib.md5(file_hash).hexdigest()
  persist_dir = persist_root / file_hash
  ensure_dir(persist_dir)

  embeddings = OllamaEmbeddings(model=embed_model_name)

  # Load existing index if present
  if any(persist_dir.iterdir()):
    return Chroma(persist_directory=str(persist_dir), embedding_function=embeddings)

  # Otherwise, build it
  loader = PyPDFLoader(str(pdf_path))
  docs = loader.load()
  splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
  chunks = splitter.split_documents(docs)

  vs = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=str(persist_dir))
  vs.persist()
  return vs


def similarity_with_scores(vs, query, k):
  return vs.similarity_search_with_relevance_scores(query, k=k)


def likely_in_file(query, docs):
  q_tokens = set(tokenize(query))
  if not q_tokens:
    return False
  joined = " ".join(d.page_content for d in docs)
  context_tokens = set(tokenize(joined))
  return len(q_tokens & context_tokens) > 0


def format_sources(docs):
  lines = set()
  for d in docs:
    page = d.metadata.get("page", None)
    src = d.metadata.get("source", "uploaded PDF")
    lines.add(f"- {src}, page {page + 1}" if page is not None else f"- {src}")
  return "\n".join(list(lines))