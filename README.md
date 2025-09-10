# RAG Chatbot  

A Retrieval-Augmented Generation (RAG) chatbot built with Streamlit, LangChain, and Ollama, capable of answering user questions using both general knowledge and context from an uploaded PDF.  

This application allows to:  
- Upload a PDF document.  
- Embed and index it into a vector database (Chroma).  
- Ask questions about the PDF content.  
- Get AI-generated responses enhanced with relevant excerpts from the document.  
- Fall back to general knowledge when the answer is not in the PDF.  

---

## Installation  

### 1. Clone the repository  
```bash
git clone https://github.com/yourusername/rag-chatbot.git
cd rag-chatbot
```

### 2. Create and activate a virtual environment  
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies  
```bash
pip install -r requirements.txt
```

### 4. Run the application  
```bash
streamlit run app.py
```

---

## Configuration  

The chatbot configuration is defined in **config.py**:  

```python
CHAT_MODEL = "llama3.2:latest"
EMBED_MODEL = "nomic-embed-text"
TOP_K = 10
``` 

---

## High-Level Overview

1. Upload a PDF - The file is saved, hashed, and embedded into a vectorstore (Chroma).  
2. Ask a Question - Your query is compared against the embedded PDF chunks using similarity search.  
3. Generate Answer  
   - If relevant excerpts are found - Answer is built using both excerpts and general knowledge.  
   - If no relevant excerpts are found - Falls back to a general knowledge response.  
4. Provide Sources - When excerpts are used, page numbers are shown at the end of the answer.  

---

## Detailed Workflow  

### 1. File Handling (`helpers.py`)  
- The uploaded PDF is saved to `uploads/` with a unique name (`md5 hash + original filename`). Also ensures reproducibility and caching.  

### 2. Vectorstore Creation (`rag.py`)  
- Loads the PDF with **PyPDFLoader**.  
- Splits text into overlapping chunks using **RecursiveCharacterTextSplitter**.  
- Converts chunks into embeddings using **OllamaEmbeddings**.  
- Stores embeddings in a **Chroma vector database**, persisted to `stores/`.  
- If the same file is uploaded again - Loads the existing index instead of re-embedding.  

### 3. Query Processing  
- The query is embedded and compared to the vectorstore using **similarity search with scores**.  
- Top **k** relevant chunks are retrieved.  

### 4. Decision Logic  
- If retrieved chunks share meaningful tokens with the query - Use **Hybrid Prompt**:  
  ```text
  Answer using excerpts, and only add general knowledge when excerpts don’t fully answer.
  ```  
- If no relevant chunks - Use **General Prompt**:  
  ```text
  Answer using only general knowledge.
  ```  

### 5. Answer Generation (`prompts.py`)  
- **Hybrid Prompt** - Concatenates relevant excerpts + user query into a carefully designed template.  
- **General Prompt** - Uses chat history + query to generate a conversational response.  

### 6. Response Display (`app.py`)  
- Chat history is rendered with Streamlit’s chat UI.  
- Sources (page references) are displayed when context was used.  
- Responses are appended to session state for continuity.  

---

## Project Structure  

```
rag-chatbot/
|─ app.py               # Main Streamlit app
|─ config.py            # Config (models, retrieval settings)
|─ helpers.py           # File handling, hashing, tokenization
|─ prompts.py           # Prompt templates (hybrid + general)
|─ rag.py               # RAG logic (embedding, retrieval, formatting)
|─ requirements.txt     # Python dependencies
|─ uploads/             # Uploaded PDF files
|─ stores/              # Persistent Chroma vectorstores
```

---

## Example Usage  

1. Start the app:  
   ```bash
   streamlit run app.py
   ```
2. Upload a PDF (for example, a research paper).  
3. Ask a question such as:  
   > "Can you please give a summary of the paper?"  
4. The chatbot retrieves relevant sections, cites pages, and provides a concise answer.  

---

## Requirements  

The app requires the following (listed in `requirements.txt`):  
- `streamlit`  
- `langchain` + `langchain-community`  
- `chromadb`  
- `pypdf`  
- `ollama` (running locally for embeddings and LLM)  
