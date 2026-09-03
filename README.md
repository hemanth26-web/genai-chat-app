# Aether PDF RAG Chatbot 🌌
A clean, premium, and zero-setup Retrieval-Augmented Generation (RAG) system built in Python using Streamlit and the Google Gemini API. Upload multiple PDFs, index them, perform semantic searches, and chat with your documents with reliable page-level citations.
---
## Features
- **Semantic Vector Search:** Ingests PDFs, chunks them with sliding windows, and indexes them using `text-embedding-004` embeddings.
- **Accurate Citations:** Every reply identifies exact source documents and page numbers used to formulate answers.
- **Interactive Source Review:** Expand matches to read original text snippets alongside similarity rankings.
- **Premium Dark Mode Interface:** Built with clean custom CSS, card layouts, blur backdrop-filters, and progress bar feedback.
- **In-Memory database:** Runs instantly without setting up heavy SQLite, pgvector, or cloud databases.
---
## Tech Stack
- **Frontend:** Streamlit
- **LLM/Embeddings:** Google Gemini (`gemini-1.5-flash` & `text-embedding-004`)
- **PDF Parser:** pypdf
- **Math/Vectors:** numpy
---
## Getting Started
### Prerequisites
- Python 3.9 or higher
- A Google Gemini API Key (Get one from [Google AI Studio](https://aistudio.google.com/))
### Installation & Run
1. Clone or navigate to the directory:
   ```bash
   cd pdf-rag-chatbot
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   # Using standard venv
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   pip install -r requirements.txt
   ```
   *Alternative: If you have `uv` installed:*
   ```bash
   uv venv
   # On Windows: .venv\Scripts\activate
   uv pip install -r requirements.txt
   ```
3. Launch the application:
   ```bash
   streamlit run app.py
   ```
4. Open the local address shown in the terminal (usually `http://localhost:8501`) in your browser.
---
## Usage Guide
1. **Enter Gemini API Key:** Input your API key in the sidebar. Note: If your system has `GEMINI_API_KEY` set as an environment variable, it will be loaded automatically.
2. **Upload & Process PDFs:** Upload one or more PDF files via the drag-and-drop box. Click **Process Documents** to parse, chunk, and embed.
3. **Chat:** Ask questions about the content of your files in the chat box!
4. **Inspect Sources:** Tap the **Citations & Retrieved Context Blocks** expander under any assistant message to review exact match paragraphs and semantic relevance scores.