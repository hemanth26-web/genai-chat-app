import os
import re
from typing import List, Dict, Any, Tuple
import numpy as np
import pypdf
import google.generativeai as genai
class RAGEngine:
    def __init__(self, api_key: str):
        """Initialize the RAG Engine with the Google Gemini API Key."""
        self.api_key = api_key
        genai.configure(api_key=self.api_key)
        self.embedding_model = "models/text-embedding-004"
        self.llm_model = "gemini-1.5-flash"
        
        # In-memory document storage
        # Structure: list of dicts with: 'text', 'source', 'page', 'embedding'
        self.chunks_db: List[Dict[str, Any]] = []
    def extract_text_from_pdf(self, pdf_file: Any, filename: str) -> List[Dict[str, Any]]:
        """
        Extract text from an uploaded PDF file-like object.
        Returns a list of pages: [{'text': str, 'page': int, 'source': str}]
        """
        pages = []
        try:
            reader = pypdf.PdfReader(pdf_file)
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    pages.append({
                        "text": text.strip(),
                        "page": i + 1,
                        "source": filename
                    })
        except Exception as e:
            raise ValueError(f"Failed to read PDF file '{filename}': {str(e)}")
        return pages
    def chunk_text(self, pages: List[Dict[str, Any]], chunk_size: int = 800, overlap: int = 150) -> List[Dict[str, Any]]:
        """
        Split extracted page texts into overlapping chunks while preserving source metadata.
        """
        chunks = []
        for page_data in pages:
            text = page_data["text"]
            source = page_data["source"]
            page_num = page_data["page"]
            
            # Simple word-based chunking
            words = text.split()
            if not words:
                continue
                
            # Iterate through words with overlap
            i = 0
            while i < len(words):
                chunk_words = words[i:i + chunk_size]
                chunk_text = " ".join(chunk_words)
                
                # Check for meaningful content
                if chunk_text.strip():
                    chunks.append({
                        "text": chunk_text,
                        "source": source,
                        "page": page_num
                    })
                
                # Advance step index
                i += (chunk_size - overlap)
                if i >= len(words) - overlap and i < len(words):
                    # Prevent small final fragments if we are close to the end
                    break
        return chunks
    def process_documents(self, uploaded_files: List[Any], on_progress=None) -> int:
        """
        Parse uploaded files, chunk them, generate embeddings, and load into our in-memory store.
        """
        all_pages = []
        for i, file_obj in enumerate(uploaded_files):
            if on_progress:
                on_progress(f"Parsing PDF {i+1}/{len(uploaded_files)}: {file_obj.name}...", 0.1 + (i / len(uploaded_files)) * 0.2)
            
            # Reset file pointer to beginning just in case
            file_obj.seek(0)
            pages = self.extract_text_from_pdf(file_obj, file_obj.name)
            all_pages.extend(pages)
        if not all_pages:
            raise ValueError("No text could be extracted from the uploaded PDF documents.")
        if on_progress:
            on_progress("Splitting text into chunks...", 0.4)
        
        chunks = self.chunk_text(all_pages)
        if not chunks:
            raise ValueError("Document contents were too short or empty after processing.")
        if on_progress:
            on_progress(f"Generating embeddings for {len(chunks)} text chunks...", 0.5)
        # Batch embedding generation (Gemini embedding API accepts batch lists)
        batch_size = 50
        texts_to_embed = [c["text"] for c in chunks]
        embeddings = []
        for start_idx in range(0, len(texts_to_embed), batch_size):
            end_idx = min(start_idx + batch_size, len(texts_to_embed))
            batch = texts_to_embed[start_idx:end_idx]
            
            if on_progress:
                progress_val = 0.5 + (start_idx / len(texts_to_embed)) * 0.4
                on_progress(f"Embedding chunks {start_idx + 1} to {end_idx} of {len(texts_to_embed)}...", progress_val)
            
            response = genai.embed_content(
                model=self.embedding_model,
                content=batch,
                task_type="retrieval_document"
            )
            embeddings.extend(response["embedding"])
        # Attach embeddings to chunks and save in memory
        for idx, emb in enumerate(embeddings):
            chunks[idx]["embedding"] = np.array(emb, dtype=np.float32)
        self.chunks_db.extend(chunks)
        
        if on_progress:
            on_progress("Ingestion complete!", 1.0)
            
        return len(chunks)
    def search_similar_chunks(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search the loaded database for top_k chunks most similar to the query.
        """
        if not self.chunks_db:
            return []
        # Embed query
        query_emb_response = genai.embed_content(
            model=self.embedding_model,
            content=query,
            task_type="retrieval_query"
        )
        query_emb = np.array(query_emb_response["embedding"], dtype=np.float32)
        # Calculate similarity
        scored_chunks = []
        for chunk in self.chunks_db:
            doc_emb = chunk["embedding"]
            # Cosine similarity is dot product because Gemini embeddings are L2 normalized
            similarity = float(np.dot(query_emb, doc_emb))
            scored_chunks.append((similarity, chunk))
        # Sort by similarity descending
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        # Return the top K chunks with score appended to chunk details
        results = []
        for score, chunk in scored_chunks[:top_k]:
            result_item = chunk.copy()
            # Remove embedding from returned dict to keep output clean/light
            result_item.pop("embedding", None)
            result_item["score"] = score
            results.append(result_item)
            
        return results
    def generate_answer(self, query: str, context_chunks: List[Dict[str, Any]], chat_history: List[Dict[str, str]] = None) -> Any:
        """
        Generate answer from Gemini using context chunks and optional chat history.
        Returns a streaming generator or string response.
        """
        # Format the context block
        context_str = ""
        for i, chunk in enumerate(context_chunks):
            context_str += f"--- SOURCE {i+1} (File: {chunk['source']}, Page: {chunk['page']}) ---\n"
            context_str += f"{chunk['text']}\n\n"
        # System instructions to ground the model
        system_instruction = (
            "You are a helpful, expert AI assistant answering questions about uploaded documents.\n"
            "Use the provided context sections below to answer the query. "
            "If the answer cannot be found or inferred from the context, state that you don't know or that "
            "the documents do not contain the answer. Do not make up answers.\n"
            "Format your response nicely with markdown (bullet points, bold text, etc.).\n"
            "At the end of your response or when quoting specific facts, cite your sources by mentioning the file name "
            "and page number (e.g. [File: doc.pdf, Page: 4])."
        )
        # Build prompt
        prompt = f"Context from documents:\n{context_str}\n\n"
        
        # Include conversation history context if present
        if chat_history:
            prompt += "Recent conversation history:\n"
            for msg in chat_history[-5:]: # Keep last 5 messages for context
                role_label = "User" if msg["role"] == "user" else "Assistant"
                prompt += f"{role_label}: {msg['content']}\n"
            prompt += "\n"
        prompt += f"Current User Query: {query}\n\nAnswer:"
        # Call Gemini with system instructions
        model = genai.GenerativeModel(
            model_name=self.llm_model,
            system_instruction=system_instruction
        )
        
        # Request stream response
        response = model.generate_content(prompt, stream=True)
        return response
    def clear_database(self):
        """Clear all loaded document chunks."""
        self.chunks_db = []