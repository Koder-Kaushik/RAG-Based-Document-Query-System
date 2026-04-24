import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
import threading
import os
import json
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import hashlib

# Import required libraries
try:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from sentence_transformers import SentenceTransformer
    import chromadb
    from langchain_groq import ChatGroq
    from langchain_core.prompts import PromptTemplate
    from langchain_core.messages import HumanMessage
    import uuid
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install langchain-community pypdf sentence_transformers chromadb langchain-groq")


class APIKeyManager:
    """Manages API keys with persistent storage"""

    def __init__(self, config_file="api_keys_config.json"):
        self.config_file = config_file
        self.keys = {}
        self.load_keys()

    def load_keys(self):
        """Load API keys from config file"""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    self.keys = json.load(f)
            except Exception as e:
                print(f"Error loading API keys: {e}")
                self.keys = {}
        else:
            self.keys = {}

    def save_keys(self, provider, api_key, model=None):
        """Save API key to config file"""
        if provider not in self.keys:
            self.keys[provider] = {}

        self.keys[provider]['api_key'] = api_key
        if model:
            self.keys[provider]['last_model'] = model

        try:
            with open(self.config_file, 'w') as f:
                json.dump(self.keys, f, indent=2)
            return True
        except Exception as e:
            print(f"Error saving API keys: {e}")
            return False

    def get_key(self, provider):
        """Get API key for provider"""
        if provider in self.keys:
            return self.keys[provider].get('api_key', '')
        return ''

    def get_last_model(self, provider):
        """Get last used model for provider"""
        if provider in self.keys:
            return self.keys[provider].get('last_model', None)
        return None


class DocumentTracker:
    """Tracks processed documents to avoid re-processing"""

    def __init__(self, tracking_file="document_tracking.json"):
        self.tracking_file = tracking_file
        self.documents = {}
        self.load_tracking()

    def load_tracking(self):
        """Load document tracking data"""
        if os.path.exists(self.tracking_file):
            try:
                with open(self.tracking_file, 'r') as f:
                    self.documents = json.load(f)
            except Exception as e:
                print(f"Error loading document tracking: {e}")
                self.documents = {}
        else:
            self.documents = {}

    def save_tracking(self):
        """Save document tracking data"""
        try:
            with open(self.tracking_file, 'w') as f:
                json.dump(self.documents, f, indent=2)
            return True
        except Exception as e:
            print(f"Error saving document tracking: {e}")
            return False

    def get_file_hash(self, file_path):
        """Calculate MD5 hash of file for unique identification"""
        hash_md5 = hashlib.md5()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            print(f"Error calculating hash: {e}")
            return None

    def is_document_processed(self, file_path):
        """Check if document has already been processed"""
        file_hash = self.get_file_hash(file_path)
        if not file_hash:
            return False

        return file_hash in self.documents

    def add_document(self, file_path, num_pages, num_chunks, chunk_ids):
        """Add document to tracking with chunk IDs"""
        file_hash = self.get_file_hash(file_path)
        if not file_hash:
            return False

        from datetime import datetime

        self.documents[file_hash] = {
            'filename': Path(file_path).name,
            'filepath': str(file_path),
            'num_pages': num_pages,
            'num_chunks': num_chunks,
            'processed_date': datetime.now().isoformat(),
            'file_size': os.path.getsize(file_path),
            'chunk_ids': chunk_ids  # NEW: Store chunk IDs for deletion
        }

        return self.save_tracking()

    def get_document_info(self, file_path):
        """Get info about a processed document"""
        file_hash = self.get_file_hash(file_path)
        if file_hash and file_hash in self.documents:
            return self.documents[file_hash]
        return None

    def get_chunk_ids(self, file_path):
        """Get chunk IDs for a document"""
        file_hash = self.get_file_hash(file_path)
        if file_hash and file_hash in self.documents:
            return self.documents[file_hash].get('chunk_ids', [])
        return []

    def list_all_documents(self):
        """List all processed documents"""
        return list(self.documents.values())

    def remove_document(self, file_path):
        """Remove document from tracking"""
        file_hash = self.get_file_hash(file_path)
        if file_hash and file_hash in self.documents:
            del self.documents[file_hash]
            return self.save_tracking()
        return False


class EmbeddingManager:
    """Handles document embedding generation using SentenceTransformer"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None

    def load_model(self, progress_callback=None):
        """Load the SentenceTransformer model"""
        try:
            if progress_callback:
                progress_callback("Loading embedding model...")
            self.model = SentenceTransformer(self.model_name)
            if progress_callback:
                progress_callback(f"Model loaded: {self.model.get_sentence_embedding_dimension()}D embeddings")
        except Exception as e:
            raise Exception(f"Error loading model: {e}")

    def generate_embeddings(self, texts: List[str], progress_callback=None) -> np.ndarray:
        """Generate embeddings for texts"""
        if not self.model:
            self.load_model(progress_callback)

        if progress_callback:
            progress_callback(f"Generating embeddings for {len(texts)} chunks...")

        embeddings = self.model.encode(texts, show_progress_bar=False)

        if progress_callback:
            progress_callback(f"Generated embeddings: {embeddings.shape}")

        return embeddings


class VectorStore:
    """Manages document embeddings in ChromaDB"""

    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "./vector_store"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None

    def initialize_store(self, progress_callback=None):
        """Initialize ChromaDB"""
        try:
            if progress_callback:
                progress_callback("Initializing vector store...")

            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "PDF document embeddings for RAG"}
            )

            if progress_callback:
                progress_callback(f"Vector store ready. Docs: {self.collection.count()}")
        except Exception as e:
            raise Exception(f"Error initializing vector store: {e}")

    def delete_document_chunks(self, chunk_ids: List[str], progress_callback=None):
        """Delete specific chunks from vector store"""
        if not self.collection or not chunk_ids:
            return

        try:
            if progress_callback:
                progress_callback(f"Deleting {len(chunk_ids)} old chunks from vector store...")

            self.collection.delete(ids=chunk_ids)

            if progress_callback:
                progress_callback(f"✓ Deleted old chunks. Remaining: {self.collection.count()}")
        except Exception as e:
            if progress_callback:
                progress_callback(f"Warning: Could not delete some chunks: {e}")

    def add_documents(self, documents: List[Any], embeddings: np.ndarray, progress_callback=None):
        """Add documents to vector store and return chunk IDs"""
        if not self.collection:
            self.initialize_store(progress_callback)

        if progress_callback:
            progress_callback(f"Adding {len(documents)} documents to vector store...")

        ids, metadatas, documents_text, embeddings_list = [], [], [], []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        self.collection.add(
            ids=ids,
            embeddings=embeddings_list,
            metadatas=metadatas,
            documents=documents_text
        )

        if progress_callback:
            progress_callback(f"Successfully added documents. Total: {self.collection.count()}")

        return ids  # Return the chunk IDs

    def get_total_documents(self):
        """Get total number of documents in store"""
        if self.collection:
            return self.collection.count()
        return 0


class RAGRetriever:
    """Handles query-based retrieval from vector store"""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve relevant documents"""
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )

        retrieved_docs = []
        if results['documents'] and results['documents'][0]:
            for i, (doc_id, document, metadata, distance) in enumerate(
                zip(results['ids'][0], results['documents'][0], 
                    results['metadatas'][0], results['distances'][0])):

                similarity_score = 1 - distance
                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        'id': doc_id,
                        'content': document,
                        'metadata': metadata,
                        'similarity_score': similarity_score,
                        'rank': i + 1
                    })

        return retrieved_docs


class RAGGUIAPP:
    def __init__(self, root):
        self.root = root
        self.root.title("RAG Document Query System")
        self.root.geometry("1200x850")

        # Initialize managers
        self.api_key_manager = APIKeyManager()
        self.document_tracker = DocumentTracker()

        # Initialize components
        self.embedding_manager = None
        self.vector_store = None
        self.retriever = None
        self.documents = []
        self.current_file = None

        # API configurations
        self.api_providers = {
            "Groq": {"models": ["openai/gpt-oss-120b", "gemma2-9b-it", "llama3-70b-8192", "mixtral-8x7b-32768"]},
            "OpenAI": {"models": ["gpt-4", "gpt-3.5-turbo"]},
            "Gemini": {"models": ["gemini-pro", "gemini-1.5-pro"]},
        }

        self.setup_ui()
        self.load_saved_settings()
        self.load_existing_documents()

    def setup_ui(self):
        """Setup the GUI layout"""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(5, weight=1)

        # === Section 1: Document Upload ===
        upload_frame = ttk.LabelFrame(main_frame, text="📁 Document Upload", padding="10")
        upload_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        self.upload_btn = ttk.Button(upload_frame, text="Upload PDF Document", command=self.upload_document)
        self.upload_btn.grid(row=0, column=0, padx=5)

        self.file_label = ttk.Label(upload_frame, text="No file uploaded", foreground="gray")
        self.file_label.grid(row=0, column=1, padx=10, sticky=tk.W)

        # Document list button
        self.list_docs_btn = ttk.Button(upload_frame, text="📋 View Loaded Documents", command=self.show_document_list)
        self.list_docs_btn.grid(row=0, column=2, padx=5)

        # === Section 2: Loaded Documents Info ===
        docs_info_frame = ttk.LabelFrame(main_frame, text="📚 Loaded Documents", padding="5")
        docs_info_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        self.docs_info_label = ttk.Label(docs_info_frame, text="Loading...", foreground="blue")
        self.docs_info_label.grid(row=0, column=0, sticky=tk.W, padx=5)

        # === Section 3: API Configuration ===
        api_frame = ttk.LabelFrame(main_frame, text="🔑 API Configuration", padding="10")
        api_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        # API Provider
        ttk.Label(api_frame, text="API Provider:").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.api_var = tk.StringVar(value="Groq")
        api_dropdown = ttk.Combobox(api_frame, textvariable=self.api_var, values=list(self.api_providers.keys()), state="readonly", width=15)
        api_dropdown.grid(row=0, column=1, padx=5)
        api_dropdown.bind("<<ComboboxSelected>>", self.update_models)

        # API Key
        ttk.Label(api_frame, text="API Key:").grid(row=0, column=2, sticky=tk.W, padx=5)
        self.api_key_var = tk.StringVar(value="")
        api_key_entry = ttk.Entry(api_frame, textvariable=self.api_key_var, width=40, show="*")
        api_key_entry.grid(row=0, column=3, padx=5)

        # Save API Key button
        self.save_key_btn = ttk.Button(api_frame, text="💾 Save Key", command=self.save_api_key)
        self.save_key_btn.grid(row=0, column=4, padx=5)

        # Model Selection
        ttk.Label(api_frame, text="Model:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        self.model_var = tk.StringVar(value="openai/gpt-oss-120b")
        self.model_dropdown = ttk.Combobox(api_frame, textvariable=self.model_var, values=self.api_providers["Groq"]["models"], state="readonly", width=25)
        self.model_dropdown.grid(row=1, column=1, columnspan=2, padx=5, pady=5, sticky=tk.W)

        # === Section 4: Query Input ===
        query_frame = ttk.LabelFrame(main_frame, text="❓ Query", padding="10")
        query_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        query_frame.columnconfigure(0, weight=1)

        self.query_entry = ttk.Entry(query_frame, width=80)
        self.query_entry.grid(row=0, column=0, padx=5, sticky=(tk.W, tk.E))
        self.query_entry.bind("<Return>", lambda e: self.process_query())

        self.query_btn = ttk.Button(query_frame, text="Ask Question", command=self.process_query)
        self.query_btn.grid(row=0, column=1, padx=5)

        # === Section 5: Loading/Status ===
        status_frame = ttk.LabelFrame(main_frame, text="⚙️ Status", padding="10")
        status_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        status_frame.columnconfigure(0, weight=1)

        self.status_text = scrolledtext.ScrolledText(status_frame, height=6, wrap=tk.WORD, state='disabled')
        self.status_text.grid(row=0, column=0, sticky=(tk.W, tk.E))

        self.progress_bar = ttk.Progressbar(status_frame, mode='indeterminate')
        self.progress_bar.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)

        # === Section 6: Results ===
        results_frame = ttk.LabelFrame(main_frame, text="📊 Results", padding="10")
        results_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)

        self.results_text = scrolledtext.ScrolledText(results_frame, wrap=tk.WORD, font=("Arial", 10))
        self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Configure text tags for formatting
        self.results_text.tag_config("title", font=("Arial", 12, "bold"), foreground="#2E4053")
        self.results_text.tag_config("answer", font=("Arial", 10), foreground="#1C2833")
        self.results_text.tag_config("source_header", font=("Arial", 11, "bold"), foreground="#2E4053")
        self.results_text.tag_config("source_item", font=("Arial", 9), foreground="#34495E")
        self.results_text.tag_config("preview", font=("Arial", 9, "italic"), foreground="#5D6D7E", background="#F8F9F9")
        self.results_text.tag_config("confidence", font=("Arial", 10, "bold"), foreground="#27AE60")

    def load_existing_documents(self):
        """Load and display existing documents in vector store"""
        try:
            # Initialize vector store to check existing documents
            if not self.vector_store:
                self.vector_store = VectorStore()
                self.vector_store.initialize_store()

            # Get document count
            doc_count = self.vector_store.get_total_documents()
            tracked_docs = self.document_tracker.list_all_documents()

            if doc_count > 0:
                info_text = f"✅ {len(tracked_docs)} document(s) loaded ({doc_count} chunks in vector store)"
                self.docs_info_label.config(text=info_text, foreground="green")
                self.log_status(f"Found {len(tracked_docs)} previously loaded documents")

                # Initialize retriever if documents exist
                if not self.embedding_manager:
                    self.embedding_manager = EmbeddingManager()
                    self.embedding_manager.load_model(self.log_status)

                if not self.retriever:
                    self.retriever = RAGRetriever(self.vector_store, self.embedding_manager)
                    self.log_status("✅ Ready to answer questions!")
            else:
                self.docs_info_label.config(text="No documents loaded. Upload a PDF to get started.", foreground="gray")

        except Exception as e:
            self.docs_info_label.config(text=f"Error loading documents: {str(e)}", foreground="red")

    def show_document_list(self):
        """Show list of loaded documents in a popup"""
        docs = self.document_tracker.list_all_documents()

        if not docs:
            messagebox.showinfo("No Documents", "No documents have been loaded yet.")
            return

        # Create popup window
        popup = tk.Toplevel(self.root)
        popup.title("Loaded Documents")
        popup.geometry("600x400")

        # Add scrolled text
        text_widget = scrolledtext.ScrolledText(popup, wrap=tk.WORD, font=("Courier", 9))
        text_widget.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Format document list
        text_widget.insert(tk.END, "="*60 + "\n")
        text_widget.insert(tk.END, "LOADED DOCUMENTS\n")
        text_widget.insert(tk.END, "="*60 + "\n\n")

        for i, doc in enumerate(docs, 1):
            text_widget.insert(tk.END, f"{i}. {doc['filename']}\n")
            text_widget.insert(tk.END, f"   Pages: {doc['num_pages']} | Chunks: {doc['num_chunks']}\n")
            text_widget.insert(tk.END, f"   Processed: {doc['processed_date'][:19]}\n")
            text_widget.insert(tk.END, f"   Size: {doc['file_size'] / 1024:.1f} KB\n\n")

        text_widget.config(state='disabled')

        # Add close button
        close_btn = ttk.Button(popup, text="Close", command=popup.destroy)
        close_btn.pack(pady=5)

    def load_saved_settings(self):
        """Load saved API keys and settings"""
        provider = self.api_var.get()
        saved_key = self.api_key_manager.get_key(provider)

        # Try environment variable first, then saved key
        env_key = os.getenv("GROQ_API_KEY", "")
        if env_key:
            self.api_key_var.set(env_key)
        elif saved_key:
            self.api_key_var.set(saved_key)

        # Load last used model
        last_model = self.api_key_manager.get_last_model(provider)
        if last_model and last_model in self.api_providers[provider]["models"]:
            self.model_var.set(last_model)

    def save_api_key(self):
        """Save current API key to config"""
        provider = self.api_var.get()
        api_key = self.api_key_var.get().strip()
        model = self.model_var.get()

        if not api_key:
            messagebox.showwarning("Empty Key", "Please enter an API key to save.")
            return

        if self.api_key_manager.save_keys(provider, api_key, model):
            messagebox.showinfo("Success", f"API key for {provider} saved successfully!")
            self.log_status(f"✓ API key saved for {provider}")
        else:
            messagebox.showerror("Error", "Failed to save API key.")

    def update_models(self, event=None):
        """Update model dropdown based on selected API"""
        provider = self.api_var.get()
        models = self.api_providers[provider]["models"]
        self.model_dropdown['values'] = models

        # Load saved key for this provider
        saved_key = self.api_key_manager.get_key(provider)
        if saved_key:
            self.api_key_var.set(saved_key)
        else:
            self.api_key_var.set("")

        # Load last used model
        last_model = self.api_key_manager.get_last_model(provider)
        if last_model and last_model in models:
            self.model_var.set(last_model)
        else:
            self.model_var.set(models[0])

    def log_status(self, message, clear=False):
        """Log status messages"""
        self.status_text.configure(state='normal')
        if clear:
            self.status_text.delete(1.0, tk.END)
        self.status_text.insert(tk.END, f"• {message}\n")
        self.status_text.see(tk.END)
        self.status_text.configure(state='disabled')
        self.root.update_idletasks()

    def upload_document(self):
        """Handle document upload"""
        file_path = filedialog.askopenfilename(
            title="Select PDF Document",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")]
        )

        if file_path:
            self.current_file = file_path
            filename = Path(file_path).name
            self.file_label.config(text=f"Selected: {filename}", foreground="green")

            # Check if document already processed
            if self.document_tracker.is_document_processed(file_path):
                doc_info = self.document_tracker.get_document_info(file_path)
                response = messagebox.askyesno(
                    "Document Already Loaded",
                    f"This document was already processed:\n\n"
                    f"Filename: {doc_info['filename']}\n"
                    f"Pages: {doc_info['num_pages']}\n"
                    f"Chunks: {doc_info['num_chunks']}\n"
                    f"Processed: {doc_info['processed_date'][:19]}\n\n"
                    f"Click YES to delete old version and re-process as NEW\n"
                    f"Click NO to use existing embeddings (instant)"
                )

                if response:
                    # User clicked YES - Delete old and process new
                    self.log_status("User chose to re-process document", clear=True)
                    self.log_status("Preparing to delete old embeddings...")

                    # Process with reprocessing flag
                    thread = threading.Thread(target=self.process_document, args=(file_path, True))
                    thread.daemon = True
                    thread.start()
                else:
                    # User clicked NO - Use existing
                    self.log_status(f"✅ Using existing embeddings for {filename}")
                    self.file_label.config(text=f"Using cached: {filename}", foreground="blue")
                    return
            else:
                # New document - process normally
                thread = threading.Thread(target=self.process_document, args=(file_path, False))
                thread.daemon = True
                thread.start()

    def process_document(self, file_path, reprocess=False):
        """Process uploaded document"""
        try:
            self.log_status("Starting document processing...", clear=not reprocess)
            self.progress_bar.start()
            self.upload_btn.config(state='disabled')

            # If reprocessing, delete old chunks first
            if reprocess:
                old_chunk_ids = self.document_tracker.get_chunk_ids(file_path)
                if old_chunk_ids:
                    self.log_status(f"Deleting {len(old_chunk_ids)} old chunks from vector store...")
                    self.vector_store.delete_document_chunks(old_chunk_ids, self.log_status)

                # Remove from tracking
                self.document_tracker.remove_document(file_path)
                self.log_status("✓ Old document data removed")

            # Load PDF
            self.log_status(f"Loading PDF: {Path(file_path).name}")
            
            try:
                # 1. Try loading it normally first (for standard, unencrypted PDFs)
                loader = PyPDFLoader(file_path)
                documents = loader.load()
            except Exception as e:
                # 2. If it fails because of encryption, trigger a popup asking for the password
                error_msg = str(e).lower()
                if "encrypted" in error_msg or "password" in error_msg or "decrypted" in error_msg:
                    from tkinter import simpledialog
                    
                    # Pause the loading thread to ask the user for the password
                    pwd = simpledialog.askstring("Password Required", 
                                                 f"The file {Path(file_path).name} is encrypted.\nPlease enter the password:", 
                                                 show='*')
                    if pwd:
                        self.log_status("Password provided, attempting to decrypt...")
                        loader = PyPDFLoader(file_path, password=pwd)
                        documents = loader.load()
                    else:
                        raise Exception("A password is required to process this encrypted document.")
                else:
                    # If it failed for a completely different reason, raise the normal error
                    raise e

            num_pages = len(documents)
            self.log_status(f"✓ Loaded {num_pages} pages")


            # Split into chunks
            self.log_status("Splitting document into chunks...")
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            chunks = text_splitter.split_documents(documents)
            num_chunks = len(chunks)
            self.log_status(f"✓ Created {num_chunks} chunks")

            # Initialize embedding manager
            if not self.embedding_manager:
                self.embedding_manager = EmbeddingManager()
                self.log_status("Loading embedding model...")
                self.embedding_manager.load_model(self.log_status)

            # Generate embeddings
            texts = [doc.page_content for doc in chunks]
            self.log_status("Generating embeddings...")
            embeddings = self.embedding_manager.generate_embeddings(texts, self.log_status)

            # Initialize vector store
            if not self.vector_store:
                self.vector_store = VectorStore()
                self.vector_store.initialize_store(self.log_status)

            # Add to vector store and get chunk IDs
            self.log_status("Adding to vector store...")
            chunk_ids = self.vector_store.add_documents(chunks, embeddings, self.log_status)

            # Track document with chunk IDs
            self.document_tracker.add_document(file_path, num_pages, num_chunks, chunk_ids)
            self.log_status(f"✓ Document tracked for future use")

            # Initialize retriever
            self.retriever = RAGRetriever(self.vector_store, self.embedding_manager)

            # Update document info display
            tracked_docs = self.document_tracker.list_all_documents()
            doc_count = self.vector_store.get_total_documents()
            info_text = f"✅ {len(tracked_docs)} document(s) loaded ({doc_count} chunks in vector store)"
            self.docs_info_label.config(text=info_text, foreground="green")

            action = "re-processed" if reprocess else "processed"
            self.log_status(f"✅ Document {action} successfully!")
            self.log_status("Ready to answer questions!")

            messagebox.showinfo("Success", f"Document {action} successfully!\n\n"
                              f"Pages: {num_pages}\n"
                              f"Chunks: {num_chunks}\n"
                              f"Total documents: {len(tracked_docs)}")

        except Exception as e:
            self.log_status(f"❌ Error: {str(e)}")
            messagebox.showerror("Error", f"Failed to process document:\n{str(e)}")
        finally:
            self.progress_bar.stop()
            self.upload_btn.config(state='normal')

    def process_query(self):
        """Process user query"""
        query = self.query_entry.get().strip()

        if not query:
            messagebox.showwarning("Empty Query", "Please enter a question.")
            return

        if not self.retriever:
            messagebox.showwarning("No Document", "Please upload a document first.")
            return

        api_key = self.api_key_var.get().strip()
        if not api_key:
            messagebox.showwarning("No API Key", "Please enter your API key.")
            return

        # Process in thread
        thread = threading.Thread(target=self.execute_query, args=(query, api_key))
        thread.daemon = True
        thread.start()

    def execute_query(self, query, api_key):
        """Execute RAG query"""
        try:
            self.log_status(f"Processing query: {query}", clear=True)
            self.progress_bar.start()
            self.query_btn.config(state='disabled')

            # Retrieve context
            self.log_status("Retrieving relevant context...")
            results = self.retriever.retrieve(query, top_k=5, score_threshold=0.1)

            if not results:
                self.display_results({
                    'answer': 'No relevant context found in the document.',
                    'sources': [],
                    'confidence': 0.0,
                    'context': ''
                })
                return

            self.log_status(f"✓ Found {len(results)} relevant chunks")

            # Prepare context
            context = "\n\n".join([doc['content'] for doc in results])

            # Format sources
            sources = []
            for doc in results:
                source_file = doc['metadata'].get('source', doc['metadata'].get('source_file', 'unknown'))

                if source_file != 'unknown':
                    source_path = Path(source_file)
                    source_name = source_path.stem
                else:
                    source_name = 'unknown'

                sources.append({
                    'source': source_name,
                    'page': doc['metadata'].get('page', 'unknown'),
                    'score': doc['similarity_score'],
                    'preview': doc['content'][:200] + '...'
                })

            confidence = max([doc['similarity_score'] for doc in results])

            # Initialize LLM
            self.log_status(f"Initializing {self.api_var.get()} LLM...")
            provider = self.api_var.get()
            model = self.model_var.get()

            if provider == "Groq":
                llm = ChatGroq(
                    groq_api_key=api_key,
                    model_name=model,
                    temperature=0.1,
                    max_tokens=1024
                )
            else:
                self.log_status(f"❌ {provider} not yet implemented")
                messagebox.showwarning("Not Implemented", f"{provider} support coming soon!")
                return

            # Generate answer
            self.log_status("Generating answer...")
            prompt = f"""Use the following context to answer the question concisely.
Context:
{context}

Question: {query}

Answer:"""

            response = llm.invoke([HumanMessage(content=prompt)])

            # Display results
            result = {
                'answer': response.content,
                'sources': sources,
                'confidence': confidence,
                'context': context
            }

            self.display_results(result)
            self.log_status("✅ Answer generated successfully!")

        except Exception as e:
            self.log_status(f"❌ Error: {str(e)}")
            messagebox.showerror("Error", f"Failed to process query:\n{str(e)}")
        finally:
            self.progress_bar.stop()
            self.query_btn.config(state='normal')

    def display_results(self, result):
        """Display query results with improved formatting"""
        self.results_text.configure(state='normal')
        self.results_text.delete(1.0, tk.END)

        # Answer
        self.results_text.insert(tk.END, "ANSWER:\n", "title")
        self.results_text.insert(tk.END, f"{result['answer']}\n\n", "answer")

        # Confidence
        confidence_pct = result['confidence'] * 100
        self.results_text.insert(tk.END, f"Confidence Score: {confidence_pct:.1f}%\n\n", "confidence")

        # Sources
        if result['sources']:
            self.results_text.insert(tk.END, "SOURCES:\n", "source_header")
            for i, source in enumerate(result['sources'], 1):
                score_str = f"{source['score']:.3f}"
                source_line = f"{i}. {source['source']} (Page: {source['page']}, Score: {score_str})\n"
                self.results_text.insert(tk.END, source_line, "source_item")

                preview_text = f"   Preview: {source['preview']}\n\n"
                self.results_text.insert(tk.END, preview_text, "preview")

        self.results_text.configure(state='disabled')


def main():
    root = tk.Tk()
    app = RAGGUIAPP(root)
    root.mainloop()


if __name__ == "__main__":
    main()
