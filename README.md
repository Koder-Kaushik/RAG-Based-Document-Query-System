🧠 RAG Document Query System

A powerful, GUI-driven Retrieval-Augmented Generation (RAG) system that allows you to seamlessly chat with your PDF documents. Built with persistent vector storage and smart hashing to eliminate redundant computations, making document analysis faster and more efficient.

[PHOTO 1: HERO IMAGE]
Instructions for Photo 1: Take a wide screenshot of the entire application window with a document loaded and a successful query/answer displayed. This gives visitors an immediate idea of what the app looks like.
![Main Interface](link_to_your_image_here)

🎯 What Problem Does This Solve?

The Problem: Extracting specific information from massive textbooks (like OS Concepts) or secure, encrypted PDFs is tedious. While AI can help, traditional script-based RAG systems have major drawbacks:

They lack user-friendly interfaces (mostly CLI-based).

They re-embed the entire document every time you run the script, wasting massive amounts of time and compute resources.

They either completely fail on encrypted documents or require hardcoded passwords, breaking when you feed them a normal, unlocked file.

The Solution:
This project provides a desktop graphical interface to make PDF querying accessible to anyone. Under the hood, it implements MD5 hashing and persistent ChromaDB storage. Once a document is embedded, the system remembers it. If you upload it again, it skips the expensive embedding process, reducing processing time by roughly 40%. It also features a dynamic decryption engine—it seamlessly reads normal PDFs, but if it detects a locked file, it safely prompts the user for a password via a GUI popup.

✨ Key Features

🖥️ Intuitive GUI: Built with Tkinter, featuring progress tracking, status logs, and clear result formatting.

💾 Smart Persistent Storage: Uses ChromaDB to save vector embeddings locally.

⚡ Zero Redundancy: Calculates MD5 hashes of uploaded files. If a file is recognized, it instantly loads cached embeddings instead of recalculating.

🔐 Dynamic Encrypted PDF Support: Automatically detects whether a PDF is password-protected. If locked, it triggers a secure GUI popup to ask for the password without breaking standard PDF workflows.

🔎 Transparent AI: Answers include Confidence Scores and precise Source Tracking (showing the exact page and a text preview of where the AI got its information).

🔑 Secure API Management: Saves API keys and model preferences locally so you don't have to re-enter them.

📸 Interface Tour & How to Use

[PHOTO 2: DOCUMENT UPLOAD & TRACKING]
Instructions for Photo 2: Take a cropped screenshot of the top section showing the "Document Upload" and "Loaded Documents" sections. Ideally, show the popup that appears when you click "View Loaded Documents".
![Document Tracking](link_to_your_image_here)

Upload your PDF: Click "Upload PDF Document". If the document has been seen before, the system will instantly use cached data! If it's encrypted, it will prompt you for the PIN.

Manage Library: View all locally embedded documents, their chunk counts, and file sizes.

[PHOTO 3: API & QUERY CONFIGURATION]
Instructions for Photo 3: Take a cropped screenshot of the "API Configuration" and "Query" input sections.
![API Setup](link_to_your_image_here)

Set API Key: Enter your Groq API key (OpenAI and Gemini support coming soon) and select your preferred LLM model (e.g., LLaMA 3, Mixtral).

Ask Questions: Type your query in plain English.

[PHOTO 4: RESULTS DASHBOARD]
Instructions for Photo 4: Take a screenshot of the bottom "Results" panel showing the Answer, Confidence Score, and the Sources list.
![Results View](link_to_your_image_here)

Review Sources: The AI generates an answer and cites the exact pages and text snippets it used to formulate its response.

🚀 Installation & Setup

Prerequisites

Python 3.8 or higher

A Groq API Key (Free tier works perfectly)

1. Clone the repository

git clone [https://github.com/yourusername/rag-document-query.git](https://github.com/yourusername/rag-document-query.git)
cd rag-document-query


2. Install dependencies

It is recommended to use a virtual environment.

pip install langchain-community pypdf sentence_transformers chromadb langchain-groq numpy


3. Run the Application

python RAG.py


🛠️ Tech Stack Architecture

UI Framework: Tkinter

Orchestration: LangChain

Embeddings: Sentence-Transformers (all-MiniLM-L6-v2)

Vector Database: ChromaDB

LLM Provider: Groq (ChatGroq)

Document Parsing: PyPDFLoader

Optimization: hashlib (MD5 document tracking)

🛣️ Roadmap

[x] Implement persistent Vector Storage

[x] Add MD5 Hashing to prevent redundant chunking

[x] Dynamic Encrypted PDF Support

[ ] Activate OpenAI & Gemini API integrations (UI placeholders exist)

[ ] Add dark mode toggle to the GUI

Developed by Kaushik