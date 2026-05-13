# 📚 Document Q&A System with RAG & LangChain

A domain-agnostic Retrieval-Augmented Generation (RAG) system enabling natural-language Q&A over technical documents, research papers, and policy materials.

**Stack:** Python · LangChain · ChromaDB · Sentence-Transformers · Hugging Face · Groq API · Streamlit

## Features

- Multi-format support — PDF, TXT, DOCX
- Semantic chunking with RecursiveCharacterTextSplitter
- Vector search via ChromaDB + Sentence-Transformers (all-MiniLM-L6-v2)
- Conversational memory — follow-up questions work naturally
- Source citations — every answer shows which chunks it came from
- Hallucination guard — custom prompt forces refusal when context is insufficient
- Fast inference via Groq's free LPU API

## Quick Start

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your Groq API key from https://console.groq.com
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## How to Use

1. Enter your Groq API key in the sidebar (or set it in .env)
2. Upload one or more documents (PDF, TXT, or DOCX)
3. Click "Process Documents" — the app chunks, embeds, and indexes them
4. Ask questions in the chat box at the bottom
5. Expand "Sources" under each answer to see which chunks were used

## Deploy to Streamlit Cloud

1. Push this repo to GitHub
2. Go to https://share.streamlit.io
3. Click "New app" → connect your repo → select app.py
4. In App settings → Secrets, add: GROQ_API_KEY = "your_actual_key_here"
5. Deploy.

## License

MIT
