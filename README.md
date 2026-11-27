# GenerativeAI

My personal playground for learning Generative AI - LLMs, prompt engineering, function calling, RAG, vector databases, and building AI-powered apps. Each folder is a small, self-contained experiment I built while learning a new concept.

## Projects

| Folder | Description |
| --- | --- |
| [llm-api-params](llm-api-params/) | Calling an LLM API (OpenAI-compatible, via Groq) and experimenting with parameters; scraping web content with BeautifulSoup to feed the model |
| [chatgpt-react](chatgpt-react/) | A simple ChatGPT-style chat UI built with React + Vite + Tailwind |
| [function-calling](function-calling/) | The basics of tool / function calling, step by step |
| [crypto-chatbot](crypto-chatbot/) | A chatbot that uses function calling to look up stock symbols and live prices from Yahoo Finance |
| [mini-rag](mini-rag/) | A minimal RAG pipeline: chunking Wikipedia pages, storing embeddings in ChromaDB, and answering questions from retrieved context |
| [weavite-ui](weavite-ui/) | A movie recommendation RAG app using the Weaviate vector database and a Gradio UI, run with Docker Compose |

## Tech stack

- **Languages:** Python, JavaScript
- **LLM providers:** OpenAI, Groq (OpenAI-compatible API)
- **Vector databases:** ChromaDB, Weaviate
- **UI:** React, Vite, Gradio
- **Other:** Docker, yfinance, Wikipedia API, BeautifulSoup


## Notes

This is a learning repo - the code favors clarity over production-readiness, and I keep adding new experiments as I explore more of the AI/LLM world.
