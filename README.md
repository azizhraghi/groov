# GROOV: Multi-Agent AI Study Group Platform

GROOV is a full-stack, AI-driven educational platform that orchestrates multiple AI agents to simulate a collaborative study group. Powered by local LLMs (via Ollama) and advanced Retrieval-Augmented Generation (RAG) pipelines, GROOV allows users to engage in dynamic, multi-perspective study sessions, process complex documents, and experience real-time text-to-speech interactions.

## 🚀 Key Features

- **Multi-Agent Orchestration**: Engages multiple distinct AI personas simultaneously, allowing for debates, collaborative problem-solving, and varied explanations of complex topics.
- **Advanced RAG Pipeline**: Integrates `PyPDF2`, `sentence-transformers`, and `FAISS` to ingest study materials (PDFs), vectorize content, and retrieve contextually relevant information during study sessions.
- **Local LLM Integration**: Fully compatible with Ollama, enabling private, cost-effective, and fast inferences using locally hosted open-weight models.
- **Real-Time Text-to-Speech (TTS)**: Utilizes `edge-tts` to give each agent a distinct voice, providing an immersive, auditory learning experience.
- **Full-Stack Architecture**: Built with a robust **FastAPI** backend and a responsive Vanilla JS frontend, featuring real-time state synchronization.
- **Secure Authentication**: Implements JWT-based authentication using `passlib`, `bcrypt`, and `python-jose` for secure user session management.

## 🛠️ Tech Stack

### Backend
- **Framework**: FastAPI, Uvicorn
- **AI & RAG**: Ollama, FAISS (CPU), Sentence Transformers, PyPDF2
- **Audio/TTS**: Edge-TTS
- **Security**: Python-JOSE (JWT), Passlib, Bcrypt

### Frontend
- **Core**: Vanilla JavaScript, HTML5, CSS3
- **Features**: Real-time study lobby, dynamic avatar rendering, interactive study session interface.

## 📂 Project Structure

```text
groov/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI application entry point
│   │   ├── models.py        # Pydantic data models & schemas
│   │   ├── config.py        # Environment variables & configuration
│   │   ├── routers/         # API endpoints (auth, session, tts, avatars)
│   │   ├── services/        # Core business logic (LLM orchestration, auth)
│   │   ├── rag/             # Document processing and FAISS vector store logic
│   │   └── prompts/         # System prompts for distinct AI personas
│   └── requirements.txt     # Python dependencies
├── frontend/                # Static assets and frontend UI
│   ├── index.html           # Landing page
│   ├── lobby.html           # Study session lobby
│   ├── auth.html            # Authentication UI
│   ├── app.js               # Core frontend logic
│   └── style.css            # UI styling
└── README.md                # Project documentation
```

## ⚙️ Getting Started

### Prerequisites
- Python 3.9+
- [Ollama](https://ollama.ai/) installed and running locally with your preferred models (e.g., `llama3`, `mistral`).

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/azizhraghi/groov.git
   cd groov
   ```

2. **Set up a virtual environment**
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   cd backend
   pip install -r requirements.txt
   ```

4. **Environment Variables**
   Create a `.env` file in the `backend` directory based on `config.py` requirements (e.g., JWT secret keys, Ollama host URLs).

### Running the Application

1. Ensure Ollama is running in the background.
2. Start the FastAPI server:
   ```bash
   cd backend
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
3. Open your browser and navigate to `http://localhost:8000` to access the GROOV platform.

## 🧠 Core Systems

### The RAG Pipeline
When a user uploads a study document, the system parses the text using `PyPDF2`, chunks it, and generates embeddings via `sentence-transformers`. These embeddings are stored in a local `FAISS` index. During a session, agent queries are matched against this index to pull the most relevant context, grounding the AI's responses in the source material.

### Agentic Orchestration
The backend manages a stateful conversation loop where multiple AI agents can interject, respond to each other, or address the user directly. This is managed by distinct prompt injections and conversation history tracking per session.

## 📄 License
This project is open-source and available under the MIT License.
