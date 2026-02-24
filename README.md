# 🎓 Conversational RAG API

A conversational AI assistant built with **LangChain**, **FastAPI**, and **FAISS** that answers questions from a university admission guidelines PDF while also handling general conversation. Each conversation is tracked using a unique **session ID**.

---

## 🧠 How It Works

For every user message, the system:
1. **Routes** the question — decides if it needs the PDF document or general LLM knowledge
2. **RAG path** — retrieves relevant chunks from the FAISS vector store and answers using document context
3. **General path** — answers directly using the LLM's own knowledge
4. **Remembers** conversation history per session using a session ID

---

## 🗂️ Project Structure

```
conversational_rag/
├── data/
│   └── your_document.pdf          # Source PDF file
├── vectorstore/
│   └── faiss_index/               # Auto-generated FAISS index
├── build_vectorstore.py           # Script to build the FAISS index from PDF
├── app.py                         # FastAPI application
├── .env                           # Environment variables (not committed)
├── .env.example                   # Example environment file
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/conversational_rag.git
cd conversational_rag
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=your_openai_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

### 5. Add your PDF

Place your PDF file inside the `data/` folder and update the `PDF_PATH` variable in `build_vectorstore.py`.

### 6. Build the vector store

```bash
python build_vectorstore.py
```

This will generate the FAISS index inside `vectorstore/faiss_index/`.

### 7. Run the API

```bash
uvicorn app:app --reload
```

The API will be available at `http://localhost:8000`.  
Interactive docs at `http://localhost:8000/docs`.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Send a message and get a response |
| `GET` | `/session/{session_id}/history` | Get chat history for a session |
| `DELETE` | `/session/{session_id}` | Delete a session |
| `GET` | `/sessions` | List all active sessions |
| `GET` | `/health` | Health check |

---

## 💬 Usage Example

### Start a new conversation

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the admission requirements?"}'
```

**Response:**
```json
{
  "session_id": "f3a1c2d4-8b29-4e10-a3f1-abc123def456",
  "question": "What are the admission requirements?",
  "answer": "According to the document, the admission requirements are...",
  "routed_to": "rag"
}
```

### Continue the conversation

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What about the application deadline?",
    "session_id": "f3a1c2d4-8b29-4e10-a3f1-abc123def456"
  }'
```

### View chat history

```bash
curl http://localhost:8000/session/f3a1c2d4-8b29-4e10-a3f1-abc123def456/history
```

### Delete a session

```bash
curl -X DELETE http://localhost:8000/session/f3a1c2d4-8b29-4e10-a3f1-abc123def456
```

---

## 📦 Requirements

```
fastapi
uvicorn
python-dotenv
langchain
langchain-openai
langchain-community
langchain-core
faiss-cpu
sentence-transformers
pypdf
```

---

## 🔮 Future Improvements

- [ ] Persistent session storage with Redis or a database
- [ ] Support for multiple PDF documents
- [ ] Streaming responses
- [ ] Authentication and API key management
- [ ] Docker support

---

## 📄 License

This project is licensed under the MIT License.
