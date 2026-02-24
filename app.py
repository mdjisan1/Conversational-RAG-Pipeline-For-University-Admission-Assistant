# app.py
import os
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")
VECTORSTORE_PATH = "vectorstore/faiss_index"

app = FastAPI(title="Conversational RAG API")

# ----------------------------
# In-memory session store
# { session_id: [HumanMessage, AIMessage, ...] }
# ----------------------------
session_store: dict = {}

# ----------------------------
# Load models once at startup
# ----------------------------
@app.on_event("startup")
async def startup():
    global retriever, llm, router_chain, rag_chain, general_chain

    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Loading FAISS index...")
    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    print("Loading LLM...")
    llm = ChatOpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        model=OPENAI_MODEL,
        temperature=0
    )

    # Router
    router_prompt = ChatPromptTemplate.from_template("""
Decide if the following question requires looking up information from a university admission guidelines document.
Answer with only "yes" or "no".

Question: {question}
""")
    router_chain = router_prompt | llm | StrOutputParser()

    # RAG chain
    rag_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant.
Answer using the provided context from the document.
If the answer is not found in context, answer from your own knowledge and let the user know.

Context:
{context}"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])
    rag_chain = (
        {
            "context": RunnableLambda(lambda x: x["question"]) | retriever | format_docs,
            "question": RunnableLambda(lambda x: x["question"]),
            "chat_history": RunnableLambda(lambda x: x["chat_history"]),
        }
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    # General chain
    general_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful and friendly assistant."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])
    general_chain = (
        {
            "question": RunnableLambda(lambda x: x["question"]),
            "chat_history": RunnableLambda(lambda x: x["chat_history"]),
        }
        | general_prompt
        | llm
        | StrOutputParser()
    )

    print("System ready!")


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# ----------------------------
# Request / Response schemas
# ----------------------------
class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None  # If None, a new session is created

class ChatResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    routed_to: str  # "rag" or "general"


# ----------------------------
# Endpoints
# ----------------------------
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    # Create new session if not provided
    session_id = request.session_id or str(uuid.uuid4())

    # Get or create chat history for this session
    if session_id not in session_store:
        session_store[session_id] = []

    chat_history = session_store[session_id]

    # Route
    route = router_chain.invoke({"question": request.question}).strip().lower()

    if route == "yes":
        response = rag_chain.invoke({
            "question": request.question,
            "chat_history": chat_history
        })
        routed_to = "rag"
    else:
        response = general_chain.invoke({
            "question": request.question,
            "chat_history": chat_history
        })
        routed_to = "general"

    # Update session history
    chat_history.append(HumanMessage(content=request.question))
    chat_history.append(AIMessage(content=response))

    return ChatResponse(
        session_id=session_id,
        question=request.question,
        answer=response,
        routed_to=routed_to
    )


@app.get("/session/{session_id}/history")
async def get_history(session_id: str):
    """Returns the full chat history for a session."""
    if session_id not in session_store:
        raise HTTPException(status_code=404, detail="Session not found")

    history = session_store[session_id]
    return {
        "session_id": session_id,
        "message_count": len(history),
        "history": [
            {"role": "human" if isinstance(m, HumanMessage) else "ai", "content": m.content}
            for m in history
        ]
    }


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """Clears/deletes a session."""
    if session_id not in session_store:
        raise HTTPException(status_code=404, detail="Session not found")
    del session_store[session_id]
    return {"message": f"Session {session_id} deleted."}


@app.get("/sessions")
async def list_sessions():
    """Lists all active session IDs."""
    return {
        "active_sessions": list(session_store.keys()),
        "count": len(session_store)
    }


@app.get("/health")
async def health():
    return {"status": "ok"}