import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_MODEL = os.getenv("OPENAI_MODEL")
VECTORSTORE_PATH = "vectorstore/faiss_index"

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def main():
    print("Initializing system...")

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load FAISS
    vectorstore = FAISS.load_local(
        VECTORSTORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # LLM
    llm = ChatOpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        model=OPENAI_MODEL,
        temperature=0
    )

    # --- RAG Prompt (for document-related questions) ---
    rag_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant.
Answer using the provided context from the document.
If the answer is not found in context, answer from your own knowledge and let the user know.

Context:
{context}"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    # --- General Prompt (for casual/general questions) ---
    general_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful and friendly assistant."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

    # --- Router: decides if the question needs the document ---
    router_prompt = ChatPromptTemplate.from_template("""
Decide if the following question requires looking up information from a university admission guidelines document.
Answer with only "yes" or "no".

Question: {question}
""")

    router_chain = router_prompt | llm | StrOutputParser()

    # --- RAG chain ---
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

    # --- General chain ---
    general_chain = (
        {
            "question": RunnableLambda(lambda x: x["question"]),
            "chat_history": RunnableLambda(lambda x: x["chat_history"]),
        }
        | general_prompt
        | llm
        | StrOutputParser()
    )

    # Chat history
    chat_history = []

    print("System ready! Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        # Route the question
        route = router_chain.invoke({"question": user_input}).strip().lower()

        if route == "yes":
            response = rag_chain.invoke({
                "question": user_input,
                "chat_history": chat_history
            })
        else:
            response = general_chain.invoke({
                "question": user_input,
                "chat_history": chat_history
            })

        # Update chat history
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=response))

        print(f"AI: {response}\n")

if __name__ == "__main__":
    main()