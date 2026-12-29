from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# =========================
# LOAD ENV VARIABLES
# =========================

load_dotenv()

# =========================
# LOAD EMBEDDINGS
# =========================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# LOAD CHROMADB
# =========================

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# =========================
# CREATE RETRIEVER
# =========================

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# =========================
# LOAD GROQ MODEL
# =========================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

# =========================
# PROMPT TEMPLATE
# =========================

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful AI assistant.

Use ONLY the provided context to answer.

If the answer is not available in context,
say:
'I could not find the answer in the document.'
"""
        ),

        (
            "human",
            """
Context:
{context}

Question:
{question}
"""
        )
    ]
)


print(" RAG SYSTEM READY ")

print("Press 0 to Exit\n")

# =========================
# CHAT LOOP
# =========================

while True:

    query = input("You: ")

    if query == "0":
        break

    # Retrieve relevant chunks
    docs = retriever.invoke(query)

    # Combine context
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # Final prompt
    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # Generate answer
    response = llm.invoke(final_prompt)

    print(f"\nAI: {response.content}\n")