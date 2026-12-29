from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# =========================
# LOAD ENV VARIABLES
# =========================

load_dotenv()

# =========================
# LOAD PDF
# =========================

loader = PyPDFLoader("st.pdf")

docs = loader.load()

print(f"Total Pages Loaded: {len(docs)}")

# =========================
# SPLIT INTO CHUNKS
# =========================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)

print(f"Total Chunks Created: {len(chunks)}")

# =========================
# CREATE EMBEDDINGS
# =========================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================
# STORE IN CHROMADB
# =========================

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

print("ChromaDB Created Successfully")