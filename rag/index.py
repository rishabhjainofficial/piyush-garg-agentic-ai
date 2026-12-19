from h11._abnf import chunk_size
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

pdf_path = Path(__file__).parent/"nodejs.pdf"

loader = PyPDFLoader(file_path=str(pdf_path))
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=400
)

chunks = text_splitter.split_documents(documents=docs)

vectorstore = QdrantVectorStore.from_documents(
    documents=chunks, 
    embedding=embeddings, 
    url="http://localhost:6333",
    collection_name="learning-rag"
)

print("Vector store created successfully!")