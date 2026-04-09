# Import hugging face embedding models
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# Example documents to store in the vector store
doc1 = Document(
    page_content="LangChain makes LLM apps easier. It provides tools for chaining prompts.", 
    metadata={"source": "doc1"}
    )
doc2 = Document(
    page_content="You can manage memory across sessions. Text splitters help handle large documents.", 
    metadata={"source": "doc2"}
    )
doc3 = Document(
    page_content="Integrations support embeddings and retrieval.", 
    metadata={"source": "doc3"}
    )

documents = [doc1, doc2, doc3]

vector_store = Chroma(
    embedding_function=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
    persist_directory="./chroma_db",
    collection_name="my_collection"
)

# Add documents to the vector store
vector_store.add_documents(documents)

vector_store.persist() # Persist the vector store to disk

vector_store.get(include=["embeddings", "metadatas", "documents"]) # Retrieve documents with embeddings and metadata

vector_store.similarity_search("What does LangChain do?", k=2) # Perform a similarity search for the query "What does LangChain do?" and retrieve the top 2 most similar documents
# print(result)
