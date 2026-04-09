"""
Example: Generating embeddings for multiple documents
-----------------------------------------------------
This script demonstrates how to embed documents using OpenAI's
embedding models with LangChain.
"""

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

# Load environment variables (expects OPENAI_API_KEY in .env)
load_dotenv()

# Choose the right model:
# - text-embedding-3-large → 3072 dimensions (cannot be reduced)
# - text-embedding-3-small → 512 dimensions (can be reduced, e.g., 32)    
def get_document_embeddings(
    documents: list[str],
    model: str = "text-embedding-3-small",
    dimensions: int | None = 32,
) -> list[list[float]]:
    """
    Generate embeddings for a list of documents.

    Args:
        documents (list[str]): List of text documents to embed.
        model (str): Embedding model name.
        dimensions (int | None): Optional dimension size (only supported by some models).

    Returns:
        list[list[float]]: List of embedding vectors.
    """
    embedding = OpenAIEmbeddings(model=model, dimensions=dimensions)
    return embedding.embed_documents(documents)

docs = [
    "Delhi is the capital of India",
    "Paris is the capital of France",
    "Lucknow is the capital of UP",
]

# Generate embeddings
results = get_document_embeddings(docs)

# Display summary
print(f"Number of documents: {len(results)}")
print(f"Embedding length: {len(results[0])}")
print(f"First document embedding (first 5 values): {results[0][:5]}")