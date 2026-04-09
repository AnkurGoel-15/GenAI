"""
Example: Generating embeddings with Hugging Face
------------------------------------------------
This script demonstrates how to create embeddings for queries
and documents using Hugging Face models with LangChain.
"""

from langchain_huggingface import HuggingFaceEmbeddings

def get_query_embedding(
    text: str,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> list[float]:
    """
    Generate an embedding vector for a single query.

    Args:
        text (str): Input text to embed.
        model_name (str): Hugging Face model name.

    Returns:
        list[float]: Embedding vector.
    """
    embedding = HuggingFaceEmbeddings(model_name=model_name)
    return embedding.embed_query(text)


def get_document_embeddings(
    documents: list[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> list[list[float]]:
    """
    Generate embeddings for a list of documents.

    Args:
        documents (list[str]): List of text documents to embed.
        model_name (str): Hugging Face model name.

    Returns:
        list[list[float]]: List of embedding vectors.
    """
    embedding = HuggingFaceEmbeddings(model_name=model_name)
    return embedding.embed_documents(documents)


query = "Delhi is the capital of India"

# Query embedding
query_embedding = get_query_embedding(query)
print("Query embedding (first 5 values):", query_embedding[:5])
print("Embedding length:", len(query_embedding))

# Document embeddings
docs = [
    "Delhi is the capital of India",
    "Paris is the capital of France",
    "Lucknow is the capital of UP",
]
doc_embeddings = get_document_embeddings(docs)
print("\nNumber of documents:", len(doc_embeddings))
print("Document embedding length:", len(doc_embeddings[0]))
print("First document embedding (first 5 values):", doc_embeddings[0][:5])