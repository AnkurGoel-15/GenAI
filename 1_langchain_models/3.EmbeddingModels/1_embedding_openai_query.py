"""
Example: Generating embeddings with OpenAI
------------------------------------------
This script demonstrates how to create embeddings for a query
using OpenAI's embedding models.
"""

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

# Load environment variables (expects OPENAI_API_KEY in .env)
load_dotenv()

def get_embedding(
    text: str,
    # Choose the right model:
    # - text-embedding-3-large → 3072 dimensions (cannot be reduced)
    # - text-embedding-3-small → 512 dimensions (can be reduced, e.g., 32)
    model: str = "text-embedding-3-large",
    dimension: int | None = None,
) -> list[float]:
    """
    Generate an embedding vector for the given text.

    Args:
        text (str): Input text to embed.
        model (str): Embedding model name.
        dimension (int | None): Optional dimension size (only supported by some models).

    Returns:
        list[float]: Embedding vector.
    """

    embedding = OpenAIEmbeddings(model=model, dimensions=dimension)
    return embedding.embed_query(text)

query = "What is the capital of India?"

# Use large model (default 3072 dimensions)
result_large = get_embedding(query, model="text-embedding-3-large")
print(f"Large embedding length: {len(result_large)}")
print(f"First 5 values: {result_large[:5]}")

# Use small model with reduced dimension
result_small = get_embedding(query, model="text-embedding-3-small", dimension=32)
print(f"\nSmall embedding length: {len(result_small)}")
print(f"First 5 values: {result_small[:5]}")
