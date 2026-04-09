"""
Example: Semantic similarity search with OpenAI embeddings
----------------------------------------------------------
This script demonstrates how to embed documents and queries,
then compute cosine similarity to find the best match.
"""

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables (expects OPENAI_API_KEY in .env)
load_dotenv()

def get_embeddings(
    documents: list[str],
    query: str,
    model: str = "text-embedding-3-small",
    dimensions: int | None = 300,
) -> tuple[list[list[float]], list[float]]:
    """
    Generate embeddings for documents and a query.

    Args:
        documents (list[str]): List of text documents.
        query (str): Query string.
        model (str): Embedding model name.
        dimensions (int | None): Optional dimension size (only supported by some models).

    Returns:
        tuple: (document_embeddings, query_embedding)
    """
    embedding = OpenAIEmbeddings(model=model, dimensions=dimensions)
    doc_embeddings = embedding.embed_documents(documents)
    query_embedding = embedding.embed_query(query)
    return doc_embeddings, query_embedding


def find_best_match(documents: list[str], query: str) -> tuple[str, float]:
    """
    Find the most similar document to the query using cosine similarity.

    Args:
        documents (list[str]): List of text documents.
        query (str): Query string.

    Returns:
        tuple: (best_matching_document, similarity_score)
    """
    doc_embeddings, query_embedding = get_embeddings(documents, query)
    scores = cosine_similarity([query_embedding], doc_embeddings)[0]

    # Get index of best match
    index, score = max(enumerate(scores), key=lambda x: x[1])
    return documents[index], score


docs = [
    "Sachin Tendulkar is revered as the God of Cricket, his records and consistency made him the heartbeat of Indian cricket for decades.",
    "MS Dhoni, The Captain Cool, known for his calm leadership and finishing skills, who led India to World Cup glory in 2007 and 2011.",
    "Virat Kohli, the modern-day run machine, admired for his aggressive batting style and unmatched consistency across formats.",
    "Rohit Sharma is considered as the Hitman, famous for his effortless stroke play and record-breaking double centuries in ODIs.",
    "Gautam Gambhir, a gritty opener whose crucial knocks in the 2007 T20 World Cup and 2011 World Cup finals were pivotal in India's triumphs.",
]

query = "tell me about Virat Kohli"

best_doc, score = find_best_match(docs, query)

print("Query:", query)
print("Best match:", best_doc)
print("Similarity score:", round(score, 4))
