"""
Example: Using LangChain with HuggingFace Models
------------------------------------------------
This script demonstrates how to query HuggingFace models
with temperature and max_new_tokens settings.
"""

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

# Load environment variables (expects HUGGINGFACEHUB_API_TOKEN in .env)
load_dotenv()

def run_query(
    prompt: str,
    model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    temperature: float = 0.7,
    max_tokens: int = 200,
) -> str:
    """
    Run a query against a HuggingFace model.

    Args:
        prompt (str): The input text/question for the model.
        model_id (str): HuggingFace model repo ID.
        temperature (float): Controls creativity (0 = deterministic, >1 = more creative).
        max_tokens (int): Maximum number of tokens in the response.

    Returns:
        str: The model's response.
    """
    try:
        llm = HuggingFaceEndpoint(
            repo_id=model_id,
            task="text-generation",
            temperature=temperature,
            max_new_tokens=max_tokens,
        )
        # Wrap with LangChain chat interface
        model = ChatHuggingFace(llm=llm)
        response = model.invoke(prompt)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        return f"Error occurred: {e}"


print("Capital of India:")
print(run_query("What is the capital of India?", temperature=0))

print("\nIndian male names (deterministic):")
print(run_query("Write 5 Indian male names", temperature=0))

print("\nCreative cricket joke:")
print(run_query("Write a joke on cricket", temperature=1.2))

print("\nShort response (token-limited):")
print(run_query("Write 5 Indian male names", temperature=0, max_tokens=20))