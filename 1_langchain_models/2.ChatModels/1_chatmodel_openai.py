"""
Example: Using LangChain with OpenAI's Chat Models
--------------------------------------------------
This script demonstrates how temperature and max token settings
affect the creativity and length of responses.
"""

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load environment variables (expects OPENAI_API_KEY in .env)
load_dotenv()

def run_query(prompt: str, temperature: float = 0.7, max_tokens: int | None = None) -> str:
    """
    Run a query against the OpenAI Chat model.

    Args:
        prompt (str): The input text/question for the model.
        temperature (float): Controls creativity (0 = deterministic, >1 = more creative).
        max_tokens (int | None): Limits response length. None = default.

    Returns:
        str: The model's response.
    """
    try:
        model = ChatOpenAI(
            model="gpt-4",
            temperature=temperature,
            max_completion_tokens=max_tokens,
        )
        return model.invoke(prompt)
    except Exception as ex:
        return f"Error occurred: {ex}"


print("Capital of India:")
print(run_query("What is the capital of India?", temperature=0))

print("\nIndian male names (deterministic):")
print(run_query("Write 5 Indian male names", temperature=0))

print("\nCricket joke (creative):")
print(run_query("Write a joke on cricket", temperature=1.5))

print("\nShort response (token-limited):")
print(run_query("Write 5 Indian male names", temperature=0, max_tokens=10))
