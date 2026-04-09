"""
Example: Using LangChain with Anthropic's Claude Models
-------------------------------------------------------
This script demonstrates how to query Claude via LangChain.
"""

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables (expects GOOGLE_API_KEY in .env)
load_dotenv()

def run_query(
        prompt: str,
        model_name: str = "gemini-1.5-pro",
        temperature: float = 0.7,
        max_tokens: int | None = None
) -> str:
    """
    Run a query against Google's Gemini model.

    Args:
        prompt (str): The input text/question for the model.
        model_name (str): Gemini model version to use.
        temperature (float): Controls creativity (0 = deterministic, >1 = more creative).
        max_tokens (int | None): Limits response length. None = default.

    Returns:
        str: The model's response content.
    """
    try:
        model = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens
            )
        return model.invoke(prompt)
    except Exception as ex:
        return f"Error occured: {ex}"


print("Capital of India:")
print(run_query("What is the capital of India?", temperature=0))

print("\nIndian male names (deterministic):")
print(run_query("Write 5 Indian male names", temperature=0))

print("\nCricket joke (creative):")
print(run_query("Write a joke on cricket", temperature=1.5))

print("\nShort response (token-limited):")
print(run_query("Write 5 Indian male names", temperature=0, max_tokens=10))