"""
Example: Using LangChain with Anthropic's Claude Models
-------------------------------------------------------
This script demonstrates how to query Claude via LangChain.
Claude URL: https://platform.claude.com/dashboard
"""

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

# Load environment variables (expects ANTHROPIC_API_KEY in .env)
load_dotenv()

def run_query(prompt: str, 
              model_name: str = "claude-3-5-sonnet-20241022",
              temperature: float = 0.7,
              max_tokens: int | None = None,
        ) -> str:
    """
    Run a query against Anthropic's Claude model.

    Args:
        prompt (str): The input text/question for the model.
        model_name (str): Claude model version to use.
        temperature (float): Controls creativity (0 = deterministic, >1 = more creative).
        max_tokens (int | None): Limits response length. None = default.

    Returns:
        str: The model's response content.
    """

    try:
        model = ChatAnthropic(model=model_name,
                              temperature=temperature,
                              max_tokens=max_tokens
                            )
        response = model.invoke(prompt)
        return response.content
    except Exception as e:
        return f"Error occurred: {e}"


print("Capital of India:")
print(run_query("What is the capital of India?", temperature=0))

print("\nIndian male names (deterministic):")
print(run_query("Write 5 Indian male names", temperature=0))

print("\nCreative cricket joke:")
print(run_query("Write a joke on cricket", temperature=1.5))

print("\nShort response (token-limited):")
print(run_query("Write 5 Indian male names", temperature=0, max_tokens=10))
