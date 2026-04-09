"""
Example: Running Hugging Face models locally with LangChain
-----------------------------------------------------------
This script demonstrates how to load and query a Hugging Face
model locally using a pipeline with temperature and max tokens.
"""

import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# Load environment variables (optional, but good practice)
load_dotenv()

# Set Hugging Face cache directory (optional, helps manage large models)
os.environ["HF_HOME"] = "D:/huggingface_cache"


def run_query(
    prompt: str,
    model_id: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    temperature: float = 0.7,
    max_tokens: int = 100,
) -> str:
    """
    Run a query against a Hugging Face model locally.

    Args:
        prompt (str): The input text/question for the model.
        model_id (str): Hugging Face model repo ID or local path.
        temperature (float): Controls creativity (0 = deterministic, >1 = more creative).
        max_tokens (int): Maximum number of tokens in the response.

    Returns:
        str: The model's response content.
    """
    try:
        llm = HuggingFacePipeline.from_model_id(
            model_id=model_id,
            task="text-generation",
            pipeline_kwargs={
                "temperature": temperature,
                "max_new_tokens": max_tokens,
            },
        )
        model = ChatHuggingFace(llm=llm)
        response = model.invoke(prompt)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        return f"Error occurred: {e}"

print("Capital of India:")
print(run_query("What is the capital of India?", temperature=0.7))

print("\nIndian male names (deterministic):")
print(run_query("Write 5 Indian male names", temperature=0.7))

print("\nCreative cricket joke:")
print(run_query("Write a joke on cricket", temperature=1.2))

print("\nShort response (token-limited):")
print(run_query("Write 5 Indian male names", temperature=0.7, max_tokens=20))