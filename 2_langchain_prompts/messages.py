"""
Example: Simple chatbot with OpenAI + LangChain
-----------------------------------------------
This script demonstrates a single-turn conversation using
LangChain's ChatOpenAI interface with structured messages.
"""

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Load environment variables (expects OPENAI_API_KEY in .env)
load_dotenv()


def run_query(messages: list) -> str:
    """
    Run a query against the OpenAI chat model.

    Args:
        messages (list): List of LangChain message objects (SystemMessage, HumanMessage, AIMessage).

    Returns:
        str: The model's response.
    """
    try:
        model = ChatOpenAI()
        response = model.invoke(messages)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        return f"Error occurred: {e}"


def main():
    """Main entry point for the chatbot example."""
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="Tell me about LangChain."),
    ]

    result = run_query(messages)
    messages.append(AIMessage(content=result))

    print("Conversation Messages:")
    for msg in messages:
        print(f"{msg.type.capitalize()}: {msg.content}")

main()