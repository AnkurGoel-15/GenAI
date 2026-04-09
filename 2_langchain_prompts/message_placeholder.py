"""
Example: Using MessagesPlaceholder in ChatPromptTemplate
--------------------------------------------------------
This script demonstrates how to load chat history from a file
and inject it into a prompt template with role-based messages.
"""

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# Load environment variables (good practice, even if not used here)
load_dotenv()


def load_chat_history(file_path: str) -> list:
    """
    Load chat history from a text file.

    Args:
        file_path (str): Path to the chat history file.

    Returns:
        list: List of LangChain message objects (HumanMessage, AIMessage).
    """
    history = []
    try:
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Simple convention: prefix "Human:" or "AI:" in file
                if line.startswith("Human:"):
                    history.append(HumanMessage(content=line.replace("Human:", "").strip()))
                elif line.startswith("AI:"):
                    history.append(AIMessage(content=line.replace("AI:", "").strip()))
                else:
                    # Default to human if no prefix
                    history.append(HumanMessage(content=line))
    except FileNotFoundError:
        print(f"Warning: {file_path} not found. Starting with empty history.")
    return history


def build_prompt(chat_history: list, query: str) -> str:
    """
    Build a prompt with system role and chat history.

    Args:
        chat_history (list): List of LangChain message objects.
        query (str): Current user query.

    Returns:
        str: Final formatted prompt string.
    """
    chat_template = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful customer support agent."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{query}"),
    ])

    prompt = chat_template.invoke({"chat_history": chat_history, "query": query})
    return str(prompt)


# Load chat history from file
history = load_chat_history("chat_history.txt")
print("Loaded chat history:", history)

# Build prompt with new query
query = "Where is my refund?"
final_prompt = build_prompt(history, query)

print("\nGenerated Prompt:")
print(final_prompt)