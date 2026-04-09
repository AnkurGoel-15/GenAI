"""
Example: Using ChatPromptTemplate in LangChain
----------------------------------------------
This script demonstrates how to build a structured prompt
with system and human roles using LangChain.
"""

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables (good practice, even if not used here)
load_dotenv()


def build_prompt(domain: str, topic: str) -> str:
    """
    Build a chat prompt with system and human roles.

    Args:
        domain (str): Domain expertise for the system role.
        topic (str): Topic to explain.

    Returns:
        str: Final formatted prompt string.
    """

    # Valid roles are system, human, ai, tool, function
    chat_template = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful {domain} expert."),
        ("human", "Explain in simple terms, what is {topic}?"),
    ])

    prompt = chat_template.invoke({"domain": domain, "topic": topic})
    return str(prompt)


final_prompt = build_prompt("cricket", "Dusra")

print("Generated Prompt:")
print(final_prompt)