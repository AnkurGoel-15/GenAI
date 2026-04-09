"""
Example: Simple chatbot with Hugging Face + LangChain
-----------------------------------------------------
This script demonstrates a conversational loop using
LangChain's ChatHuggingFace interface with Hugging Face models.
"""

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Load environment variables (expects HUGGINGFACEHUB_API_TOKEN in .env)
load_dotenv()


def run_query(
    messages: list,
    model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    temperature: float = 0.7,
    max_tokens: int = 200,
) -> str:
    """
    Run a query against a HuggingFace model with chat history.

    Args:
        messages (list): List of LangChain message objects (SystemMessage, HumanMessage, AIMessage).
        model_id (str): Hugging Face model repo ID.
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
        model = ChatHuggingFace(llm=llm)
        response = model.invoke(messages)
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        return f"Error occurred: {e}"


def chatbot():
    """Main chatbot loop."""
    chat_history = [SystemMessage(content="You are a helpful assistant.")]

    print("Chatbot ready. Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            print("Exiting chat. Goodbye!")
            break

        chat_history.append(HumanMessage(content=user_input))
        result = run_query(chat_history)
        chat_history.append(AIMessage(content=result))

        print("AI:", result)

chatbot()