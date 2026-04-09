from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

# Load environment variables (expects HUGGINGFACEHUB_API_TOKEN in .env)
load_dotenv()

def hf_connector(
    model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    temperature: float = 0.7,
    max_tokens: int = 200,
) -> ChatHuggingFace:
    """
    Connect to a HuggingFace model.

    Args:
        model_id (str): HuggingFace model repo ID.
        temperature (float): Controls creativity (0 = deterministic, >1 = more creative).
        max_tokens (int): Maximum number of tokens in the response.

    Returns:
        ChatHuggingFace: The connected model.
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
        return model
    except Exception as e:
        return f"Error occurred: {e}"