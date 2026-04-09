from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv

load_dotenv()

model_id = "openai/gpt-oss-120b"

llm = HuggingFaceEndpoint(
    repo_id=model_id,
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

messages = [
    {"role": "assistant", "content": "Explain why pakistan is dangereous for world in short."},
]

result=model.invoke(messages)
print(result.content)