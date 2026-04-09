from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation",
    max_new_tokens=200
)

model = ChatHuggingFace(llm=llm)

# Prompt 1 -> detailed report
template1 = PromptTemplate(
    template ="Write a detailed report on {topic}",
    input_variables=["topic"]
)

prompt1 = template1.invoke({"topic":"Blackhole"})
print("---------------------------- prompt1", prompt1)

result = model.invoke(prompt1)
print("---------------------------- result", result)

# Prompt 2 -> summary report
template2 = PromptTemplate(
    template ="Write a 5 line summary on the following text./n {text}",
    input_variables=["text"]
)

prompt2 = template2.invoke({"text":result.content})
print("---------------------------- prompt2", prompt2)

result1 = model.invoke(prompt2)
print("---------------------------- result", result1)

print(result1.content)