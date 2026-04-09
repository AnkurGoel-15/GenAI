from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser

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

# Prompt 2 -> summary report
template2 = PromptTemplate(
    template ="Write a 5 line summary on the following text./n {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({"topic":"black hole"})

print(result)