from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Generate a 2 pointer lines from the following text \n {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

chains = prompt1 | model | parser | prompt2 | model | parser

result = chains.invoke({"topic": "AI"})

print(result)

# Graphical representative of above sequential chains
chains.get_graph().print_ascii()