from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()


# Initialize the HuggingFaceEndpoint and ChatHuggingFace model
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template="Write a summary for the following poem - \n {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

# Create a TextLoader to load the content of the text file
loader = TextLoader("cricket.txt") # Ensure cricket.txt is in the same directory as this script
docs = loader.load()
# docs contains two keys - page_content and metadata.

chain = prompt | model | parser

result = chain.invoke({'text': docs[0].page_content})

print(result)