from langchain_community.document_loaders import WebBaseLoader
from dotenv import load_dotenv

load_dotenv()

url = "https://en.wikipedia.org/wiki/Artificial_intelligence" # You can replace this with any URL you want to load
loader = WebBaseLoader(url)
docs = loader.load()

print(docs[0].page_content) # This will print the content of the webpage
print(docs[0].metadata) # This will print the metadata of the webpage, including