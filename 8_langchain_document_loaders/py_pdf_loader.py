from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("path/to/your/file.pdf") # Ensure the PDF file is in the same directory as this script or provide the correct path
docs = loader.load()

# docs contains two keys - page_content and metadata.

print(len(docs)) # This will print the number of pages loaded from the PDF file
print(docs[0].page_content) # This will print the content of the first page of the PDF file
print(docs[0].metadata) # This will print the metadata of the first page of the PDF file