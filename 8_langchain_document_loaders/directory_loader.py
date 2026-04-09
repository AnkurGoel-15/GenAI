from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

# Create a DirectoryLoader to load all PDF files from the specified directory
loader = DirectoryLoader(
    "path/to/your/directory", 
    glob="*.pdf",
    loader_cls=PyPDFLoader) # Ensure the directory path is correct and contains PDF files

docs = loader.load()

print(len(docs)) # This will print the total number of PDF files loaded from the directory
print(docs[0].page_content)
