from langchain_community.document_loaders import CSVLoader

# Create a CSVLoader to load the content of the CSV file
loader = CSVLoader("path/to/your/file.csv") # Ensure the CSV file is in the same directory as this script or provide the correct path
docs = loader.load()

print(len(docs)) # This will print the number of rows loaded from the CSV file
print(docs[0].page_content) # This will print the content of the first row of the CSV file
print(docs[0].metadata) # This will print the metadata of the first row of the CSV file, including the column names and values.
