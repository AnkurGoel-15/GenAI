from langchain_core.document_loaders import TextLoader
from langchain.embeddings import OpenAIEmbeddings
from langchain_core.vectorstores import FAISS
from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the document
loader = TextLoader("docs.txt") # Ensures docs.txt is in the same directory as this script
documents = loader.load()

# Split the text into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# Convert texxt into embeddings & store in FAISS vector store
vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())

# Create a retriever from the vector store
retriever = vectorstore.as_retriever()

# Manually retrieve relevant documents based on a query
query = "What are the key takeaways from the document?"
retrieved_docs = retriever.get_relevant_documents(query)

retriever_text = "\n".join([doc.page_content for doc in retrieved_docs])

# Initialize the LLM
llm = OpenAI(model_name="gpt-3.5-turbo", temperature=0.7)

# Manually Pass Retrieved Text to the LLM
prompt = f"Based on the following text, answer the question: {query}\n\n{retriever_text}"
answer = llm.invoke(prompt)

# Print the answer
print("Answer: ", answer)
