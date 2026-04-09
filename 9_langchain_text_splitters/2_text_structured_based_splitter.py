from langchain_text_splitters import RecursiveCharacterTextSplitter

# Example text to split
text = """LangChain makes LLM apps easier.
It provides tools for chaining prompts.
You can manage memory across sessions.
Text splitters help handle large documents.
Integrations support embeddings and retrieval."""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=50, 
    chunk_overlap=0,
)

# Perform the text splitting
splitted_text = splitter.split_text(text)

print(splitted_text)