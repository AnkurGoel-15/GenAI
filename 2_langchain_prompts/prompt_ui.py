import streamlit as st

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate, load_prompt
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation",
    max_new_tokens=200
)

model = ChatHuggingFace(llm=llm)

st.header("Research Tools")

# Static Prompt 
# user_input = st.text_input("Enter you prompt")

# Dynamic Prompt
paper_options = ["Research Paper", "Essay", "Blog Post", "Poem", "Story"]
style_options = ["Formal", "Casual", "Creative", "Persuasive", "Analytical"]
length_options = ["Short (100-200 words)", "Medium (300-500 words)", "Long (800+ words)"]

# Selectboxes
paper_input = st.selectbox("Choose Paper Type:", paper_options)
style_input = st.selectbox("Choose Writing Style:", style_options)
length_input = st.selectbox("Choose Length:", length_options)

template = PromptTemplate(
    template="""Write a {length_input} {paper_input} in a {style_input} style.""",
    input_variables=["length_input", "paper_input", "style_input"],
    validate_template=True
)

# prompt = load_prompt("<path of template in json format>")

# fill the placeholder
prompt = template.invoke({
    'length_input': length_input,
    'paper_input': paper_input,
    'style_input': style_input
})

if st.button("Summarize"):
    result = model.invoke(prompt)
    st.write(result.content)

# Run: streamlit run prompt_ui.py
