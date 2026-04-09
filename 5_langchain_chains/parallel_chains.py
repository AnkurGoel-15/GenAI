from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv

load_dotenv()

parser = StrOutputParser()

llm1=HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation"
)
model1=ChatHuggingFace(llm=llm1)

llm2=HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    task="text-generation"
)
model2=ChatHuggingFace(llm=llm2)

prompt1=PromptTemplate(
    template="Generate short and simple notes from the following text \n {text}",
    input_variables=["text"]
)

prompt2=PromptTemplate(
    template="Generate a 5 short question answers from the following text \n {text}",
    input_variables=["text"]
)

prompt3=PromptTemplate(
    template="Merge the provided notes and quiz into a single document \n notes -> {notes} and quiz {quiz}",
    input_variables=["notes", "quiz"]
)

parallel_chain=RunnableParallel({
    "notes": prompt1 | model1 | parser,
    "quiz": prompt2 | model2 | parser
})

merge_chain= prompt3 | model1 | parser

chain=parallel_chain | merge_chain

text="""In today’s rapidly evolving digital landscape, the ability to integrate artificial intelligence into everyday workflows has become a defining skill for developers and innovators alike. By combining structured problem-solving with creative experimentation, professionals can unlock new efficiencies, streamline communication, and design experiences that feel both intuitive and impactful. The real challenge lies not in adopting the latest tools, but in cultivating a mindset of continuous learning—one that embraces iteration, adapts to setbacks, and seeks clarity in complexity. This balance of technical precision and human-centered design is what ultimately transforms technology from a utility into a catalyst for meaningful progress.
"""

result = chain.invoke({"text":text})

print(result)

chain.get_graph().print_ascii()