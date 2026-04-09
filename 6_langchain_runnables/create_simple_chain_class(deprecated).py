import random

class NakliLLm:

    def __init__(self):
        print("LLM Created")
    
    def predict(self, prompt):
        response_list = [
            "Delhi is the capital of India.",
            "IPL is the most popular cricket league in the world.",
            "AI stands for Artificial Intelligence.",
        ]
        return {"response": random.choice(response_list)}
    

# llm = NakliLLm()


class NakliPromptTemplate:

    def __init__(self, template, input_variables):
        self.template = template
        self.input_variables = input_variables
    
    def format(self, input_dict):
        return self.template.format(**input_dict)
    
# template = NakliPromptTemplate(
#     template="What is the capital of {country}?",
#     input_variables=["country"]
# )

# formatted_prompt = template.format({"country": "India"})

# Use the both class to create a simple application

class NakliLLMChain:

    def __init__(self, llm, prompt):
        self.llm = llm
        self.prompt = prompt
    
    def run(self, input_dict):
        prompt = self.prompt.format(input_dict)
        response = self.llm.predict(prompt)
        return response["response"]

llm = NakliLLm()
template = NakliPromptTemplate(
    template="What is the capital of {country}?",
    input_variables=["country"]
)
chain = NakliLLMChain(llm=llm, prompt=template)
result = chain.run({"country": "India"})
print(result)


# Problem to communicate with NakliLLM is that it has a different method name "predict" and 
# NakliPromptTemplate has "Format" method. 
# To solve this problem we can create a wrapper class for both of them and use the wrapper class in the chain. 
# This is the concept of Runnables in LangChain.
# We will create a wrapper class for NakliLLM and NakliPromptTemplate and use the wrapper class in the chain. 
# This way we can communicate with both of them using a common interface.