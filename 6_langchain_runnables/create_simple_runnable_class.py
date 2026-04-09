from abc import ABC, abstractmethod
import random

class Runnable(ABC):

    @abstractmethod
    def invoke(self, input_data):
        pass


class NakliLLm(Runnable):

    def __init__(self):
        print("LLM Created")

    def invoke(self, input_data):
        response_list = [
            "Delhi is the capital of India.",
            "IPL is the most popular cricket league in the world.",
            "AI stands for Artificial Intelligence.",
        ]
        return {"response": random.choice(response_list)}
    
    def predict(self, prompt):
        """This method is not compatible with Runnable interface, but we can still use it internally, but will be depreacated in future."""
        response_list = [
            "Delhi is the capital of India.",
            "IPL is the most popular cricket league in the world.",
            "AI stands for Artificial Intelligence.",
        ]
        return {"response": random.choice(response_list)}
    

class NakliPromptTemplate(Runnable):

    def __init__(self, template, input_variables):
        self.template = template
        self.input_variables = input_variables
        
    def invoke(self, input_data):
        return self.format(input_data)

    def format(self, input_dict):
        """This method is not compatible with Runnable interface, but we can still use it internally, but will be depreacated in future."""
        return self.template.format(**input_dict)
    

class RunnableConnector(Runnable):

    def __init__(self, runnable_list):
        self.runnable_list = runnable_list
    
    def invoke(self, input_data):
        for runnable in self.runnable_list:
            input_data = runnable.invoke(input_data)
        return input_data


llm = NakliLLm()
template = NakliPromptTemplate(
    template="What is the capital of {country}?",
    input_variables=["country"]
)
chain = RunnableConnector(runnable_list=[template, llm])
print(chain.invoke({"country": "India"}))