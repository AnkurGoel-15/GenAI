from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI()

json_schema  = {
    "title": "student",
    "description": "schema bou students",
    "type": "object",
    "properties": {
        "name": "string",
        "age": "integer"
    },
    "required":["name"]
}

structured_model = model.with_structured_output(json_schema)

result = structured_model.invoke("""The review emphasizes the smartphone’s strong battery life and excellent camera performance, making it a reliable choice for daily use and photography. While the design is sleek and modern, the user interface feels somewhat confusing and occasionally leads to minor software glitches. Overall, the sentiment is positive, with the pros outweighing the cons.""")

print(result)
print(result.summary)
print(result.name)
