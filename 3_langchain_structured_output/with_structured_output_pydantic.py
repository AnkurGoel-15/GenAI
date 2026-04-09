from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import Literal, Optional
from pydantic import BaseModel, Field

load_dotenv()

model = ChatOpenAI()


class Review(BaseModel):
    key_themes: list[str] = Field(description="Write down all the key themes discussed in the review in a list")
    summary: str = Field(description="A brief summary of the review")
    sentiment: Literal["pos", "neg"] = Field(description="Return sentiment of the review either negative, positive or neutral")
    pros: Optional[list[str]] = Field(description="Write down all the pros inside a list")
    cons: Optional[list[str]] = Field(description="Write down all the cons inside a list")
    name: Optional[str] = Field(default=None, description="Write the name of the review")

structured_model = model.with_structured_output(Review)

result = structured_model.invoke("""The review emphasizes the smartphone’s strong battery life and excellent camera performance, making it a reliable choice for daily use and photography. While the design is sleek and modern, the user interface feels somewhat confusing and occasionally leads to minor software glitches. Overall, the sentiment is positive, with the pros outweighing the cons.""")

print(result)
print(result.summary)
print(result.name)