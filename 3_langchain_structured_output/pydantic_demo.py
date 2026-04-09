from pydantic import BaseModel
from typing import Optional

class Student(BaseModel):
    name: str = "Ankur"
    age: Optional[int] = None

new_student = {"name": "Ankur", "age": 26}
student = Student(**new_student)
print(student)