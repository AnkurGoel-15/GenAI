from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

code = """
import random
import time

# Simple utility function
def greet_user(name: str) -> None:
    print(f"Hello, {name}! Welcome to the demo program.")

# Generate random numbers
def generate_numbers(count: int) -> list:
    numbers = []
    for _ in range(count):
        numbers.append(random.randint(1, 100))
    return numbers

# Calculate average
def calculate_average(numbers: list) -> float:
    if not numbers:
        return 0.0
    return sum(numbers) / len(numbers)

# Main workflow
def main():
    user_name = "Ankur"
    greet_user(user_name)

    print("\nGenerating random numbers...")
    nums = generate_numbers(10)
    print("Numbers:", nums)

    avg = calculate_average(nums)
    print("Average:", avg)

    print("\nSimulating progress:")
    for i in range(5):
        print(f"Step {i+1} completed.")
        time.sleep(0.5)

    print("\nProgram finished successfully!")

# Entry point
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("An error occurred:", e)
        """

# Intialize the splitter with desired parameters
splitter = RecursiveCharacterTextSplitter.from_language(
    chunk_size=300, 
    chunk_overlap=20,
    language=Language.PYTHON
)

# Perform the text splitting
splitted_code = splitter.split_text(code)

print(splitted_code[0])