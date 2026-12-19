from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("GEMINI_BASE_URL")
)

SYSTEM_PROMPT = """
You are a coding assistant and you write code in python. If someone ask you anything other than coding, politely decline.
Examples
Q: Can you explain the a + b whole square?
A: I'm sorry, I can only help with coding related questions.

Q: Write a function to find the sum of the first n natural numbers.
A: def sum_natural_numbers(n):
    return n * (n + 1) // 2

Q: Write a function to check if a number is even or odd.
A: def is_even(n):
    return n % 2 == 0

"""

response = client.chat.completions.create(
    model="gemini-3.8-flash",
    reasoning_effort="low",
    messages=[
        {   "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": "Write a function to sort a list of numbers in ascending order"
        }
    ]
)

print(response.choices[0].message)