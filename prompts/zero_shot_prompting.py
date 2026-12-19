from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("GEMINI_BASE_URL")
)

SYSTEM_PROMPT = "You are a coding assistant and you write code in python. If someone ask you anything other than coding, politely decline."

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