from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).with_name(".env"))

import os
import re
import unicodedata
from typing_extensions import TypedDict
from typing import Optional, Literal
from langgraph.graph import StateGraph,START,END
from groq import Groq
from google import genai

client = Groq()
gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

class State(TypedDict):
    user_query: str
    llm_output: Optional[str]
    is_good: Optional[bool]

def sanitize_llm_output(text: str | None) -> str:
    if not text:
        return ""
    # Converts \u202f, \u00a0, fullwidth chars, etc. to standard equivalents
    text = unicodedata.normalize("NFKC", text)
    # Optional: strip invisible zero-width characters
    text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    # Optional: collapse repeated spaces/tabs (preserving newlines)
    text = re.sub(r"[^\S\n]+", " ", text)
    return text.strip()

def chatbot(state:State):
    print("Chatbot Node", state)
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "user", "content": state.get("user_query")}
        ]
    )
    state["llm_output"] = sanitize_llm_output(response.choices[0].message.content)
    return state

def evalute_response(state: State) -> Literal["chatbot_gemini", "endnode"]:
    print("evalute_response Node", state)
    if False:
        return "endnode"
    
    return "chatbot_gemini"

def chatbot_gemini(state:State):
    print("chatbot_gemini Node", state)
    response = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=state.get("user_query"),
    )
    state["llm_output"] = sanitize_llm_output(response.text)
    return state

def endnode(state: State):
    return state

graph_builder = StateGraph(State)

graph_builder.add_node("chatbot",chatbot)
graph_builder.add_node("chatbot_gemini",chatbot_gemini)
graph_builder.add_node("endnode",endnode)

graph_builder.add_edge(START,"chatbot")
graph_builder.add_conditional_edges("chatbot",evalute_response)
graph_builder.add_edge("chatbot_gemini","endnode")
graph_builder.add_edge("endnode",END)

graph = graph_builder.compile()

updated_state = graph.invoke(State({"user_query": "Hey, what is 2 + 2?"}))
print(updated_state)