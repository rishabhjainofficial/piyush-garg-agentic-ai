from dotenv import load_dotenv
load_dotenv()

from langgraph.checkpoint.mongodb import MongoDBSaver
from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph,START,END
from langchain_groq import ChatGroq


llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.8)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: State):
    response = llm.invoke(state.get("messages"))
    return {"messages": [response]}

graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)
graph = graph_builder.compile()


def compile_graph_with_checkpointer():
    return graph_builder.compile(checkpointer=checkpointer)

MONGO_URI = "mongodb://admin:admin@localhost:27017/?authSource=admin"
DB_NAME = "lg"
with MongoDBSaver.from_conn_string(MONGO_URI, DB_NAME) as checkpointer:
    graph_with_checkpointer = compile_graph_with_checkpointer()

    config = {"configurable": {"thread_id": "rishabh"}}

    for event in graph_with_checkpointer.stream(
        State({"messages": ["What am i learning?"]}),
        config, 
        stream_mode="values"
    ):
        event["messages"][-1].pretty_print()