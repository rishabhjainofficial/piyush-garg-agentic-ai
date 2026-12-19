from dotenv import load_dotenv

load_dotenv()

from mem0 import Memory
import os
import json
import re
import certifi
import neo4j
from neo4j import GraphDatabase
from pydantic import BaseModel
from google import genai
from google.genai import types


gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

config = {
    "version": "v1.1",
    "llm": {
        "provider": "gemini",
        "config": {"api_key": GEMINI_API_KEY, "model": "gemini-3.1-flash-lite"}
    },
    "embedder": {
        "provider": "gemini",
        "config": {
            "api_key": GEMINI_API_KEY,
            "model": "gemini-embedding-2",
            "embedding_dims": 768,
        }
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": "localhost",
            "port": 6333,
            "embedding_model_dims": 768,
        }
    }
}

mem_client = Memory.from_config(config)


class GraphRelation(BaseModel):
    source: str
    relationship: str
    target: str


class GraphExtraction(BaseModel):
    relations: list[GraphRelation]


def create_neo4j_driver():
    """Create a Neo4j driver from env vars, using certifi CAs for neo4j+s URIs."""
    uri = os.getenv("NEO4J_URI") or os.getenv("NEO4J_CONNEWCTION_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")
    if not uri or not username or not password:
        raise ValueError("Missing Neo4j credentials in environment.")

    if uri.startswith("neo4j+s://"):
        return GraphDatabase.driver(
            uri.replace("neo4j+s://", "neo4j://", 1),
            auth=(username, password),
            encrypted=True,
            trusted_certificates=neo4j.TrustCustomCAs(certifi.where()),
        )
    return GraphDatabase.driver(uri, auth=(username, password))


def fetch_graph_relations(driver, user_id: str, limit: int = 50) -> list[str]:
    """Return formatted entity relationships stored for a user in Neo4j."""
    query_cypher = (
        "MATCH (s:Entity {user_id: $user_id})-[r]->(t:Entity {user_id: $user_id}) "
        "RETURN s.name AS source, type(r) AS rel, t.name AS target LIMIT $limit"
    )
    records, _, _ = driver.execute_query(query_cypher, user_id=user_id, limit=limit)
    return [f"{rec['source']} -[{rec['rel']}]-> {rec['target']}" for rec in records]


def save_graph_relations(driver, user_id: str, user_query: str, ai_response: str) -> int:
    """Extract entity relationships with Gemini and upsert them into Neo4j."""
    extraction_prompt = (
        "Extract factual entities and relationships about the user from this conversation turn.\n"
        f"User ({user_id}): {user_query}\n"
        f"Assistant: {ai_response}"
    )
    res = gemini_client.models.generate_content(
        model="gemini-3.1-flash-lite",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=GraphExtraction,
        ),
        contents=extraction_prompt,
    )
    extracted = GraphExtraction.model_validate_json(res.text)
    saved = 0
    for rel in extracted.relations:
        rel_type = re.sub(r"[^A-Z0-9_]", "_", rel.relationship.strip().upper()).strip("_")
        if not rel_type or not rel.source.strip() or not rel.target.strip():
            continue
        cypher = (
            "MERGE (s:Entity {name: $source, user_id: $user_id}) "
            "MERGE (t:Entity {name: $target, user_id: $user_id}) "
            f"MERGE (s)-[:{rel_type}]->(t)"
        )
        driver.execute_query(
            cypher,
            source=rel.source.strip(),
            target=rel.target.strip(),
            user_id=user_id,
        )
        saved += 1
    return saved


neo4j_driver = create_neo4j_driver()

while True:
    user_query = input("> ")

    search_memory = mem_client.search(query=user_query, filters={"user_id": "rishabhjain"})

    memories = [
        f"ID: {mem.get("id")}\n Memory: {mem.get("memory")}\n" 
        for mem in search_memory.get("results")
    ]

    graph_relations = fetch_graph_relations(neo4j_driver, "rishabhjain")

    SYSTEM_PROMPT = f"""
        Here is the context about the user:
        {json.dumps(memories)}
        Graph relationships:
        {json.dumps(graph_relations)}
    """

    response = gemini_client.models.generate_content(
            model="gemini-3.1-flash-lite",
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
            contents=user_query,
        )

    ai_response = response.text

    print("AI: ", ai_response)

    mem_client.add(
        user_id="rishabhjain",
        messages=[
            {"role":"user", "content": user_query},
            {"role":"assistant", "content": ai_response}
        ]
    )
    saved_rels = save_graph_relations(neo4j_driver, "rishabhjain", user_query, ai_response)

    print(f"Memory has been saved... ({saved_rels} graph relations)")