from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agents import Agent, Runner
from dotenv import load_dotenv, find_dotenv
import os
import asyncio

# Load environment variables
load_dotenv(find_dotenv())
OPEN_AI_KEY = os.getenv("OPENAI_API_KEY")
if not OPEN_AI_KEY:
    raise ValueError("OPENAI_API_KEY not found")

# Define request body
class Query(BaseModel):
    text: str

# Initialize FastAPI
app = FastAPI()

# Allow frontend to access backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helper to create agents
def create_agent(name: str, description: str) -> Agent:
    return Agent(
        name=name,
        instructions=f"You are a {name}. {description}"
    )

# Agents
health_agent = create_agent("Medical Agent", "Answer health-related queries safely.")
criminal_agent = create_agent("Criminal Agent", "Answer legal/criminal queries safely.")
utility_agent = create_agent("Utility Agent", "Assist users with general queries.")

triage_agent = Agent(
    name="Triage Agent",
    instructions=(
        "You are a helpful assistant. You have access to three specialized agents: "
        "Utility, Criminal, and Medical. Use handoffs when needed to solve every query effectively."
    ),
    handoffs=[utility_agent, criminal_agent, health_agent],
)

# API endpoint
@app.post("/query")
async def query_agent(query: Query):
    try:
        result = await Runner.run(
            starting_agent=triage_agent,
            input=query.text
        )
        return {"response": result.final_output}
    except Exception as e:
        return {"error": str(e)}
