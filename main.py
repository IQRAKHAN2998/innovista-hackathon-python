# main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agents import Agent, Runner
import os
from dotenv import load_dotenv, find_dotenv

# Load environment variables
load_dotenv(find_dotenv())
OPEN_AI_KEY = os.getenv("OPENAI_API_KEY")

if not OPEN_AI_KEY:
    raise ValueError("OPENAI_API_KEY not found in environment variables.")

# ------------------------------
# Agent setup
# ------------------------------

# Create individual agents
health_agent = Agent(
    name="Medical Agent",
    instructions="Answer health queries accurately and safely.",
    model="gpt-4"  # Model string, AsyncOpenAI object nahi
)

criminal_agent = Agent(
    name="Criminal Agent",
    instructions="Answer legal or criminal queries safely.",
    model="gpt-4"
)

utility_agent = Agent(
    name="Utility Agent",
    instructions="Assist users with utility queries.",
    model="gpt-4"
)

# Triage agent with handoffs
triage_agent = Agent(
    name="Triage Agent",
    instructions=(
        "You are a helpful assistant. You have access to three specialized agents: "
        "Utility, Criminal, and Medical. Use handoffs when needed."
    ),
    handoffs=[utility_agent, criminal_agent, health_agent],
    model="gpt-4"
)

# ------------------------------
# FastAPI app
# ------------------------------
app = FastAPI(title="Frontline Worker Support AI")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # frontend origin
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Request model
class Query(BaseModel):
    query: str

# API route to run agent
@app.post("/agent")
async def run_agent(query_obj: Query):
    try:
        result = await Runner.run(
            starting_agent=triage_agent,
            input=query_obj.query
        )
        return {"response": result.final_output}
    except Exception as e:
        return {"error": str(e)}

# ------------------------------
# Optional: test runner (CLI)
# ------------------------------
if __name__ == "__main__":
    import asyncio
    test_input = "Mere ghar light nahi aa rahi."
    async def test():
        result = await Runner.run(triage_agent, test_input)
        print(result.final_output)
    asyncio.run(test())
