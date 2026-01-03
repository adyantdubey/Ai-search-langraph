from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import json
from agent import create_parts_finder_agent
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="AI Parts Finder Agent")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str

class PartInfo(BaseModel):
    name: str
    description: str
    price: str
    specs: Optional[List[str]] = None

class PartsResponse(BaseModel):
    analysis: str
    parts: List[PartInfo]
    total_cost: Optional[str] = None
    compatibility_notes: Optional[str] = None

@app.get("/")
async def root():
    return {
        "message": "AI Parts Finder Agent API",
        "status": "running",
        "endpoints": {
            "find_parts": "/api/find-parts",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/api/find-parts", response_model=PartsResponse)
async def find_parts(request: QueryRequest):
    try:
        # Verify Tavily API key
        if not os.getenv("TAVILY_API_KEY") or os.getenv("TAVILY_API_KEY") == "your_tavily_api_key_here":
            raise HTTPException(
                status_code=500,
                detail="Tavily API key not configured. Please set TAVILY_API_KEY in .env file"
            )
        
        # Create and run the agent
        agent = create_parts_finder_agent()
        result = agent.run(request.query)
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)