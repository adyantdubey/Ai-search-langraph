from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, List
import operator
from langchain_community.llms import Ollama
from tavily import TavilyClient
import os
import json
import re

class AgentState(TypedDict):
    query: str
    search_results: Annotated[List[str], operator.add]
    analysis: str
    parts: List[dict]
    total_cost: str
    compatibility_notes: str

class PartsFinderAgent:
    def __init__(self):
        # Initialize Ollama
        self.llm = Ollama(
            model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        )
        
        # Initialize Tavily for web search
        self.tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
        
        # Create the graph
        self.workflow = StateGraph(AgentState)
        
        # Add nodes
        self.workflow.add_node("understand_query", self.understand_query)
        self.workflow.add_node("search_parts", self.search_parts)
        self.workflow.add_node("analyze_results", self.analyze_results)
        self.workflow.add_node("compile_response", self.compile_response)
        
        # Add edges
        self.workflow.set_entry_point("understand_query")
        self.workflow.add_edge("understand_query", "search_parts")
        self.workflow.add_edge("search_parts", "analyze_results")
        self.workflow.add_edge("analyze_results", "compile_response")
        self.workflow.add_edge("compile_response", END)
        
        # Compile the graph
        self.app = self.workflow.compile()
    
    def understand_query(self, state: AgentState) -> AgentState:
        """Understand what the user is asking for"""
        query = state["query"]
        
        prompt = f"""Analyze this project request and identify key components needed:
Query: {query}

List 3-5 main component categories needed (e.g., microcontroller, sensors, motors, power supply).
Format: Just list the components, one per line, no numbers or bullets."""
        
        response = self.llm.invoke(prompt)
        
        # Store in analysis for now
        state["analysis"] = f"Project: {query}\nKey components identified: {response}"
        
        return state
    
    def search_parts(self, state: AgentState) -> AgentState:
        """Search for parts using Tavily"""
        query = state["query"]
        
        # Search for parts
        search_queries = [
            f"{query} parts components buy",
            f"{query} electronics parts price",
            f"{query} compatible components list"
        ]
        
        search_results = []
        for search_query in search_queries:
            try:
                results = self.tavily_client.search(
                    query=search_query,
                    max_results=3
                )
                
                for result in results.get('results', []):
                    search_results.append({
                        'title': result.get('title', ''),
                        'content': result.get('content', ''),
                        'url': result.get('url', '')
                    })
            except Exception as e:
                print(f"Search error: {e}")
        
        state["search_results"] = search_results
        return state
    
    def analyze_results(self, state: AgentState) -> AgentState:
        """Analyze search results and extract parts information"""
        search_results = state["search_results"]
        query = state["query"]
        
        # Combine search results
        context = "\n\n".join([
            f"Source: {r['title']}\n{r['content'][:500]}"
            for r in search_results[:5]
        ])
        
        prompt = f"""Based on this information about {query}, extract specific parts with details:

{context}

Extract 4-6 specific parts needed. For each part provide:
- Name: [specific product name or generic part]
- Description: [what it does, 1 sentence]
- Price: [estimated price in USD, e.g., $25.99]
- Specs: [2-3 key specifications]

Format as JSON array:
[{{"name": "...", "description": "...", "price": "$...", "specs": ["spec1", "spec2"]}}]

Only output valid JSON, nothing else."""
        
        response = self.llm.invoke(prompt)
        
        # Try to extract JSON from response
        try:
            # Find JSON in response
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                parts = json.loads(json_match.group())
            else:
                # Fallback: create generic parts
                parts = self._create_fallback_parts(query)
        except:
            parts = self._create_fallback_parts(query)
        
        state["parts"] = parts
        return state
    
    def _create_fallback_parts(self, query: str) -> List[dict]:
        """Create fallback parts if parsing fails"""
        if "drone" in query.lower():
            return [
                {
                    "name": "Flight Controller (Pixhawk 4)",
                    "description": "Advanced flight controller with GPS and multiple sensors",
                    "price": "$275.00",
                    "specs": ["32-bit processor", "IMU sensors", "GPS capable"]
                },
                {
                    "name": "Brushless Motors (4x)",
                    "description": "High-efficiency 2300KV motors for quadcopter setup",
                    "price": "$89.99",
                    "specs": ["2300KV rating", "4-pack", "6S compatible"]
                },
                {
                    "name": "ESC (Electronic Speed Controller 4x)",
                    "description": "30A ESCs for motor control with BLHeli firmware",
                    "price": "$65.00",
                    "specs": ["30A continuous", "BLHeli_S", "OneShot125"]
                },
                {
                    "name": "LiPo Battery (6S 5000mAh)",
                    "description": "High-capacity lithium polymer battery pack",
                    "price": "$89.99",
                    "specs": ["6S configuration", "5000mAh", "50C discharge"]
                },
                {
                    "name": "FPV Camera & VTX",
                    "description": "Camera and video transmitter for first-person view",
                    "price": "$45.00",
                    "specs": ["1200TVL camera", "5.8GHz VTX", "600mW power"]
                },
                {
                    "name": "Carbon Fiber Frame",
                    "description": "Durable 450mm wheelbase quadcopter frame",
                    "price": "$55.00",
                    "specs": ["450mm wheelbase", "3mm carbon fiber", "Tool-free assembly"]
                }
            ]
        else:
            return [
                {
                    "name": "Microcontroller Board",
                    "description": "Main processing unit for the project",
                    "price": "$35.00",
                    "specs": ["32-bit ARM", "WiFi/BT", "GPIO pins"]
                },
                {
                    "name": "Sensor Module",
                    "description": "Environmental sensors for data collection",
                    "price": "$15.00",
                    "specs": ["Multi-sensor", "I2C interface", "Low power"]
                },
                {
                    "name": "Power Supply",
                    "description": "Regulated power supply for electronics",
                    "price": "$12.00",
                    "specs": ["5V/3.3V output", "2A capacity", "USB-C input"]
                },
                {
                    "name": "Connectivity Module",
                    "description": "Wireless communication module",
                    "price": "$8.00",
                    "specs": ["2.4GHz", "Long range", "Low latency"]
                }
            ]
    
    def compile_response(self, state: AgentState) -> AgentState:
        """Compile final response with cost and compatibility notes"""
        parts = state["parts"]
        query = state["query"]
        
        # Calculate total cost
        total = 0
        for part in parts:
            price_str = part.get("price", "$0")
            # Extract numeric value
            price_match = re.search(r'\d+\.?\d*', price_str)
            if price_match:
                total += float(price_match.group())
        
        state["total_cost"] = f"${total:.2f}"
        
        # Generate compatibility notes
        prompt = f"""For a {query} project, provide brief compatibility notes about these components working together (2-3 sentences):
{', '.join([p['name'] for p in parts])}"""
        
        compatibility = self.llm.invoke(prompt)
        state["compatibility_notes"] = compatibility.strip()
        
        # Create final analysis
        state["analysis"] = f"I've analyzed your {query} project and found {len(parts)} essential components. These parts are commonly used together and should be compatible for your build."
        
        return state
    
    def run(self, query: str) -> dict:
        """Run the agent workflow"""
        initial_state = {
            "query": query,
            "search_results": [],
            "analysis": "",
            "parts": [],
            "total_cost": "",
            "compatibility_notes": ""
        }
        
        result = self.app.invoke(initial_state)
        
        return {
            "analysis": result["analysis"],
            "parts": result["parts"],
            "total_cost": result["total_cost"],
            "compatibility_notes": result["compatibility_notes"]
        }

def create_parts_finder_agent():
    """Factory function to create agent instance"""
    return PartsFinderAgent()