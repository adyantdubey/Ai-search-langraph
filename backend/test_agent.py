"""
Test script to verify the agent works correctly
"""
from agent import create_parts_finder_agent
import os
from dotenv import load_dotenv

load_dotenv()

def test_agent():
    print("🧪 Testing AI Parts Finder Agent...\n")
    
    # Check environment variables
    if not os.getenv("TAVILY_API_KEY") or os.getenv("TAVILY_API_KEY") == "your_tavily_api_key_here":
        print("❌ Error: TAVILY_API_KEY not set in .env file")
        return
    
    print("✅ Environment variables loaded")
    
    # Create agent
    try:
        agent = create_parts_finder_agent()
        print("✅ Agent created successfully")
    except Exception as e:
        print(f"❌ Failed to create agent: {e}")
        return
    
    # Test query
    test_query = "autonomous drone with camera"
    print(f"\n🔍 Testing query: '{test_query}'")
    
    try:
        result = agent.run(test_query)
        
        print("\n📊 Results:")
        print(f"Analysis: {result['analysis']}\n")
        print(f"Found {len(result['parts'])} parts:")
        for i, part in enumerate(result['parts'], 1):
            print(f"\n{i}. {part['name']}")
            print(f"   Price: {part['price']}")
            print(f"   {part['description']}")
        
        print(f"\n💰 Total Cost: {result['total_cost']}")
        print(f"\n🔧 Compatibility: {result['compatibility_notes']}")
        
        print("\n✅ Test completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")

if __name__ == "__main__":
    test_agent()