# ============================================================
# PROGRAM 1: Basic Tool Agent using Gemini + LangChain
# Updated Version
# Run: python main.py
# ============================================================

from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_agent

print("=" * 55)
print("       PROGRAM 1: Basic Tool Agent (Gemini)")
print("=" * 55)

try:
    # STEP 1: Setup Gemini
    print("\n[1] Loading Gemini model...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0
    )
    print("    ✅ Gemini ready!")

    # STEP 2: Give the Agent a Tool
    print("[2] Setting up web search tool...")
    search_tool = DuckDuckGoSearchRun()
    tools = [search_tool]
    print("    ✅ DuckDuckGo search tool ready!")

    # STEP 3: Create Agent
    print("[3] Creating agent...")
    agent = create_agent(model=llm, tools=tools)
    print("    ✅ Agent created!")

    # STEP 4: Ask the Agent a Question
    print("\n" + "=" * 55)
    print("  ASKING THE AGENT A QUESTION...")
    print("=" * 55)

    question = "What is LangChain and what are its main features?"

    print(f"\n❓ Question: {question}\n")
    print("-" * 55)
    print("🤔 Agent is thinking and searching...\n")

    # Run the agent
    result = agent.invoke({"messages": [("user", question)]})

    print("\n📋 AGENT STEPS:")
    print("-" * 55)

    for msg in result["messages"]:
        msg_type = type(msg).__name__

        if msg_type == "HumanMessage":
            print(f"👤 You: {msg.content}")

        elif msg_type == "AIMessage":
            if msg.content:
                print(f"\n🤖 Agent: {msg.content}")

            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"\n🔧 Using tool: {tc['name']}")
                    print(f"   Input: {tc['args']}")

        elif msg_type == "ToolMessage":
            preview = msg.content[:200] + "..." if len(msg.content) > 200 else msg.content
            print(f"\n🔍 Search Result: {preview}")

    print("\n" + "=" * 55)
    print("  FINAL ANSWER:")
    print("=" * 55)
    final = result["messages"][-1].content
    print(final)
    print("\n✅ Program 1 Complete!")

except Exception as e:
    print("\n❌ Program failed!")
    print("Reason:", str(e))

    if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
        print("\n⚠️ Gemini API quota exceeded.")
        print("Try again later or create a new API key.")
    elif "NOT_FOUND" in str(e) or "404" in str(e):
        print("\n⚠️ Model name issue.")
        print("Try another Gemini model or update package versions.")
    else:
        print("\n⚠️ Some other error occurred. Check installation and API key.")