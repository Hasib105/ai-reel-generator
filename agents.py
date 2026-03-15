"""
agents.py — Advanced Multi-Agent Version

Uses LangGraph's ReAct agent pattern with tool calling.
The "Director Agent" (Gemini) decides what research to do,
what video style to use, and iterates on the script.

This is the premium version — more flexible than the linear pipeline.
"""

import os
import json
from typing import Annotated

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode, tools_condition

from config import settings


# ─────────────────────────────────────────────────────────────
# Tool Definitions
# ─────────────────────────────────────────────────────────────

@tool
def research_topic(query: str) -> str:
    """Search the web for up-to-date facts, trends, and data about a topic.
    Use this before writing any script to ground it in real information."""
    from tavily import TavilyClient
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    results = client.search(query=query, max_results=3, include_answer=True)
    answer = results.get("answer", "")
    snippets = [r["content"][:200] for r in results.get("results", [])[:3]]
    return f"Answer: {answer}\n\nSnippets:\n" + "\n---\n".join(snippets)


@tool
def write_reel_script(
    hook: str,
    script: str,
    caption: str,
    hashtags: list,
    cta: str,
    video_query: str,
) -> str:
    """Save the final reel script components. Call this when the script is ready."""
    output = {
        "hook": hook,
        "script": script,
        "caption": caption,
        "hashtags": hashtags,
        "cta": cta,
        "video_query": video_query,
    }
    return json.dumps(output)


@tool
def critique_script(script: str, hook: str, target_duration: int) -> str:
    """Critique a reel script for virality, clarity, and length.
    Returns feedback and a score out of 10."""
    import google.generativeai as genai
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    model = genai.GenerativeModel(settings.gemini_model)

    prompt = f"""
    Critique this {target_duration}-second reel script.
    
    Hook: {hook}
    Script: {script}
    
    Score it 1-10 on:
    - Hook strength (stops scrolling?)
    - Clarity (easy to understand?)  
    - Virality (would people share?)
    - Pacing (right length?)
    
    Return JSON: {{"score": 8, "feedback": "...", "improvements": ["..."]}}
    """
    resp = model.generate_content(prompt)
    return resp.text


# ─────────────────────────────────────────────────────────────
# Director Agent Graph
# ─────────────────────────────────────────────────────────────

def build_director_agent():
    """
    Build a ReAct agent that:
    1. Researches the topic
    2. Writes a script
    3. Critiques and improves it
    4. Finalizes the output
    """

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.8,
    )

    tools = [research_topic, write_reel_script, critique_script]
    llm_with_tools = llm.bind_tools(tools)

    system_prompt = """You are a viral content director specializing in short-form video reels.

Your workflow for EVERY reel:
1. First, use research_topic to get current facts about the topic
2. Write a draft script mentally  
3. Use critique_script to score it (aim for 8+/10)
4. If score < 8, refine and critique again
5. Use write_reel_script to save the final version

Rules for great reels:
- Hook must create INSTANT curiosity or shock (first 3 seconds decide everything)
- Scripts should feel like a human talking, not a robot
- Use pattern interrupts: "But here's the thing...", "Wait for it..."
- End with urgency: "Before they take this down...", "Share this NOW"
- Hashtags must mix viral (#fyp) with niche (#AIjobs) tags
"""

    def call_model(state: MessagesState):
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(tools))

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()


def run_director_agent(topic: str, style: str = "viral", duration: int = 30) -> dict:
    """Run the director agent and return structured script data."""

    agent = build_director_agent()

    user_message = f"""
    Create a {duration}-second {style} Instagram Reel about: "{topic}"
    
    Follow your workflow: research → draft → critique → finalize.
    Target a critique score of 8+/10 before submitting.
    """

    result = agent.invoke({"messages": [HumanMessage(content=user_message)]})

    # Extract the write_reel_script tool result from messages
    for msg in reversed(result["messages"]):
        if hasattr(msg, "content") and isinstance(msg.content, str):
            try:
                data = json.loads(msg.content)
                if "hook" in data and "script" in data:
                    return data
            except json.JSONDecodeError:
                pass

    # Fallback: return last assistant message
    last = result["messages"][-1]
    return {"raw_output": last.content if hasattr(last, "content") else str(last)}


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    print("🤖 Running Director Agent...")
    result = run_director_agent(
        topic="How AI is replacing graphic designers in 2025",
        style="viral",
        duration=30,
    )
    print(json.dumps(result, indent=2))
