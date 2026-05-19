"""
Project 3 — AI Agent Builder
Step 2: Real Claude calls in the analyst and architect agents.

New concepts introduced:
- ChatAnthropic: connecting to Claude API inside a LangGraph node
- Pydantic structured output: Claude returns a guaranteed schema, not freeform text
- System prompts: giving each agent a specific role and personality
- Different models for different agents (Sonnet for reasoning, Haiku for speed)
- How agents pass structured data to each other via shared state

The code_generator and tester are still stubs — added in 03 and 04.
"""

import os
from typing import TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, START, END

load_dotenv()


# --- Pydantic models: define exactly what each agent must return ---

class AgentRequirements(BaseModel):
    """Structured output from the analyst agent."""
    purpose: str = Field(description="One sentence: what this agent does")
    tools_needed: list[str] = Field(description="List of tools or capabilities the agent needs (e.g. file_reader, web_search, database_query)")
    input_description: str = Field(description="What the user provides as input to the agent")
    output_description: str = Field(description="What the agent produces as its final output")
    key_challenges: list[str] = Field(description="2-3 technical challenges this agent will need to handle")


class AgentArchitecture(BaseModel):
    """Structured output from the architect agent."""
    nodes: list[str] = Field(description="List of LangGraph node names needed (e.g. ['load_file', 'analyze', 'summarize'])")
    state_fields: list[str] = Field(description="Fields needed in the TypedDict state (e.g. ['file_path', 'content', 'summary'])")
    tools: list[str] = Field(description="Python tool functions the agent needs (e.g. ['read_file(path)', 'search_web(query)'])")
    flow_description: str = Field(description="Plain English description of how data flows through the nodes")
    model_recommendations: dict = Field(description="Which Claude model to use for each node: 'sonnet' for reasoning, 'haiku' for fast/cheap tasks")


# --- Shared state ---
class AgentBuilderState(TypedDict):
    user_request: str
    requirements: dict
    architecture: dict
    generated_code: str
    test_result: str
    test_attempts: int
    final_output_path: str
    next_agent: str


# --- Models ---
sonnet = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
haiku = ChatAnthropic(model="claude-haiku-4-5-20251001", temperature=0)

# Structured output versions
analyst_llm = sonnet.with_structured_output(AgentRequirements)
architect_llm = sonnet.with_structured_output(AgentArchitecture)


# --- Supervisor (unchanged from 01) ---
def supervisor(state: AgentBuilderState) -> AgentBuilderState:
    print("\n[SUPERVISOR] Checking state...")

    if not state.get("requirements"):
        print("[SUPERVISOR] -> Routing to analyst")
        return {**state, "next_agent": "analyst"}

    if not state.get("architecture"):
        print("[SUPERVISOR] -> Routing to architect")
        return {**state, "next_agent": "architect"}

    if not state.get("generated_code"):
        print("[SUPERVISOR] -> Routing to code_generator")
        return {**state, "next_agent": "code_generator"}

    if not state.get("test_result"):
        print("[SUPERVISOR] -> Routing to tester")
        return {**state, "next_agent": "tester"}

    if state.get("test_result") == "FAIL" and state.get("test_attempts", 0) < 2:
        print(f"[SUPERVISOR] -> Test failed, routing back to code_generator")
        return {**state, "next_agent": "code_generator"}

    print("[SUPERVISOR] -> All done")
    return {**state, "next_agent": "done"}


# --- Analyst: Claude extracts structured requirements ---
def analyst(state: AgentBuilderState) -> AgentBuilderState:
    print("[ANALYST] Reading user request and extracting requirements...")

    result: AgentRequirements = analyst_llm.invoke([
        {
            "role": "system",
            "content": (
                "You are a senior AI systems analyst. Your job is to read a plain English "
                "description of an AI agent and extract precise technical requirements. "
                "Be specific about tools and challenges — vague answers are not useful."
            )
        },
        {
            "role": "user",
            "content": f"Extract the requirements for this agent:\n\n{state['user_request']}"
        }
    ])

    print(f"[ANALYST] Purpose: {result.purpose}")
    print(f"[ANALYST] Tools needed: {result.tools_needed}")
    print(f"[ANALYST] Key challenges: {result.key_challenges}")

    return {**state, "requirements": result.model_dump()}


# --- Architect: Claude designs the LangGraph structure ---
def architect(state: AgentBuilderState) -> AgentBuilderState:
    print("[ARCHITECT] Designing LangGraph architecture...")

    req = state["requirements"]

    result: AgentArchitecture = architect_llm.invoke([
        {
            "role": "system",
            "content": (
                "You are a senior AI architect specialising in LangGraph multi-agent systems. "
                "Given a set of requirements, design a clean LangGraph agent with the right nodes, "
                "state schema, and tool functions. Keep it practical — every node should have a "
                "clear single responsibility. Use 'haiku' for fast/cheap nodes, 'sonnet' for "
                "reasoning-heavy nodes."
            )
        },
        {
            "role": "user",
            "content": (
                f"Design a LangGraph agent for this use case:\n\n"
                f"Purpose: {req['purpose']}\n"
                f"Tools needed: {req['tools_needed']}\n"
                f"Input: {req['input_description']}\n"
                f"Output: {req['output_description']}\n"
                f"Key challenges: {req['key_challenges']}"
            )
        }
    ])

    print(f"[ARCHITECT] Nodes: {result.nodes}")
    print(f"[ARCHITECT] State fields: {result.state_fields}")
    print(f"[ARCHITECT] Flow: {result.flow_description}")

    return {**state, "architecture": result.model_dump()}


# --- Code generator and tester: still stubs (real versions in 03 and 04) ---
def code_generator(state: AgentBuilderState) -> AgentBuilderState:
    attempts = state.get("test_attempts", 0)
    print(f"[CODE_GENERATOR] (stub) Writing code (attempt {attempts + 1})...")
    generated_code = "# Code generator coming in 03_codegen.py\nprint('placeholder')"
    return {**state, "generated_code": generated_code, "test_attempts": attempts}


def tester(state: AgentBuilderState) -> AgentBuilderState:
    print("[TESTER] (stub) Running code...")
    attempts = state.get("test_attempts", 0) + 1
    print("[TESTER] Result: PASS (stub)")
    return {**state, "test_result": "PASS", "test_attempts": attempts}


# --- Routing ---
def route_from_supervisor(state: AgentBuilderState) -> Literal["analyst", "architect", "code_generator", "tester", "__end__"]:
    next_agent = state.get("next_agent", "done")
    if next_agent == "done":
        return END
    return next_agent


# --- Build graph ---
graph = StateGraph(AgentBuilderState)

graph.add_node("supervisor", supervisor)
graph.add_node("analyst", analyst)
graph.add_node("architect", architect)
graph.add_node("code_generator", code_generator)
graph.add_node("tester", tester)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route_from_supervisor)
graph.add_edge("analyst", "supervisor")
graph.add_edge("architect", "supervisor")
graph.add_edge("code_generator", "supervisor")
graph.add_edge("tester", "supervisor")

app = graph.compile()


# --- Run it ---
if __name__ == "__main__":
    user_request = "Build me an agent that monitors a folder for new CSV files and summarizes their contents"

    print(f"Request: {user_request}\n")

    result = app.invoke({
        "user_request": user_request,
        "requirements": {},
        "architecture": {},
        "generated_code": "",
        "test_result": "",
        "test_attempts": 0,
        "final_output_path": "",
        "next_agent": "",
    })

    print("\n--- FINAL OUTPUT ---")
    print("\nREQUIREMENTS:")
    for k, v in result["requirements"].items():
        print(f"  {k}: {v}")

    print("\nARCHITECTURE:")
    for k, v in result["architecture"].items():
        print(f"  {k}: {v}")
