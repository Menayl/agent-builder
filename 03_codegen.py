"""
Project 3 — AI Agent Builder
Step 3: Code generator — Claude Haiku writes the actual Python agent.

New concepts introduced:
- Using a fast/cheap model (Haiku) for code generation vs Sonnet for reasoning
- Freeform text output (no Pydantic) — we want raw Python, not JSON
- Extracting code from markdown code blocks (Claude wraps code in ```python ... ```)
- Saving generated files to disk
- Passing rich context (requirements + architecture) to guide code generation
"""

import os
import re
from typing import TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()


# --- Pydantic models (same as 02) ---
class AgentRequirements(BaseModel):
    purpose: str = Field(description="One sentence: what this agent does")
    tools_needed: list[str] = Field(description="List of tools or capabilities the agent needs")
    input_description: str = Field(description="What the user provides as input to the agent")
    output_description: str = Field(description="What the agent produces as its final output")
    key_challenges: list[str] = Field(description="2-3 technical challenges this agent will need to handle")


class AgentArchitecture(BaseModel):
    nodes: list[str] = Field(description="List of LangGraph node names needed")
    state_fields: list[str] = Field(description="Fields needed in the TypedDict state")
    tools: list[str] = Field(description="Python tool functions the agent needs")
    flow_description: str = Field(description="Plain English description of how data flows through the nodes")
    model_recommendations: dict = Field(description="Which Claude model to use for each node")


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

analyst_llm = sonnet.with_structured_output(AgentRequirements)
architect_llm = sonnet.with_structured_output(AgentArchitecture)


# --- Helper: strip markdown code fences from Claude's response ---
def extract_code(text: str) -> str:
    # Claude often wraps code in ```python ... ``` — strip those
    match = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


# --- Supervisor ---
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


# --- Analyst ---
def analyst(state: AgentBuilderState) -> AgentBuilderState:
    print("[ANALYST] Extracting requirements...")

    result: AgentRequirements = analyst_llm.invoke([
        SystemMessage(content=(
            "You are a senior AI systems analyst. Read the plain English description "
            "of an AI agent and extract precise technical requirements. Be specific."
        )),
        HumanMessage(content=f"Extract requirements for:\n\n{state['user_request']}")
    ])

    print(f"[ANALYST] Purpose: {result.purpose}")
    return {**state, "requirements": result.model_dump()}


# --- Architect ---
def architect(state: AgentBuilderState) -> AgentBuilderState:
    print("[ARCHITECT] Designing architecture...")

    req = state["requirements"]
    result: AgentArchitecture = architect_llm.invoke([
        SystemMessage(content=(
            "You are a senior AI architect specialising in LangGraph. "
            "Design a clean, practical agent. Every node has a single responsibility. "
            "Use 'haiku' for fast/cheap nodes, 'sonnet' for reasoning-heavy nodes."
        )),
        HumanMessage(content=(
            f"Design a LangGraph agent for:\n\n"
            f"Purpose: {req['purpose']}\n"
            f"Tools: {req['tools_needed']}\n"
            f"Input: {req['input_description']}\n"
            f"Output: {req['output_description']}\n"
            f"Challenges: {req['key_challenges']}"
        ))
    ])

    print(f"[ARCHITECT] Nodes: {result.nodes}")
    return {**state, "architecture": result.model_dump()}


# --- Code Generator: Haiku writes the full Python agent ---
def code_generator(state: AgentBuilderState) -> AgentBuilderState:
    attempts = state.get("test_attempts", 0)
    print(f"[CODE_GENERATOR] Writing Python code (attempt {attempts + 1})...")

    req = state["requirements"]
    arch = state["architecture"]

    # If this is a retry, include the previous error in the prompt
    retry_context = ""
    if attempts > 0 and state.get("test_result"):
        retry_context = f"\n\nPREVIOUS ATTEMPT FAILED WITH THIS ERROR:\n{state['test_result']}\n\nFix the error and rewrite the complete file."

    prompt = f"""Write a complete, runnable Python script for this AI agent.

AGENT PURPOSE:
{req['purpose']}

INPUT: {req['input_description']}
OUTPUT: {req['output_description']}

LANGGRAPH NODES TO IMPLEMENT:
{arch['nodes']}

STATE FIELDS (TypedDict):
{arch['state_fields']}

TOOL FUNCTIONS TO IMPLEMENT:
{arch['tools']}

HOW DATA FLOWS:
{arch['flow_description']}

MODEL RECOMMENDATIONS PER NODE:
{arch['model_recommendations']}

REQUIREMENTS:
- Use langgraph (StateGraph, START, END) and langchain_anthropic (ChatAnthropic)
- Load ANTHROPIC_API_KEY from .env using python-dotenv
- For any external tools (file watching, web requests, databases): implement realistic mock versions that simulate the behavior with print statements and fake data
- Include a TypedDict state class with all required fields
- Include a runnable __main__ block with a realistic example
- Add brief comments explaining what each node does
- The script must run without any external dependencies beyond: langgraph, langchain-anthropic, python-dotenv
- Do NOT use real file system watchers or network calls — mock them
{retry_context}

Return ONLY the Python code, no explanation."""

    response = haiku.invoke([
        SystemMessage(content=(
            "You are an expert Python developer specialising in LangGraph agents. "
            "Write clean, complete, immediately runnable Python code. "
            "Always mock external dependencies. Never leave placeholder comments."
        )),
        HumanMessage(content=prompt)
    ])

    code = extract_code(response.content)

    # Save to output folder
    output_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "generated_agent.py")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(code)

    print(f"[CODE_GENERATOR] Code written to {output_path} ({len(code.splitlines())} lines)")

    return {**state, "generated_code": code, "test_attempts": attempts, "final_output_path": output_path}


# --- Tester: still a stub — real version in 04_tester.py ---
def tester(state: AgentBuilderState) -> AgentBuilderState:
    print("[TESTER] (stub) Skipping execution test for now...")
    attempts = state.get("test_attempts", 0) + 1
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
    print("=" * 60)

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

    print("\n" + "=" * 60)
    print("DONE")
    print(f"Generated agent saved to: {result['final_output_path']}")
    print(f"Lines of code: {len(result['generated_code'].splitlines())}")
    print("\nFirst 20 lines of generated code:")
    print("-" * 40)
    for line in result["generated_code"].splitlines()[:20]:
        print(line)
