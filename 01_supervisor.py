"""
Project 3 — AI Agent Builder (Multi-Agent System)
Step 1: Pure LangGraph supervisor pattern — no LLMs yet.

What this file teaches:
- The SUPERVISOR pattern: one orchestrator that routes work to specialist agents
- How agents share state in LangGraph
- How a supervisor decides which agent to call next
- How the system knows when it's done

The 5 agents in this system:
  supervisor      → reads current state, decides who works next
  analyst         → extracts structured requirements from user input
  architect       → designs the LangGraph agent structure
  code_generator  → writes the Python code
  tester          → runs the code and checks if it works
"""

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END


# --- Shared state: every agent reads from and writes to this ---
class AgentBuilderState(TypedDict):
    user_request: str           # Plain English description of the agent to build
    requirements: dict          # Extracted by analyst: tools needed, purpose, inputs/outputs
    architecture: dict          # Designed by architect: nodes, edges, state schema
    generated_code: str         # Written by code_generator
    test_result: str            # Pass/fail + error message from tester
    test_attempts: int          # How many times we've tried to fix the code
    final_output_path: str      # Where the generated agent was saved
    next_agent: str             # Supervisor sets this to route to the right agent


# --- Supervisor: reads state, decides who goes next ---
def supervisor(state: AgentBuilderState) -> AgentBuilderState:
    print("\n[SUPERVISOR] Checking state...")

    # First run — nothing has been done yet
    if not state.get("requirements"):
        print("[SUPERVISOR] -> Routing to analyst")
        return {**state, "next_agent": "analyst"}

    # Requirements done — need architecture
    if not state.get("architecture"):
        print("[SUPERVISOR] -> Routing to architect")
        return {**state, "next_agent": "architect"}

    # Architecture done — need code
    if not state.get("generated_code"):
        print("[SUPERVISOR] -> Routing to code_generator")
        return {**state, "next_agent": "code_generator"}

    # Code exists — need to test it
    if not state.get("test_result"):
        print("[SUPERVISOR] -> Routing to tester")
        return {**state, "next_agent": "tester"}

    # Test failed — retry up to 2 times
    if state.get("test_result") == "FAIL" and state.get("test_attempts", 0) < 2:
        print(f"[SUPERVISOR] -> Test failed (attempt {state['test_attempts']}), routing back to code_generator")
        return {**state, "next_agent": "code_generator"}

    # All done (pass or max retries reached)
    print("[SUPERVISOR] -> All done")
    return {**state, "next_agent": "done"}


# --- Specialist agents (stubs for now — LLMs added in later files) ---
def analyst(state: AgentBuilderState) -> AgentBuilderState:
    print("[ANALYST] Extracting requirements from user request...")
    # Stub: in 02_requirements.py, Claude will do this
    requirements = {
        "purpose": "placeholder — Claude will extract this",
        "tools_needed": ["placeholder"],
        "input_description": "placeholder",
        "output_description": "placeholder",
    }
    return {**state, "requirements": requirements}


def architect(state: AgentBuilderState) -> AgentBuilderState:
    print("[ARCHITECT] Designing agent architecture...")
    # Stub: in 03_architect.py, Claude will design this
    architecture = {
        "nodes": ["placeholder_node"],
        "state_fields": ["placeholder_field"],
        "tools": [],
        "description": "placeholder — Claude will design this",
    }
    return {**state, "architecture": architecture}


def code_generator(state: AgentBuilderState) -> AgentBuilderState:
    attempts = state.get("test_attempts", 0)
    print(f"[CODE_GENERATOR] Writing code (attempt {attempts + 1})...")
    # Stub: in 04_codegen.py, GPT-4o/Claude will write this
    generated_code = '# placeholder — code generator will write real Python here\nprint("Hello from generated agent")'
    return {**state, "generated_code": generated_code, "test_attempts": attempts}


def tester(state: AgentBuilderState) -> AgentBuilderState:
    print("[TESTER] Running generated code...")
    # Stub: in 05_tester.py, we actually execute the code
    attempts = state.get("test_attempts", 0) + 1
    # Simulate a pass for now
    test_result = "PASS"
    print(f"[TESTER] Result: {test_result}")
    return {**state, "test_result": test_result, "test_attempts": attempts}


# --- Routing function: tells LangGraph where to go after supervisor runs ---
def route_from_supervisor(state: AgentBuilderState) -> Literal["analyst", "architect", "code_generator", "tester", "__end__"]:
    next_agent = state.get("next_agent", "done")
    if next_agent == "done":
        return END
    return next_agent


# --- Build the graph ---
graph = StateGraph(AgentBuilderState)

# Add all nodes
graph.add_node("supervisor", supervisor)
graph.add_node("analyst", analyst)
graph.add_node("architect", architect)
graph.add_node("code_generator", code_generator)
graph.add_node("tester", tester)

# Supervisor is the entry point
graph.add_edge(START, "supervisor")

# After supervisor, route conditionally
graph.add_conditional_edges("supervisor", route_from_supervisor)

# After each specialist, always return to supervisor
graph.add_edge("analyst", "supervisor")
graph.add_edge("architect", "supervisor")
graph.add_edge("code_generator", "supervisor")
graph.add_edge("tester", "supervisor")

app = graph.compile()


# --- Run it ---
if __name__ == "__main__":
    result = app.invoke({
        "user_request": "Build me an agent that monitors a folder for new CSV files and summarizes their contents",
        "requirements": {},
        "architecture": {},
        "generated_code": "",
        "test_result": "",
        "test_attempts": 0,
        "final_output_path": "",
        "next_agent": "",
    })

    print("\n--- FINAL STATE ---")
    print(f"Requirements extracted: {bool(result['requirements'])}")
    print(f"Architecture designed:  {bool(result['architecture'])}")
    print(f"Code generated:         {bool(result['generated_code'])}")
    print(f"Test result:            {result['test_result']}")
