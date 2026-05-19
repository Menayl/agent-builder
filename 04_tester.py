"""
Project 3 — AI Agent Builder
Step 4: Real tester — actually executes the generated code and feeds errors back.

New concepts introduced:
- subprocess: running Python code from inside Python (sandboxed execution)
- Feedback loop: tester sends error back to supervisor -> supervisor re-routes to code_generator
- Error context in prompts: code_generator reads the previous error and fixes it
- The full pipeline is now complete: analyst -> architect -> codegen -> test -> (fix loop) -> done
"""

import os
import re
import subprocess
import sys
from typing import TypedDict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()


# --- Pydantic models ---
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


def extract_code(text: str) -> str:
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

    if state.get("test_result", "").startswith("FAIL") and state.get("test_attempts", 0) < 2:
        print(f"[SUPERVISOR] -> Test failed (attempt {state['test_attempts']}), routing back to code_generator")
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
            "Design a clean, practical agent. Every node has a single responsibility."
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


# --- Code Generator ---
def code_generator(state: AgentBuilderState) -> AgentBuilderState:
    attempts = state.get("test_attempts", 0)
    print(f"[CODE_GENERATOR] Writing Python code (attempt {attempts + 1})...")

    req = state["requirements"]
    arch = state["architecture"]

    retry_context = ""
    if attempts > 0 and state.get("test_result", "").startswith("FAIL"):
        error_msg = state["test_result"].replace("FAIL: ", "")
        retry_context = (
            f"\n\nPREVIOUS ATTEMPT FAILED WITH THIS ERROR:\n{error_msg}\n\n"
            f"Fix the error. Rewrite the complete file from scratch."
        )

    prompt = f"""Write a complete, runnable Python script for this AI agent.

AGENT PURPOSE: {req['purpose']}
INPUT: {req['input_description']}
OUTPUT: {req['output_description']}
NODES: {arch['nodes']}
STATE FIELDS: {arch['state_fields']}
TOOLS: {arch['tools']}
FLOW: {arch['flow_description']}
MODEL RECOMMENDATIONS: {arch['model_recommendations']}

STRICT RULES:
- Use langgraph (StateGraph, START, END) and langchain_anthropic (ChatAnthropic)
- Load ANTHROPIC_API_KEY from environment using os.getenv (dotenv already loaded by caller)
- Mock ALL external I/O: file watchers, databases, web calls — use fake data and print statements
- Include TypedDict state with all fields
- Include a __main__ block with a realistic example that completes in under 10 seconds
- No infinite loops in __main__ — the mock watcher should return 1-2 fake files then stop
- Only use these packages: langgraph, langchain-anthropic, python-dotenv (already installed)
- Do not use: pandas, numpy, requests, or any package not in the list above{retry_context}

Return ONLY the Python code."""

    response = haiku.invoke([
        SystemMessage(content=(
            "You are an expert Python developer specialising in LangGraph agents. "
            "Write clean, complete, immediately runnable Python. "
            "Mock all external dependencies. No infinite loops in main."
        )),
        HumanMessage(content=prompt)
    ])

    code = extract_code(response.content)

    output_dir = os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "generated_agent.py")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(code)

    print(f"[CODE_GENERATOR] Saved {len(code.splitlines())} lines to {output_path}")

    return {**state, "generated_code": code, "test_attempts": attempts, "final_output_path": output_path}


# --- Tester: actually runs the generated code ---
def tester(state: AgentBuilderState) -> AgentBuilderState:
    attempts = state.get("test_attempts", 0) + 1
    output_path = state.get("final_output_path", "")

    print(f"[TESTER] Running generated code: {output_path}")

    try:
        proc = subprocess.run(
            [sys.executable, output_path],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "ANTHROPIC_API_KEY": os.getenv("ANTHROPIC_API_KEY", "")}
        )

        if proc.returncode == 0:
            print("[TESTER] PASS - code ran successfully")
            print("[TESTER] Output preview:")
            for line in proc.stdout.splitlines()[:8]:
                print(f"  {line}")
            return {**state, "test_result": "PASS", "test_attempts": attempts}
        else:
            error = proc.stderr.strip()[-800:]  # last 800 chars of error
            print(f"[TESTER] FAIL - exit code {proc.returncode}")
            print(f"[TESTER] Error: {error[:200]}...")
            return {**state, "test_result": f"FAIL: {error}", "test_attempts": attempts}

    except subprocess.TimeoutExpired:
        msg = "FAIL: Script timed out after 30 seconds — likely an infinite loop in __main__"
        print(f"[TESTER] {msg}")
        return {**state, "test_result": msg, "test_attempts": attempts}

    except Exception as e:
        msg = f"FAIL: Could not run script — {str(e)}"
        print(f"[TESTER] {msg}")
        return {**state, "test_result": msg, "test_attempts": attempts}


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

    print(f"Request: {user_request}")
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
    status = "PASSED" if result["test_result"] == "PASS" else "FAILED after 2 attempts"
    print(f"RESULT: {status}")
    print(f"Attempts: {result['test_attempts']}")
    print(f"Output: {result['final_output_path']}")
    print(f"Lines: {len(result['generated_code'].splitlines())}")
