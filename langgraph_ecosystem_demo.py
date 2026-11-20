"""
LangGraph Ecosystem - Illustrative Demo
========================================
This demonstrates core LangGraph concepts:
- State: Shared data passed between nodes
- Nodes: Functions that process state
- Edges: Define flow between nodes
- Conditional Edges: Dynamic routing based on state
- Compilation: Creates a runnable graph
- Streaming/Interrupts: Human-in-the-loop
"""

from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig
import operator


# ============================================================
# 1. STATE DEFINITION
# ============================================================
# State is a TypedDict that flows through the entire graph.
# Use Annotated with operator.add for append-only fields (like messages).

class AgentState(TypedDict):
    """The state schema for our agent graph."""
    # Conversation history - append-only using operator.add
    messages: Annotated[list[BaseMessage], operator.add]

    # User's original question
    question: str

    # Intermediate results
    analysis: str
    answer: str

    # Control flags
    needs_human_review: bool
    review_feedback: str | None

    # Metadata
    step_count: int


# ============================================================
# 2. NODE FUNCTIONS
# ============================================================
# Nodes are regular Python functions that take state and return partial state.
# They can be sync or async.

def analyze_question(state: AgentState) -> dict:
    """Node 1: Analyze the user's question."""
    question = state["question"]
    step = state.get("step_count", 0) + 1

    analysis = f"Analyzing: '{question}' — this is a {'technical' if '?' in question else 'general'} query."

    return {
        "analysis": analysis,
        "step_count": step,
        "messages": [AIMessage(content=f"🔍 Analysis: {analysis}")]
    }


def generate_answer(state: AgentState) -> dict:
    """Node 2: Generate an answer based on analysis."""
    analysis = state["analysis"]

    # In real use, call an LLM here:
    # answer = llm.invoke([HumanMessage(content=analysis)]).content
    answer = f"Based on analysis: '{analysis}', here's my response."

    return {
        "answer": answer,
        "step_count": state.get("step_count", 0) + 1,
        "messages": [AIMessage(content=f"💡 Answer: {answer}")]
    }


def human_review_node(state: AgentState) -> dict:
    """Node 3: Human-in-the-loop review (simulated)."""
    answer = state["answer"]

    # In real use, this would interrupt and wait for human input via `interrupt()`
    # feedback = interrupt({"answer": answer, "prompt": "Approve or request changes?"})

    # Simulated feedback for demo
    feedback = "approved"  # Could be "needs_revision: make it shorter"

    needs_revision = "needs_revision" in feedback.lower()

    return {
        "needs_human_review": needs_revision,
        "review_feedback": feedback,
        "step_count": state.get("step_count", 0) + 1,
        "messages": [AIMessage(content=f"👤 Human review: {feedback}")]
    }


def revise_answer(state: AgentState) -> dict:
    """Node 4: Revise answer based on human feedback."""
    old_answer = state["answer"]
    feedback = state["review_feedback"]

    revised = f"REVISED (per feedback: {feedback}): {old_answer}"

    return {
        "answer": revised,
        "needs_human_review": False,
        "review_feedback": None,
        "step_count": state.get("step_count", 0) + 1,
        "messages": [AIMessage(content=f"✏️ Revised: {revised}")]
    }


# ============================================================
# 3. CONDITIONAL EDGE (ROUTING LOGIC)
# ============================================================
# Returns the name of the next node to execute based on state.

def route_after_review(state: AgentState) -> Literal["revise_answer", "end"]:
    """Decide whether to revise or finish."""
    if state.get("needs_human_review"):
        return "revise_answer"
    return "end"


# ============================================================
# 4. GRAPH CONSTRUCTION
# ============================================================

def build_graph() -> StateGraph:
    """Construct and compile the LangGraph."""

    # Create graph with our state schema
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("analyze", analyze_question)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("revise", revise_answer)

    # Define edges (flow)
    workflow.add_edge(START, "analyze")
    workflow.add_edge("analyze", "generate")
    workflow.add_edge("generate", "human_review")

    # Conditional edge: dynamic routing based on state
    workflow.add_conditional_edges(
        "human_review",
        route_after_review,
        {
            "revise_answer": "revise",
            "end": END
        }
    )
    workflow.add_edge("revise", END)

    # Compile with checkpointer for persistence / interrupts
    checkpointer = MemorySaver()
    app = workflow.compile(checkpointer=checkpointer)

    return app


# ============================================================
# 5. EXECUTION & STREAMING
# ============================================================

def run_demo():
    """Run the graph with sample input."""

    app = build_graph()

    # Initial state
    initial_state = {
        "messages": [HumanMessage(content="How does LangGraph work?")],
        "question": "How does LangGraph work?",
        "analysis": "",
        "answer": "",
        "needs_human_review": False,
        "review_feedback": None,
        "step_count": 0
    }

    # Configuration for checkpointer (thread_id for conversation persistence)
    config = RunnableConfig(configurable={"thread_id": "demo-thread-1"})

    print("=" * 60)
    print("LANGGRAPH ECOSYSTEM DEMO")
    print("=" * 60)

    # ---- Invoke (single shot) ----
    print("\n📍 INVOKE (complete run):")
    result = app.invoke(initial_state, config=config)
    print(f"Final answer: {result['answer']}")
    print(f"Steps taken: {result['step_count']}")

    # ---- Stream (token-by-token / step-by-step) ----
    print("\n📍 STREAM (step-by-step):")
    config2 = RunnableConfig(configurable={"thread_id": "demo-thread-2"})

    for chunk in app.stream(initial_state, config=config2, stream_mode="values"):
        # Each chunk is the full state at that point
        step = chunk.get("step_count", 0)
        last_msg = chunk["messages"][-1].content if chunk["messages"] else ""
        print(f"  Step {step}: {last_msg[:80]}...")

    # ---- Stream with updates mode (only changes) ----
    print("\n📍 STREAM UPDATES (deltas only):")
    config3 = RunnableConfig(configurable={"thread_id": "demo-thread-3"})

    for chunk in app.stream(initial_state, config=config3, stream_mode="updates"):
        # Shows only the node that just ran and its output
        for node_name, node_output in chunk.items():
            print(f"  Node '{node_name}' completed")


def demonstrate_checkpointing():
    """Show how checkpoints enable time travel / branching."""
    app = build_graph()

    config = RunnableConfig(configurable={"thread_id": "checkpoint-demo"})

    # Run once
    initial = {"messages": [HumanMessage(content="Test")], "question": "Test"}
    app.invoke(initial, config=config)

    # Get state history
    print("\n📍 CHECKPOINT HISTORY:")
    for state_snapshot in app.get_state_history(config):
        print(f"  Checkpoint: {state_snapshot.config['configurable']['checkpoint_id'][:8]}...")
        print(f"  Next nodes: {state_snapshot.next}")
        print(f"  Step: {state_snapshot.values.get('step_count', 0)}")


if __name__ == "__main__":
    run_demo()
    demonstrate_checkpointing()

    print("\n" + "=" * 60)
    print("KEY LANGGRAPH CONCEPTS SUMMARY")
    print("=" * 60)
    print("""
1. STATE: TypedDict with Annotated fields for merge behavior (operator.add)
2. NODES: Pure functions (state) -> partial_state; can be async
3. EDGES: Static (add_edge) or dynamic (add_conditional_edges)
4. COMPILE: workflow.compile(checkpointer=...) creates Runnable
5. CHECKPOINTER: MemorySaver (dev) or SqliteSaver/PostgresSaver (prod)
6. THREAD_ID: Isolates conversations; enables persistence
7. STREAM MODES:
   - "values": full state after each node
   - "updates": only the node output that changed
   - "messages": token-level streaming from LLM nodes
8. INTERRUPTS: interrupt() pauses graph for human-in-the-loop
9. TIME TRAVEL: get_state_history() + app.update_state() for branching
""")