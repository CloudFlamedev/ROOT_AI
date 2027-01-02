import os

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import (
    ToolNode,
    tools_condition
)

from langchain_core.messages import HumanMessage

from app.state import ChatState
from app.nodes import chatbot_node, TOOLS, extract_text


DEFAULT_RECURSION_LIMIT = int(os.getenv("GRAPH_RECURSION_LIMIT", "16"))


def build_graph(checkpointer=None):

    # Create graph builder
    workflow = StateGraph(ChatState)

    # ----------------------------------
    # ADD NODES
    # ----------------------------------

    # Main AI agent
    workflow.add_node(
        "chatbot",
        chatbot_node
    )

    # Tool execution node
    workflow.add_node(
        "tools",
        ToolNode(TOOLS)
    )

    # ----------------------------------
    # DEFINE WORKFLOW
    # ----------------------------------

    # Start with chatbot
    workflow.add_edge(
        START,
        "chatbot"
    )

    # Decide whether to call a tool or finish
    workflow.add_conditional_edges(
        "chatbot",
        tools_condition,
        {
            "tools": "tools",
            END: END
        }
    )

    # After tool execution, return to chatbot
    workflow.add_edge(
        "tools",
        "chatbot"
    )

    # ----------------------------------
    # COMPILE GRAPH
    # ----------------------------------

    return workflow.compile(
        checkpointer=checkpointer
    )


# ======================================
# TEST LANGGRAPH AGENT
# ======================================

if __name__ == "__main__":

    chatbot = build_graph()

    # Test a question that requires web search
    result = chatbot.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Search the web for the latest developments "
                        "in Agentic AI and summarize the findings "
                        "with source links."
                    )
                )
            ]
        },
        config={
            "recursion_limit": DEFAULT_RECURSION_LIMIT
        }
    )

    print("\nUSER QUESTION:")
    print("Latest developments in Agentic AI")

    print("\nAGENT RESPONSE:\n")

    messages = result.get("messages", [])

    answer_found = False

    for message in reversed(messages):

        if getattr(message, "type", "") != "ai":
            continue

        if getattr(message, "tool_calls", []):
            continue

        answer = extract_text(message.content)

        if answer:

            print(answer)

            answer_found = True

            break


    if not answer_found:

        print("No final AI response was generated.")

        print("\nLast messages for debugging:")

        for message in messages[-5:]:

            print("\nMessage type:", type(message).__name__)

            print("Content:", repr(message.content))

            print(
                "Tool calls:",
                getattr(message, "tool_calls", [])
            )