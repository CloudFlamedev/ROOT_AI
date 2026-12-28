from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage

from app.state import ChatState
from app.nodes import chatbot_node


def build_graph(checkpointer=None):

    # Create graph builder
    workflow = StateGraph(ChatState)

    # Add chatbot node
    workflow.add_node("chatbot", chatbot_node)

    # Define workflow
    workflow.add_edge(START, "chatbot")
    workflow.add_edge("chatbot", END)

    # Compile graph
    return workflow.compile(checkpointer=checkpointer)


if __name__ == "__main__":

    # Build chatbot graph
    chatbot = build_graph()

    # Send test message
    result = chatbot.invoke({
        "messages": [
            HumanMessage(content="Hello! Tell me what you can do.")
        ]
    })

    # Display AI response
    print("\nUser: Hello! Tell me what you can do.")
    print("\nAssistant:", result["messages"][-1].content)