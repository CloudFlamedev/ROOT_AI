from langchain_core.messages import SystemMessage

from app.llm.llm import get_llm
from app.prompts import SYSTEM_PROMPT
from app.state import ChatState


def chatbot_node(state: ChatState):

    # Get the Groq LLM
    llm = get_llm()

    # Add system instructions to conversation
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"]
    ]

    # Generate AI response
    response = llm.invoke(messages)

    # Return the new AI message
    return {
        "messages": [response]
    }