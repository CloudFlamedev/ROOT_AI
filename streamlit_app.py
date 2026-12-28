import streamlit as st

from langchain_core.messages import HumanMessage

from app.memory.checkpointer import create_chatbot_resources

from app.services.chat_service import (
    get_or_create_user,
    create_conversation,
    list_conversations,
    get_messages,
    save_message,
    update_conversation_title
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Personal AI Chatbot",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# 2. LOAD CHATBOT RESOURCES
# ==========================================

@st.cache_resource
def load_chatbot():
    return create_chatbot_resources()


try:
    pool, checkpointer, chatbot = load_chatbot()

except Exception as error:
    st.error(f"Chatbot initialization failed: {error}")
    st.stop()


# ==========================================
# 3. INITIALIZE SESSION STATE
# ==========================================

if "user_id" not in st.session_state:

    try:
        st.session_state.user_id = get_or_create_user()

    except Exception as error:
        st.error(f"Failed to load user: {error}")
        st.stop()


if "conversations" not in st.session_state:

    try:
        st.session_state.conversations = list_conversations(
            st.session_state.user_id
        )

    except Exception as error:
        st.error(f"Failed to load conversations: {error}")
        st.stop()


if "messages_by_conversation" not in st.session_state:
    st.session_state.messages_by_conversation = {}


user_id = st.session_state.user_id


# ==========================================
# 4. CREATE FIRST CONVERSATION IF REQUIRED
# ==========================================

if not st.session_state.conversations:

    try:
        new_id = create_conversation(user_id)

        st.session_state.conversations = list_conversations(user_id)

        st.session_state.active_conversation_id = new_id

        st.session_state.messages_by_conversation[new_id] = []

        st.rerun()

    except Exception as error:
        st.error(f"Failed to create conversation: {error}")
        st.stop()


# ==========================================
# 5. SELECT ACTIVE CONVERSATION
# ==========================================

conversation_ids = [
    conversation["conversation_id"]
    for conversation in st.session_state.conversations
]


if (
    "active_conversation_id" not in st.session_state
    or st.session_state.active_conversation_id not in conversation_ids
):

    st.session_state.active_conversation_id = conversation_ids[0]


active_id = st.session_state.active_conversation_id


active_conversation = next(
    conversation
    for conversation in st.session_state.conversations
    if conversation["conversation_id"] == active_id
)


# ==========================================
# 6. LOAD CONVERSATION MESSAGES
# ==========================================

if active_id not in st.session_state.messages_by_conversation:

    try:
        st.session_state.messages_by_conversation[active_id] = (
            get_messages(active_id)
        )

    except Exception as error:
        st.error(f"Failed to load chat messages: {error}")
        st.stop()


messages = st.session_state.messages_by_conversation[active_id]


# ==========================================
# 7. LANGGRAPH STREAMING FUNCTION
# ==========================================

def stream_graph_response(user_input, conversation_id):

    config = {
        "configurable": {
            "thread_id": conversation_id
        }
    }

    # Stream response from LangGraph
    for part in chatbot.stream(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config,
        stream_mode="messages",
        version="v2"
    ):

        # Process message events only
        if part["type"] != "messages":
            continue

        message_chunk, metadata = part["data"]

        # Accept output from chatbot node only
        if metadata.get("langgraph_node") != "chatbot":
            continue

        content = message_chunk.content

        # Normal text response
        if isinstance(content, str) and content:
            yield content

        # Handle block-based text responses
        elif isinstance(content, list):

            for block in content:

                if isinstance(block, dict) and block.get("type") == "text":

                    text_content = block.get("text", "")

                    if text_content:
                        yield text_content


# ==========================================
# 8. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🤖 Personal AI")

    st.caption("Your personal AI assistant")

    st.divider()

    # New Chat button
    if st.button(
        "➕ New Chat",
        use_container_width=True
    ):

        try:

            new_id = create_conversation(user_id)

            st.session_state.conversations = list_conversations(user_id)

            st.session_state.active_conversation_id = new_id

            st.session_state.messages_by_conversation[new_id] = []

            st.rerun()

        except Exception as error:
            st.error(f"Failed to create chat: {error}")


    st.divider()

    st.subheader("Chat History")

    # Display existing conversations
    for conversation in st.session_state.conversations:

        conversation_id = conversation["conversation_id"]

        title = conversation["title"]

        if conversation_id == active_id:
            title = f"▶ {title}"

        if st.button(
            title,
            key=f"chat_{conversation_id}",
            use_container_width=True
        ):

            st.session_state.active_conversation_id = conversation_id

            st.rerun()


# ==========================================
# 9. MAIN CHAT INTERFACE
# ==========================================

st.title("Personal AI Chatbot")

st.caption(
    "Powered by LangGraph, Groq and Neon PostgreSQL"
)

st.divider()


# ==========================================
# 10. DISPLAY PREVIOUS MESSAGES
# ==========================================

for message in messages:

    role = message["role"]

    if role not in ["user", "assistant"]:
        continue

    with st.chat_message(role):
        st.markdown(message["content"])


# ==========================================
# 11. CHAT INPUT
# ==========================================

user_input = st.chat_input("Ask me anything...")


if user_input:

    user_input = user_input.strip()

    if user_input:

        # ----------------------------------
        # A. UPDATE LOCAL CHAT HISTORY
        # ----------------------------------

        user_message = {
            "role": "user",
            "content": user_input
        }

        messages.append(user_message)


        # ----------------------------------
        # B. DISPLAY USER MESSAGE IMMEDIATELY
        # ----------------------------------

        with st.chat_message("user"):
            st.markdown(user_input)


        try:

            # ----------------------------------
            # C. SAVE USER MESSAGE TO NEON
            # ----------------------------------

            save_message(
                active_id,
                "user",
                user_input
            )


            # ----------------------------------
            # D. UPDATE CONVERSATION TITLE
            # ----------------------------------

            if active_conversation["title"] == "New Chat":

                new_title = user_input[:60]

                update_conversation_title(
                    active_id,
                    new_title
                )

                active_conversation["title"] = new_title


            # ----------------------------------
            # E. GENERATE AI RESPONSE
            # ----------------------------------

            with st.chat_message("assistant"):

                # Create ONE placeholder
                response_placeholder = st.empty()

                # Initial status
                response_placeholder.markdown("⏳ Thinking...")

                # Store complete response
                full_response = ""

                # Receive response chunks
                for chunk in stream_graph_response(
                    user_input,
                    active_id
                ):

                    full_response += chunk

                    # Update the SAME placeholder
                    response_placeholder.markdown(full_response)


                # Check empty response
                if not full_response:

                    response_placeholder.warning(
                        "The model returned an empty response."
                    )


            # ----------------------------------
            # F. SAVE AI RESPONSE
            # ----------------------------------

            if full_response:

                # Update local session history
                assistant_message = {
                    "role": "assistant",
                    "content": full_response
                }

                messages.append(assistant_message)


                # Save complete response to Neon
                save_message(
                    active_id,
                    "assistant",
                    full_response
                )


        except Exception as error:

            with st.chat_message("assistant"):

                st.error(
                    f"Failed to generate response: {error}"
                )