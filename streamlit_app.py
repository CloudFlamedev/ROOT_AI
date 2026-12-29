import re
import time
import streamlit as st

from langchain_core.messages import HumanMessage

from app.memory.checkpointer import create_chatbot_resources

from app.services.chat_service import (
    get_or_create_user,
    create_conversation,
    list_conversations,
    get_messages,
    save_message,
    update_conversation_title,
    delete_conversation
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Root AI Chatbot",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# 2. CHAT UI CONFIGURATION
# ==========================================

CHAT_HEIGHT = 480

# Update the UI after collecting this many characters
STREAM_UPDATE_CHARS = 160

# Or update after this time interval
STREAM_UPDATE_INTERVAL = 0.20


# ==========================================
# 3. LOAD CHATBOT RESOURCES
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
# 4. INITIALIZE SESSION STATE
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


if "confirm_delete_chat_id" not in st.session_state:

    st.session_state.confirm_delete_chat_id = None


user_id = st.session_state.user_id


# ==========================================
# 5. GENERATE CONVERSATION TITLE
# ==========================================

def generate_chat_title(user_message, max_length=60):

    """
    Generate a title using the first user message.

    No LLM call is required.
    """

    title = " ".join(user_message.strip().split())

    # Get the first sentence
    title = re.split(
        r"(?<=[.!?])\s+",
        title,
        maxsplit=1
    )[0]

    if len(title) > max_length:

        title = title[:max_length - 3].rstrip() + "..."

    return title if title else "New Chat"


# ==========================================
# 6. CREATE FIRST CONVERSATION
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
# 7. SELECT ACTIVE CONVERSATION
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
# 8. LOAD CONVERSATION MESSAGES
# ==========================================

if active_id not in st.session_state.messages_by_conversation:

    try:

        st.session_state.messages_by_conversation[active_id] = (
            get_messages(active_id)
        )

    except Exception as error:

        st.error(f"Failed to load messages: {error}")
        st.stop()


messages = st.session_state.messages_by_conversation[active_id]


# ==========================================
# 9. LANGGRAPH STREAMING FUNCTION
# ==========================================

def stream_graph_response(user_input, conversation_id):

    """
    Stream response from LangGraph.
    """

    config = {
        "configurable": {
            "thread_id": conversation_id
        }
    }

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

        if part["type"] != "messages":
            continue

        message_chunk, metadata = part["data"]

        # Accept chatbot node output only
        if metadata.get("langgraph_node") != "chatbot":
            continue

        content = message_chunk.content

        # Normal text response
        if isinstance(content, str) and content:

            yield content

        # Block-based text response
        elif isinstance(content, list):

            for block in content:

                if (
                    isinstance(block, dict)
                    and block.get("type") == "text"
                ):

                    text_content = block.get("text", "")

                    if text_content:
                        yield text_content


# ==========================================
# 10. BATCHED STREAMING RENDERING
# ==========================================

def stream_response_in_batches(
    user_input,
    conversation_id,
    placeholder
):

    """
    Collect small chunks before updating Markdown.

    This reduces the number of UI updates.
    """

    response_chunks = []

    pending_chars = 0

    last_update = time.monotonic()

    for chunk in stream_graph_response(
        user_input,
        conversation_id
    ):

        response_chunks.append(chunk)

        pending_chars += len(chunk)

        current_time = time.monotonic()

        should_update = (
            pending_chars >= STREAM_UPDATE_CHARS
            or
            current_time - last_update >= STREAM_UPDATE_INTERVAL
        )

        if should_update:

            complete_text = "".join(response_chunks)

            placeholder.markdown(complete_text)

            pending_chars = 0

            last_update = current_time


    # Create final response
    full_response = "".join(response_chunks)

    # Display remaining text
    if full_response:

        placeholder.markdown(full_response)

    return full_response


# ==========================================
# 11. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🤖 Root AI")

    st.caption("Root AI personal assistant")

    st.divider()


    # --------------------------------------
    # NEW CHAT
    # --------------------------------------

    if st.button(
        "➕ New Chat",
        use_container_width=True
    ):

        try:

            new_id = create_conversation(user_id)

            st.session_state.conversations = list_conversations(
                user_id
            )

            st.session_state.active_conversation_id = new_id

            st.session_state.messages_by_conversation[new_id] = []

            st.session_state.confirm_delete_chat_id = None

            st.rerun()

        except Exception as error:

            st.error(f"Failed to create chat: {error}")


    st.divider()


    # --------------------------------------
    # CHAT HISTORY
    # --------------------------------------

    st.subheader("Chat History")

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

            st.session_state.confirm_delete_chat_id = None

            st.rerun()


    st.divider()


    # --------------------------------------
    # MANAGE ACTIVE CONVERSATION
    # --------------------------------------

    with st.expander("⚙️ Manage current chat"):

        st.caption("Rename or delete this conversation.")

        with st.form(key=f"rename_form_{active_id}"):

            new_title = st.text_input(
                "Chat title",
                value=active_conversation["title"],
                max_chars=60
            )

            rename_submitted = st.form_submit_button(
                "Save title",
                use_container_width=True
            )


        if rename_submitted:

            if new_title.strip():

                try:

                    update_conversation_title(
                        active_id,
                        new_title
                    )

                    st.session_state.conversations = list_conversations(
                        user_id
                    )

                    st.success("Chat title updated.")

                    st.rerun()

                except Exception as error:

                    st.error(f"Failed to rename chat: {error}")

            else:

                st.warning("Please enter a valid title.")


        st.divider()


        # ----------------------------------
        # DELETE CHAT BUTTON
        # ----------------------------------

        if st.button(
            "🗑️ Delete current chat",
            use_container_width=True
        ):

            st.session_state.confirm_delete_chat_id = active_id

            st.rerun()


    # --------------------------------------
    # DELETE CONFIRMATION
    # --------------------------------------

    if st.session_state.confirm_delete_chat_id == active_id:

        st.warning(
            "Are you sure? This will permanently delete "
            "the conversation, messages and saved memory."
        )

        col1, col2 = st.columns(2)


        with col1:

            if st.button(
                "Yes, delete",
                type="primary",
                use_container_width=True
            ):

                try:

                    # Delete LangGraph checkpoints
                    checkpointer.delete_thread(active_id)

                    # Delete application conversation
                    deleted = delete_conversation(
                        active_id,
                        user_id
                    )

                    if not deleted:

                        st.error(
                            "Conversation was not found or "
                            "is not owned by this user."
                        )

                    else:

                        # Remove cached messages
                        st.session_state.messages_by_conversation.pop(
                            active_id,
                            None
                        )

                        st.session_state.confirm_delete_chat_id = None

                        # Refresh conversation list
                        st.session_state.conversations = list_conversations(
                            user_id
                        )

                        # Create a new chat if required
                        if not st.session_state.conversations:

                            new_id = create_conversation(user_id)

                            st.session_state.conversations = list_conversations(
                                user_id
                            )

                            st.session_state.active_conversation_id = new_id

                            st.session_state.messages_by_conversation[new_id] = []

                        else:

                            st.session_state.active_conversation_id = (
                                st.session_state.conversations[0]["conversation_id"]
                            )

                        st.rerun()

                except Exception as error:

                    st.error(f"Failed to delete conversation: {error}")


        with col2:

            if st.button(
                "Cancel",
                use_container_width=True
            ):

                st.session_state.confirm_delete_chat_id = None

                st.rerun()


# ==========================================
# 12. MAIN CHAT INTERFACE
# ==========================================

st.title("Root AI Chatbot")

st.caption(
    "Powered by LangGraph, Groq and Neon PostgreSQL"
)

st.divider()


# ==========================================
# 13. SCROLLABLE CHAT CONTAINER
# ==========================================

chat_container = st.container(
    height=CHAT_HEIGHT,
    key=f"chat_history_{active_id}"
)


# Display previous messages
with chat_container:

    for message in messages:

        role = message["role"]

        if role not in ["user", "assistant"]:
            continue

        with st.chat_message(role):

            st.markdown(
                message["content"]
            )


# ==========================================
# 14. CHAT INPUT
# ==========================================

user_input = st.chat_input("Ask me anything...")


if user_input:

    user_input = user_input.strip()

    if user_input:

        # ----------------------------------
        # A. ADD USER MESSAGE TO SESSION
        # ----------------------------------

        user_message = {
            "role": "user",
            "content": user_input
        }

        messages.append(user_message)


        # ----------------------------------
        # B. DISPLAY USER MESSAGE IMMEDIATELY
        # ----------------------------------

        with chat_container:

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
            # D. GENERATE AUTOMATIC CHAT TITLE
            # ----------------------------------

            if active_conversation["title"] == "New Chat":

                new_title = generate_chat_title(user_input)

                update_conversation_title(
                    active_id,
                    new_title
                )

                active_conversation["title"] = new_title

                # Update local sidebar list
                for conversation in st.session_state.conversations:

                    if conversation["conversation_id"] == active_id:

                        conversation["title"] = new_title

                        break


            # ----------------------------------
            # E. GENERATE STREAMING AI RESPONSE
            # ----------------------------------

            with chat_container:

                with st.chat_message("assistant"):

                    response_placeholder = st.empty()

                    response_placeholder.caption("⏳ Thinking...")

                    full_response = stream_response_in_batches(
                        user_input=user_input,
                        conversation_id=active_id,
                        placeholder=response_placeholder
                    )

                    if not full_response:

                        response_placeholder.warning(
                            "The model returned an empty response."
                        )


            # ----------------------------------
            # F. SAVE AI RESPONSE
            # ----------------------------------

            if full_response:

                assistant_message = {
                    "role": "assistant",
                    "content": full_response
                }

                # Update local session history
                messages.append(assistant_message)

                # Save complete response in Neon
                save_message(
                    active_id,
                    "assistant",
                    full_response
                )


        except Exception as error:

            with chat_container:

                with st.chat_message("assistant"):

                    st.error(
                        f"Failed to generate response: {error}"
                    )