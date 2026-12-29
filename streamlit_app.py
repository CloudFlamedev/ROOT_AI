import re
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


if "confirm_delete_chat_id" not in st.session_state:
    st.session_state.confirm_delete_chat_id = None


user_id = st.session_state.user_id


# ==========================================
# 4. HELPER: GENERATE CONVERSATION TITLE
# ==========================================

def generate_chat_title(user_message, max_length=60):
    """
    Generate a short title from the first user message.

    This does not call the LLM.
    """

    title = " ".join(user_message.strip().split())

    # Use the first sentence when possible
    title = re.split(r"(?<=[.!?])\s+", title, maxsplit=1)[0]

    if len(title) > max_length:
        title = title[:max_length - 3].rstrip() + "..."

    return title if title else "New Chat"


# ==========================================
# 5. CREATE FIRST CONVERSATION IF REQUIRED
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
# 6. SELECT ACTIVE CONVERSATION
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
# 7. LOAD CONVERSATION MESSAGES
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
# 8. LANGGRAPH STREAMING FUNCTION
# ==========================================

def stream_graph_response(user_input, conversation_id):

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

        # Process chatbot node output only
        if metadata.get("langgraph_node") != "chatbot":
            continue

        content = message_chunk.content

        if isinstance(content, str) and content:

            yield content

        elif isinstance(content, list):

            for block in content:

                if isinstance(block, dict) and block.get("type") == "text":

                    text_content = block.get("text", "")

                    if text_content:
                        yield text_content


# ==========================================
# 9. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🤖 Personal AI")

    st.caption("Your personal AI assistant")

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

            st.session_state.conversations = list_conversations(user_id)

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

                    # Delete LangGraph checkpoints first
                    checkpointer.delete_thread(active_id)

                    # Delete application conversation and messages
                    deleted = delete_conversation(
                        active_id,
                        user_id
                    )

                    if not deleted:

                        st.error(
                            "Conversation was not found or is not owned by this user."
                        )

                    else:

                        # Remove cached messages
                        st.session_state.messages_by_conversation.pop(
                            active_id,
                            None
                        )

                        # Clear confirmation
                        st.session_state.confirm_delete_chat_id = None

                        # Reload chat history
                        st.session_state.conversations = list_conversations(
                            user_id
                        )

                        # Create a new chat if no conversations remain
                        if not st.session_state.conversations:

                            new_id = create_conversation(user_id)

                            st.session_state.conversations = list_conversations(
                                user_id
                            )

                            st.session_state.active_conversation_id = new_id

                            st.session_state.messages_by_conversation[new_id] = []

                        else:

                            # Select the latest remaining chat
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
# 10. MAIN CHAT INTERFACE
# ==========================================

st.title("Personal AI Chatbot")

st.caption(
    "Powered by LangGraph, Groq and Neon PostgreSQL"
)

st.divider()


# ==========================================
# 11. DISPLAY PREVIOUS MESSAGES
# ==========================================

for message in messages:

    role = message["role"]

    if role not in ["user", "assistant"]:
        continue

    with st.chat_message(role):

        st.markdown(message["content"])


# ==========================================
# 12. CHAT INPUT
# ==========================================

user_input = st.chat_input("Ask me anything...")


if user_input:

    user_input = user_input.strip()

    if user_input:

        # ----------------------------------
        # A. DISPLAY USER MESSAGE
        # ----------------------------------

        user_message = {
            "role": "user",
            "content": user_input
        }

        messages.append(user_message)

        with st.chat_message("user"):

            st.markdown(user_input)


        try:

            # ----------------------------------
            # B. SAVE USER MESSAGE
            # ----------------------------------

            save_message(
                active_id,
                "user",
                user_input
            )


            # ----------------------------------
            # C. AUTOMATIC CHAT TITLE
            # ----------------------------------

            if active_conversation["title"] == "New Chat":

                new_title = generate_chat_title(user_input)

                update_conversation_title(
                    active_id,
                    new_title
                )

                active_conversation["title"] = new_title

                for conversation in st.session_state.conversations:

                    if conversation["conversation_id"] == active_id:

                        conversation["title"] = new_title
                        break


            # ----------------------------------
            # D. STREAM AI RESPONSE
            # ----------------------------------

            with st.chat_message("assistant"):

                response_placeholder = st.empty()

                response_placeholder.markdown("⏳ Thinking...")

                full_response = ""

                for chunk in stream_graph_response(
                    user_input,
                    active_id
                ):

                    full_response += chunk

                    # Update the same placeholder
                    response_placeholder.markdown(full_response)


                if not full_response:

                    response_placeholder.warning(
                        "The model returned an empty response."
                    )


            # ----------------------------------
            # E. SAVE AI RESPONSE
            # ----------------------------------

            if full_response:

                assistant_message = {
                    "role": "assistant",
                    "content": full_response
                }

                messages.append(assistant_message)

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