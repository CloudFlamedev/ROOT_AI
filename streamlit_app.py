import inspect
import re
import time
import streamlit as st

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError

from app.graph import DEFAULT_RECURSION_LIMIT
from app.memory.checkpointer import create_chatbot_resources
from app.services.chat_service import (
    get_or_create_user,
    create_conversation,
    list_conversations,
    get_messages_page,
    save_message,
    update_conversation_title,
    delete_conversation,
)


# ============================================================
# 1. PAGE AND CHAT SETTINGS
# ============================================================

st.set_page_config(
    page_title="Root AI Chatbot",
    page_icon="🤖",
    layout="wide",
)

CHAT_HEIGHT = 480
MESSAGES_PER_PAGE = 8
LONG_MESSAGE_PREVIEW_CHARS = 800
STREAM_UPDATE_CHARS = 300
STREAM_UPDATE_SECONDS = 0.25


# ============================================================
# 2. LOAD SHARED CHATBOT RESOURCES
# ============================================================

@st.cache_resource
def load_chatbot_resources():
    return create_chatbot_resources()


try:
    pool, checkpointer, chatbot = load_chatbot_resources()
except Exception as exc:
    st.error(f"Chatbot initialization failed: {exc}")
    st.stop()


# ============================================================
# 3. STREAMLIT SCROLL SUPPORT
# ============================================================

# The autoscroll parameter was added to st.container in Streamlit 1.56.0.
# Fail with a clear message rather than showing a confusing TypeError.
if "autoscroll" not in inspect.signature(st.container).parameters:
    st.error(
        "This chat UI needs Streamlit 1.56.0 or newer. "
        "Upgrade it with: python -m pip install --upgrade 'streamlit>=1.56.0'"
    )
    st.stop()


# ============================================================
# 4. SESSION STATE
# ============================================================

if "user_id" not in st.session_state:
    try:
        st.session_state.user_id = get_or_create_user()
    except Exception as exc:
        st.error(f"Could not load the application user: {exc}")
        st.stop()

if "conversations" not in st.session_state:
    try:
        st.session_state.conversations = list_conversations(
            st.session_state.user_id
        )
    except Exception as exc:
        st.error(f"Could not load conversations: {exc}")
        st.stop()

if "active_conversation_id" not in st.session_state:
    st.session_state.active_conversation_id = None

if "chat_pages" not in st.session_state:
    # Store only the current page for each conversation.
    st.session_state.chat_pages = {}

if "expanded_message_ids" not in st.session_state:
    st.session_state.expanded_message_ids = set()

if "confirm_delete_chat_id" not in st.session_state:
    st.session_state.confirm_delete_chat_id = None

user_id = st.session_state.user_id


# ============================================================
# 4. HELPERS
# ============================================================

def make_chat_title(user_text, max_length=60):
    """Create a short title from the first user message; no LLM call."""
    title = " ".join(user_text.strip().split())
    title = re.split(r"(?<=[.!?])\s+", title, maxsplit=1)[0]

    if len(title) > max_length:
        title = title[: max_length - 3].rstrip() + "..."

    return title or "New Chat"


def load_latest_page(conversation_id):
    """Load only the latest message page from PostgreSQL."""
    page_messages, has_older, has_newer = get_messages_page(
        conversation_id,
        limit=MESSAGES_PER_PAGE,
    )

    page = {
        "messages": page_messages,
        "has_older": has_older,
        "has_newer": has_newer,
    }
    st.session_state.chat_pages[conversation_id] = page
    return page


def render_saved_message(message, conversation_id):
    """Render one saved message with a unique key for every action."""
    role = message["role"]
    if role not in ("user", "assistant"):
        return

    content = message.get("content") or ""
    message_id = str(message["message_id"])
    is_long = len(content) > LONG_MESSAGE_PREVIEW_CHARS
    is_expanded = message_id in st.session_state.expanded_message_ids

    with st.chat_message(role):
        if not is_long or is_expanded:
            st.markdown(content)

            if is_long:
                if st.button(
                    "Show less",
                    key=f"collapse_message_{conversation_id}_{message_id}",
                ):
                    st.session_state.expanded_message_ids.discard(message_id)
                    st.rerun()
        else:
            preview = content[:LONG_MESSAGE_PREVIEW_CHARS].rstrip()
            st.markdown(preview + "\n\n…")

            if st.button(
                f"Show full message ({len(content):,} characters)",
                key=f"expand_message_{conversation_id}_{message_id}",
            ):
                st.session_state.expanded_message_ids.add(message_id)
                st.rerun()


def stream_graph_response(user_text, conversation_id):
    """Yield only the final answer, not internal tool-selection output."""
    config = {
        "configurable": {"thread_id": conversation_id},
        "recursion_limit": DEFAULT_RECURSION_LIMIT,
    }

    final_streamed = False
    completed_answer = ""

    # Stream final LLM tokens and also receive node updates. The node update
    # provides a fallback for direct answers whose tool-selection call is
    # intentionally hidden from the token stream.
    for part in chatbot.stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
        stream_mode=["messages", "updates"],
        version="v2",
    ):
        if part.get("type") == "messages":
            message_chunk, metadata = part["data"]

            if metadata.get("langgraph_node") != "chatbot":
                continue

            # Only stream tokens from an explicitly tagged final-answer call.
            tags = metadata.get("tags", [])
            if "root_ai_final" not in tags:
                continue

            content = message_chunk.content
            if isinstance(content, str) and content:
                final_streamed = True
                yield content
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text = block.get("text", "")
                        if text:
                            final_streamed = True
                            yield text

        elif part.get("type") == "updates":
            # A direct answer may come from the tool-selection invocation.
            # Its tokens are hidden, so capture the completed node message.
            node_update = part.get("data", {}).get("chatbot", {})
            if not isinstance(node_update, dict):
                continue

            messages = node_update.get("messages", [])
            if not isinstance(messages, list):
                messages = [messages]

            for message in messages:
                if not isinstance(message, AIMessage) or message.tool_calls:
                    continue

                content = message.content
                if isinstance(content, str):
                    completed_answer = content.strip()
                elif isinstance(content, list):
                    completed_answer = "\n".join(
                        block.get("text", "")
                        for block in content
                        if isinstance(block, dict) and block.get("type") == "text"
                    ).strip()

    # Direct-answer fallback: show the completed node answer once. Do not use
    # this when final tokens were already streamed above.
    if not final_streamed and completed_answer:
        yield completed_answer


def stream_response_in_batches(user_text, conversation_id, placeholder):
    """Update the UI in batches instead of once for every token."""
    chunks = []
    pending_chars = 0
    last_update = time.monotonic()

    for chunk in stream_graph_response(user_text, conversation_id):
        chunks.append(chunk)
        pending_chars += len(chunk)

        now = time.monotonic()
        should_update = (
            pending_chars >= STREAM_UPDATE_CHARS
            or now - last_update >= STREAM_UPDATE_SECONDS
        )

        if should_update:
            placeholder.markdown("".join(chunks))
            pending_chars = 0
            last_update = now

    answer = "".join(chunks)
    if answer:
        placeholder.markdown(answer)

    return answer


def refresh_conversation_list():
    st.session_state.conversations = list_conversations(user_id)


# ============================================================
# 5. ENSURE AT LEAST ONE CONVERSATION EXISTS
# ============================================================

if not st.session_state.conversations:
    try:
        new_id = create_conversation(user_id)
        refresh_conversation_list()
        st.session_state.active_conversation_id = new_id
        load_latest_page(new_id)
        st.rerun()
    except Exception as exc:
        st.error(f"Could not create the first conversation: {exc}")
        st.stop()

conversation_ids = [
    item["conversation_id"] for item in st.session_state.conversations
]

if st.session_state.active_conversation_id not in conversation_ids:
    st.session_state.active_conversation_id = conversation_ids[0]

active_id = st.session_state.active_conversation_id
active_conversation = next(
    item for item in st.session_state.conversations
    if item["conversation_id"] == active_id
)

if active_id not in st.session_state.chat_pages:
    load_latest_page(active_id)


# ============================================================
# 6. SIDEBAR
# ============================================================

with st.sidebar:
    st.title("🤖 Root AI")
    st.caption("Your personal AI assistant")
    st.divider()

    if st.button("➕ New Chat", key="create_new_chat", use_container_width=True):
        try:
            new_id = create_conversation(user_id)
            refresh_conversation_list()
            st.session_state.active_conversation_id = new_id
            st.session_state.chat_pages.pop(new_id, None)
            load_latest_page(new_id)
            st.session_state.confirm_delete_chat_id = None
            st.rerun()
        except Exception as exc:
            st.error(f"Could not create a chat: {exc}")

    st.divider()
    st.subheader("Chat History")

    for conversation in st.session_state.conversations:
        conversation_id = conversation["conversation_id"]
        title = conversation["title"] or "New Chat"
        button_label = f"▶ {title}" if conversation_id == active_id else title

        if st.button(
            button_label,
            key=f"conversation_{conversation_id}",
            use_container_width=True,
        ):
            st.session_state.active_conversation_id = conversation_id
            st.session_state.confirm_delete_chat_id = None
            if conversation_id not in st.session_state.chat_pages:
                load_latest_page(conversation_id)
            st.rerun()

    st.divider()
    # No st.expander is used here. This also avoids expander identity
    # collisions in Streamlit when the chat area is updated.
    st.subheader("Manage current chat")

    with st.form(key=f"rename_form_{active_id}"):
        title_input = st.text_input(
            "Chat title",
            value=active_conversation["title"] or "New Chat",
            max_chars=60,
        )
        rename_clicked = st.form_submit_button(
            "Save title",
            use_container_width=True,
        )

    if rename_clicked:
        if not title_input.strip():
            st.warning("Enter a title first.")
        else:
            try:
                update_conversation_title(active_id, title_input)
                refresh_conversation_list()
                st.rerun()
            except Exception as exc:
                st.error(f"Could not rename the conversation: {exc}")

    if st.button(
        "🗑️ Delete current chat",
        key=f"delete_chat_{active_id}",
        use_container_width=True,
    ):
        st.session_state.confirm_delete_chat_id = active_id
        st.rerun()

    if st.session_state.confirm_delete_chat_id == active_id:
        st.warning(
            "This permanently deletes the conversation, its messages, "
            "and its LangGraph checkpoints."
        )
        delete_col, cancel_col = st.columns(2)

        with delete_col:
            if st.button(
                "Yes, delete",
                key=f"confirm_delete_{active_id}",
                type="primary",
                use_container_width=True,
            ):
                try:
                    # Delete the graph state and the application transcript.
                    checkpointer.delete_thread(active_id)
                    deleted = delete_conversation(active_id, user_id)

                    if not deleted:
                        st.error("Conversation not found or not owned by this user.")
                    else:
                        st.session_state.chat_pages.pop(active_id, None)
                        st.session_state.confirm_delete_chat_id = None
                        refresh_conversation_list()

                        if not st.session_state.conversations:
                            new_id = create_conversation(user_id)
                            refresh_conversation_list()
                            st.session_state.active_conversation_id = new_id
                            load_latest_page(new_id)
                        else:
                            new_active_id = st.session_state.conversations[0][
                                "conversation_id"
                            ]
                            st.session_state.active_conversation_id = new_active_id
                            if new_active_id not in st.session_state.chat_pages:
                                load_latest_page(new_active_id)

                        st.rerun()
                except Exception as exc:
                    st.error(f"Could not delete the conversation: {exc}")

        with cancel_col:
            if st.button(
                "Cancel",
                key=f"cancel_delete_{active_id}",
                use_container_width=True,
            ):
                st.session_state.confirm_delete_chat_id = None
                st.rerun()


# ============================================================
# 7. HANDLE NEW USER INPUT BEFORE RENDERING THE CHAT PAGE
# ============================================================

st.title("Root AI Chatbot")
st.caption("Powered by LangGraph, Groq and Neon PostgreSQL")
st.divider()

# Read input before rendering the message page. This is important:
# each saved message is rendered only once in this Streamlit run.
user_input = st.chat_input("Ask me anything...")

if user_input and user_input.strip():
    user_input = user_input.strip()

    try:
        # Save the user message first.
        save_message(active_id, "user", user_input)

        # Automatically title a new conversation.
        if active_conversation["title"] == "New Chat":
            new_title = make_chat_title(user_input)
            update_conversation_title(active_id, new_title)
            refresh_conversation_list()
            active_conversation = next(
                item for item in st.session_state.conversations
                if item["conversation_id"] == active_id
            )

        # Load the newest page, which now includes the user's new message.
        load_latest_page(active_id)

    except Exception as exc:
        st.error(f"Could not save your message: {exc}")
        user_input = None


# Use the page currently stored in session state.
current_page = st.session_state.chat_pages[active_id]
page_messages = current_page["messages"]


# ============================================================
# 8. PAGINATION CONTROLS
# ============================================================

older_col, page_info_col, newer_col = st.columns([1, 2, 1])

with older_col:
    if current_page["has_older"] and page_messages:
        first_message = page_messages[0]
        if st.button(
            "← Older messages",
            key=f"older_{active_id}_{first_message['message_id']}",
            use_container_width=True,
        ):
            older_messages, has_older, has_newer = get_messages_page(
                active_id,
                limit=MESSAGES_PER_PAGE,
                before=(
                    first_message["created_at"],
                    first_message["message_id"],
                ),
            )
            st.session_state.chat_pages[active_id] = {
                "messages": older_messages,
                "has_older": has_older,
                "has_newer": has_newer,
            }
            st.rerun()

with page_info_col:
    st.caption(
        f"Showing {len(page_messages)} messages at a time. "
        "Use Older/Newer to browse the conversation."
    )

with newer_col:
    if current_page["has_newer"] and page_messages:
        last_message = page_messages[-1]
        if st.button(
            "Newer messages →",
            key=f"newer_{active_id}_{last_message['message_id']}",
            use_container_width=True,
        ):
            newer_messages, has_older, has_newer = get_messages_page(
                active_id,
                limit=MESSAGES_PER_PAGE,
                after=(
                    last_message["created_at"],
                    last_message["message_id"],
                ),
            )
            st.session_state.chat_pages[active_id] = {
                "messages": newer_messages,
                "has_older": has_older,
                "has_newer": has_newer,
            }
            st.rerun()


# ============================================================
# 9. RENDER THE CHAT PAGE ONCE
# ============================================================

# autoscroll=False stops Streamlit from forcing the scroll position to the
# bottom when chat elements are added. The user can scroll through the page
# without the container fighting their scroll position.
with st.container(
    height=CHAT_HEIGHT,
    border=True,
    key=f"chat_window_{active_id}",
    autoscroll=False,
):
    if not page_messages:
        st.info("This is a new conversation. Send a message to begin.")
    else:
        for message in page_messages:
            render_saved_message(message, active_id)

    # If a message was submitted, stream the response after rendering the
    # latest page. Do not render the saved page a second time in this run.
    if user_input:
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            response_placeholder.caption("⏳ Thinking...")

            try:
                answer = stream_response_in_batches(
                    user_input,
                    active_id,
                    response_placeholder,
                )

                if answer:
                    saved = save_message(active_id, "assistant", answer)
                    assistant_item = {
                        "message_id": saved["message_id"],
                        "role": "assistant",
                        "content": answer,
                        "created_at": saved["created_at"],
                    }

                    # Keep only the latest page in session state.
                    updated_page = st.session_state.chat_pages[active_id]
                    updated_page["messages"].append(assistant_item)
                    if len(updated_page["messages"]) > MESSAGES_PER_PAGE:
                        updated_page["messages"].pop(0)
                        updated_page["has_older"] = True
                else:
                    response_placeholder.warning(
                        "The model returned an empty response."
                    )

            except GraphRecursionError:
                response_placeholder.warning(
                    "The agent stopped because it reached the step safety limit "
                    "while researching your question. Please try a more specific question."
                )

            except Exception as exc:
                response_placeholder.error(
                    f"Message processing failed: {exc}"
                )