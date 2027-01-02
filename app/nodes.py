"""Main chatbot node for Root AI."""

import os
import re
from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.llm.llm import get_llm
from app.prompts import SYSTEM_PROMPT
from app.state import ChatState
from app.tools.all_tools import TOOLS


# Maximum number of completed tool calls for one user question.
try:
    MAX_TOOL_CALLS = max(1, int(os.getenv("MAX_TOTAL_TOOL_CALLS_PER_TURN", "3")))
except ValueError:
    MAX_TOOL_CALLS = 3

MAX_HISTORY_MESSAGES = 8
MAX_MESSAGE_CHARS = 1000
MAX_TOOL_RESULT_CHARS = 3000

TOOL_GUIDANCE = """
Tool guidance:
- Answer basic questions directly without using tools.
- Do not use Wikipedia for common technical definitions.
- Use Tavily for current information and explicit web searches.
- Use Tavily Extract after a useful Tavily search.
- Use Wikipedia only for specific encyclopedic information
  that needs additional research.
- Use arXiv for academic papers and scientific research.
- Do not repeat completed tool calls.
""".strip()


FINAL_EVIDENCE_RULES = """
Evidence rules:
- Use only information supported by collected tool results.
- Do not fill missing information using your own knowledge.
- Preserve names, dates, statistics, technical terms, and acronyms.
- Expand an acronym only when its full form is explicitly present
  in the collected source content.
- Never guess an acronym's full form.
- If a source mentions only an acronym, use only that acronym.
- Never change the meaning of the original source.
- Do not treat a source title as proof of its contents.
- Include exact source URLs for important factual claims.
- If evidence is missing or unclear, state the limitation.
""".strip()


def extract_text(content):
    """Convert a message's content into readable text."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
        return "\n".join(parts).strip()

    return str(content).strip() if content is not None else ""


def get_current_turn(messages):
    """Return messages from the latest user question onward."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index:]
    return messages


# Match common acronym formats, for example:
# "Model Context Protocol (MCP)" and "MCP (Model Context Protocol)".
# Hyphenated names and mixed-case acronyms such as CoSAI are supported.
# Support regular hyphens and Unicode dash characters. LLM output often uses
# non-breaking hyphens (‑), which the old pattern did not recognize.
_HYPHEN = r"[-\u2010\u2011\u2012\u2013\u2014\u2212]"
_WORD = rf"[A-Z][A-Za-z0-9]*(?:{_HYPHEN}[A-Za-z0-9]+)*"
_EXPANSION_WORD = rf"(?:{_WORD}|and|of|for|the|to|in|on)"
_EXPANSION_FIRST_PATTERN = re.compile(
    rf"\b(?P<expansion>{_WORD}(?:\s+{_EXPANSION_WORD}){{0,7}})"
    r"\s*\((?P<acronym>[A-Z][A-Za-z0-9]{1,9})\)"
)
_ACRONYM_FIRST_PATTERN = re.compile(
    rf"\b(?P<acronym>[A-Z][A-Za-z0-9]{{1,9}})\s*\("
    rf"(?P<expansion>{_WORD}(?:\s+{_EXPANSION_WORD}){{0,7}})"
    r"\)"
)

def normalize_for_match(text):
    """Normalize text so punctuation and line breaks do not block matching."""
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def validate_acronym_expansions(answer, history):
    """Remove acronym expansions unless the source explicitly pairs both forms."""
    tool_results = [
        extract_text(message.content)
        for message in get_current_turn(history)
        if isinstance(message, ToolMessage)
    ]
    source_text = normalize_for_match("\n".join(tool_results))
    removed = []

    def keep_or_remove(match):
        expansion = match.group("expansion")
        acronym = match.group("acronym")
        normalized_expansion = normalize_for_match(expansion)
        normalized_acronym = normalize_for_match(acronym)

        # A valid expansion must contain at least two words and the short
        # form must look like an acronym (at least two uppercase letters).
        if len(normalized_expansion.split()) < 2:
            return match.group(0)
        if sum(character.isupper() for character in acronym) < 2:
            return match.group(0)

        # Require the acronym and its expansion to appear together in the
        # retrieved source. Finding each separately is not sufficient proof.
        forward_pair = f"{normalized_expansion} {normalized_acronym}"
        reverse_pair = f"{normalized_acronym} {normalized_expansion}"

        if forward_pair in source_text or reverse_pair in source_text:
            return match.group(0)

        removed.append(f"{expansion} ({acronym})")
        return acronym

    answer = _EXPANSION_FIRST_PATTERN.sub(keep_or_remove, answer)
    answer = _ACRONYM_FIRST_PATTERN.sub(keep_or_remove, answer)

    for item in removed:
        print(f"Removed unsupported acronym expansion: {item}")

    return answer


def get_used_tool_names(messages):
    """Return names of tools that completed during the current user turn."""
    return {
        message.name
        for message in get_current_turn(messages)
        if isinstance(message, ToolMessage) and message.name
    }


def get_completed_tool_call_count(messages):
    """Count completed tool executions during the current user turn."""
    return sum(
        1
        for message in get_current_turn(messages)
        if isinstance(message, ToolMessage)
    )


def get_available_tools(messages):
    """Return tools that are still allowed during the current user turn."""
    used_tool_names = get_used_tool_names(messages)
    available_tools = []

    for tool in TOOLS:
        tool_name = getattr(tool, "name", "")

        # Tavily Search can run only once per user turn.
        if tool_name == "tavily_search" and tool_name in used_tool_names:
            continue

        # Tavily Extract is available only after Search, and can run once.
        if tool_name == "tavily_extract":
            if "tavily_search" not in used_tool_names:
                continue
            if tool_name in used_tool_names:
                continue

        available_tools.append(tool)

    return available_tools


def prepare_messages(history):
    """Keep recent conversation context and the complete current tool cycle."""
    current_turn = get_current_turn(history)
    current_start = len(history) - len(current_turn)

    previous_messages = [
        message
        for message in history[:current_start]
        if isinstance(message, HumanMessage)
        or (isinstance(message, AIMessage) and not message.tool_calls)
    ]

    context_count = max(0, MAX_HISTORY_MESSAGES - len(current_turn))
    if context_count:
        messages = previous_messages[-context_count:] + current_turn
    else:
        messages = current_turn

    prepared = []
    latest_question = current_turn[0] if current_turn else None

    for message in messages:
        if message is latest_question:
            prepared.append(message)
            continue

        limit = MAX_TOOL_RESULT_CHARS if isinstance(message, ToolMessage) else MAX_MESSAGE_CHARS
        if isinstance(message.content, str) and len(message.content) > limit:
            message = message.model_copy(
                update={"content": message.content[:limit] + "\n[Content shortened.]"}
            )
        prepared.append(message)

    return prepared


def build_final_messages(history, today):
    """Build a final prompt that separates context from factual evidence."""
    current_turn = get_current_turn(history)
    question = ""
    results = []

    for message in current_turn:
        if isinstance(message, HumanMessage):
            question = extract_text(message.content)
        elif isinstance(message, ToolMessage):
            result = extract_text(message.content)[:MAX_TOOL_RESULT_CHARS]
            if result:
                tool_name = message.name or "tool"
                results.append(f"Tool: {tool_name}\nResult:\n{result}")

    # Earlier messages can clarify follow-up questions, but are not evidence.
    current_start = len(history) - len(current_turn)
    earlier_context = []
    for message in history[max(0, current_start - 6):current_start]:
        if isinstance(message, HumanMessage):
            role = "User"
        elif isinstance(message, AIMessage) and not message.tool_calls:
            role = "Assistant"
        else:
            continue

        text = extract_text(message.content)
        if text:
            earlier_context.append(f"{role}: {text[:MAX_MESSAGE_CHARS]}")

    user_prompt = (
        "Conversation context (use only to understand references; it is NOT evidence):\n"
        + ("\n\n".join(earlier_context) or "No earlier context.")
        + "\n\nLatest user question:\n"
        + question
        + "\n\nCollected tool results (the ONLY factual evidence):\n"
        + ("\n\n".join(results) or "No tool results were returned.")
        + "\n\nPrepare the answer using the collected tool results only. "
        "Do not fill gaps with your own knowledge. For every important factual "
        "claim, include the exact supporting URL if one appears in the results. "
        "If a fact or source URL is not present in the results, leave it out. "
        "If the evidence is too limited to answer fully, say so."
    )

    system_prompt = (
        f"{SYSTEM_PROMPT}\n\nCurrent date: {today}\n\n"
        "Final-answer mode: do not call tools.\n"
        f"{FINAL_EVIDENCE_RULES}"
    )

    return [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]


def generate_final_answer(llm, history, today):
    """Generate an evidence-based answer without enabling tools."""
    # Only this LLM invocation produces user-visible answer tokens.
    final_llm = llm.with_config({"tags": ["root_ai_final"]})
    response = final_llm.invoke(build_final_messages(history, today))
    answer = extract_text(response.content)

    if not answer:
        return "I collected information, but could not prepare an answer. Please try again."

    # Deterministic safeguard: do not let the LLM invent acronym expansions.
    return validate_acronym_expansions(answer, history)


def chatbot_node(state: ChatState):
    """Answer directly or call an allowed tool, then synthesize its result."""
    llm = get_llm()
    history = state["messages"]
    current_turn = get_current_turn(history)
    used_tools = get_completed_tool_call_count(history)
    used_tool_names = get_used_tool_names(history)
    today = datetime.now().astimezone().strftime("%B %d, %Y")

    # Finalise after a page has been extracted, or after a one-shot knowledge
    # tool has returned. Also stop when the total tool-call limit is reached.
    terminal_tools = {"tavily_extract", "wikipedia_search", "arxiv_search"}
    has_terminal_result = bool(used_tool_names.intersection(terminal_tools))

    if used_tools >= MAX_TOOL_CALLS or has_terminal_result:
        print("Preparing an evidence-based final answer from tool results.")
        try:
            answer = generate_final_answer(llm, history, today)
        except Exception as error:
            print(f"Final answer generation failed: {error}")
            answer = "I collected information, but could not prepare an answer. Please try again."
        return {"messages": [AIMessage(content=answer)]}

    messages = [
        SystemMessage(
            content=(
                f"{SYSTEM_PROMPT}\n\nCurrent date: {today}\n\n"
                f"{TOOL_GUIDANCE}\n\n"
                f"Tools already used in this question: "
                f"{', '.join(sorted(used_tool_names)) or 'none'}. "
                "Do not try to use a tool that is no longer available."
            )
        ),
        *prepare_messages(history),
    ]

    available_tools = get_available_tools(history)
    if available_tools:
        # Tool selection is internal. Do not stream its text to the chat UI.
        internal_llm = llm.with_config(
            {"tags": ["nostream", "root_ai_internal"]}
        )
        response = internal_llm.bind_tools(
            available_tools,
            parallel_tool_calls=False,
        ).invoke(messages)
    else:
        # When no tools are available, this call directly answers the user.
        final_llm = llm.with_config({"tags": ["root_ai_final"]})
        response = final_llm.invoke(messages)

    # LangGraph's ToolNode executes this request and returns tool results here.
    if response.tool_calls:
        for index, tool_call in enumerate(response.tool_calls):
            tool_number = used_tools + index + 1
            tool_name = tool_call.get("name", "unknown_tool")
            arguments = tool_call.get("args", {})
            print(f"Tool call {tool_number}/{MAX_TOOL_CALLS}: {tool_name}")
            print(f"Tool arguments: {arguments}")

        return {"messages": [response]}

    # If a tool returned but the model chose not to call another tool, still
    # run the evidence-only final pass instead of trusting an unconstrained draft.
    if any(isinstance(message, ToolMessage) for message in current_turn):
        print("Preparing an evidence-based final answer from collected results.")
        try:
            answer = generate_final_answer(llm, history, today)
        except Exception as error:
            print(f"Final answer generation failed: {error}")
            answer = "I collected information, but could not prepare an answer. Please try again."
        return {"messages": [AIMessage(content=answer)]}

    answer = extract_text(response.content)
    if not answer:
        answer = "I could not prepare an answer. Please try again."

    return {"messages": [AIMessage(content=answer)]}
