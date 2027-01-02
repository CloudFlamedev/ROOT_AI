import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_groq import ChatGroq


# Load environment variables
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_MAX_OUTPUT_TOKENS = 1200
DEFAULT_REASONING_EFFORT = "low"
VALID_REASONING_EFFORTS = {"low", "medium", "high"}


def _get_positive_int_env(name: str, default: int) -> int:
    """Read a positive integer from env, falling back safely to default."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default


def get_max_output_tokens() -> int:
    """Return the configured completion token cap (reasoning + visible output)."""
    return _get_positive_int_env("MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS)


def get_llm(max_output_tokens: Optional[int] = None) -> ChatGroq:
    """Create and return the configured Groq ChatGroq client.

    For Groq GPT-OSS reasoning models:
    - ``include_reasoning=False`` is passed once via ``model_kwargs`` (no Pydantic
      warning and no duplicate parameter error).
    - ``reasoning_format`` is intentionally left unset (Groq rejects combining
      ``reasoning_format`` with ``include_reasoning``).
    - ``max_completion_tokens`` caps combined reasoning + visible answer tokens
      so requests stay predictable inside Groq's free-tier 8,000 TPM limit.
    """
    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL", DEFAULT_MODEL)

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    output_limit = (
        max_output_tokens
        if max_output_tokens is not None and max_output_tokens > 0
        else get_max_output_tokens()
    )

    effort = os.getenv("GROQ_REASONING_EFFORT", DEFAULT_REASONING_EFFORT).strip().lower()
    if effort not in VALID_REASONING_EFFORTS:
        effort = DEFAULT_REASONING_EFFORT

    return ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=0.2,
        max_retries=2,
        reasoning_effort=effort,
        model_kwargs={
            "include_reasoning": False,
            "max_completion_tokens": output_limit,
        },
    )


if __name__ == "__main__":
    try:
        llm = get_llm()
        response = llm.invoke("Explain what an AI agent is in two sentences.")
        print("\nGroq connection successful!")
        print("\nAI Response:")
        print(response.content)
        print("\nUsage metadata:", getattr(response, "usage_metadata", None))
    except Exception as error:
        print("\nGroq connection failed!")
        print("Error:", error)
