import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq


# Load environment variables
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def get_llm():
    """
    Create and return the Groq LLM.
    """

    api_key = os.getenv("GROQ_API_KEY")
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    llm = ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=0.2,
        max_retries=2,
        reasoning_format="hidden"
    )

    return llm


if __name__ == "__main__":

    try:
        llm = get_llm()

        response = llm.invoke(
            "Hello! Introduce yourself in two sentences."
        )

        print("\nGroq connection successful!")
        print("\nAI Response:")
        print(response.content)

    except Exception as error:
        print("Groq connection failed!")
        print("Error:", error)