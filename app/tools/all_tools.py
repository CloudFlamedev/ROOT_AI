"""External tools available to Root AI."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_tavily import TavilyExtract, TavilySearch


# Load the project's environment variables.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


# Wikipedia: general knowledge and background information.
wikipedia_tool = WikipediaQueryRun(
    name="wikipedia_search",
    description=(
        "Search Wikipedia for specific encyclopedic information, "
        "historical facts, people, places, and organisations. "
        "Use this when additional background research is needed. "
        "Do not use for basic definitions or common technical concepts."
    ),
    api_wrapper=WikipediaAPIWrapper(
        top_k_results=2,
        doc_content_chars_max=1500,
    ),
)


# arXiv: academic and technical research papers.
arxiv_tool = ArxivQueryRun(
    name="arxiv_search",
    description=(
        "Search arXiv for academic papers and technical research, especially "
        "artificial intelligence, machine learning, and computer science. "
        "Use this when the user asks for research papers or scientific work."
    ),
    api_wrapper=ArxivAPIWrapper(
        top_k_results=3,
        doc_content_chars_max=1800,
    ),
)


# Tavily tools are enabled only when an API key is available.
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

TOOLS = [wikipedia_tool, arxiv_tool]

if TAVILY_API_KEY:
    # Search the web. Prefer original sources over secondary summaries.
    tavily_search_tool = TavilySearch(
        name="tavily_search",
        description=(
            "Search the web for current information and recent developments. "
            "Prioritize original sources such as official company websites, "
            "technical documentation, research papers, government websites, "
            "and standards organisations. "
            "For AI and technology research, use include_domains to prioritize "
            "relevant official sources. "
            "For Agentic AI, consider openai.com, anthropic.com, "
            "blog.google, developers.googleblog.com, langchain.com, "
            "microsoft.com, metr.org, and linuxfoundation.org. "
            "Avoid SEO blogs and articles that only repeat other sources. "
            "Return relevant URLs and publication dates."
        ),
        max_results=5,
        topic="general",
        search_depth="advanced",
        include_answer=False,
        include_raw_content=False,
    )

    # Read the actual content of pages found by Tavily Search.
    tavily_extract_tool = TavilyExtract(
        name="tavily_extract",
        description=(
            "Read the actual content of webpages. Use this after Tavily Search. "
            "Pass up to 3 exact URLs returned by Tavily Search. Use the extracted "
            "page content to check dates, product names, versions, statistics, "
            "and announcements. Do not invent or change facts that are not "
            "supported by the extracted content."
        ),
        extract_depth="basic",
        format="markdown",
        include_images=False,
    )

    TOOLS = [
        tavily_search_tool,
        tavily_extract_tool,
        wikipedia_tool,
        arxiv_tool,
    ]
else:
    tavily_search_tool = None
    tavily_extract_tool = None
    print("TAVILY_API_KEY is missing. Tavily Search and Extract are disabled.")


# Keep this list available for nodes.py and LangGraph's ToolNode.
