"""Tavily Search tool for web search capabilities."""

import os
from typing import Annotated, Optional
from langchain_core.tools import tool
from tavily import TavilyClient


# Singleton client
_tavily_client: Optional[TavilyClient] = None


def get_tavily_client() -> TavilyClient:
    """Get or create Tavily client singleton."""
    global _tavily_client
    if _tavily_client is None:
        api_key = os.environ.get("TAVILY_API_KEY")
        if not api_key:
            raise ValueError(
                "TAVILY_API_KEY environment variable is not set. "
                "Get your API key from https://tavily.com/"
            )
        _tavily_client = TavilyClient(api_key=api_key)
    return _tavily_client


@tool
def search_web(
    query: Annotated[str, "The search query to look up on the web"],
    max_results: Annotated[int, "Maximum number of search results to return"] = 5
) -> str:
    """
    Search the web for information using Tavily Search API.

    Use this tool to find external information such as:
    - Known issues with operating systems, browsers, or third-party software
    - Recent updates or changes that might affect the product
    - General technical information or solutions to common problems
    - Industry best practices or documentation

    Returns search results with titles, snippets, and URLs.
    """
    try:
        client = get_tavily_client()

        # Perform the search
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth="basic"  # Use "advanced" for more comprehensive results
        )

        results = response.get("results", [])

        if not results:
            return f"No web search results found for query: '{query}'"

        # Format the results
        output = [f"Web search results for: '{query}'\n"]

        for idx, result in enumerate(results, 1):
            title = result.get("title", "No title")
            url = result.get("url", "No URL")
            content = result.get("content", "No description available")

            output.append(f"""
Result #{idx}:
Title: {title}
URL: {url}
Summary: {content}
""")

        return "\n".join(output).strip()

    except ValueError as e:
        # API key not set
        return f"Configuration error: {str(e)}"
    except Exception as e:
        return f"Error performing web search: {str(e)}"