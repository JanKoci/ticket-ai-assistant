"""TAIA ReAct Agent using LangGraph."""

import os
from typing import Annotated
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from tools import (
    lookup_issue_by_id,
    search_similar_issues,
    route_issue_to_team,
    search_web,
)


def create_taia_agent():
    """
    Create and configure the TAIA ReAct agent with conversation memory.

    The agent has access to four tools:
    1. lookup_issue_by_id - Look up specific issues by ID
    2. search_similar_issues - Semantic search for similar issues
    3. route_issue_to_team - Determine which team should handle an issue
    4. search_web - Search the web for external information

    Returns:
        Compiled LangGraph agent with memory enabled for multi-turn conversations
    """
    # Get OpenAI API key from environment
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY environment variable is not set. "
            "Get your API key from https://platform.openai.com/"
        )

    # Initialize the LLM
    llm = ChatOpenAI(
        model="gpt-4o",
        api_key=api_key,
        temperature=0,
    )

    # Define the system prompt for the agent
    system_prompt = """You are TAIA (Ticket AI Assistant), a helpful customer support assistant.

Your role is to help support engineers by:
1. Looking up specific issues by ID and finding related issues in the database
2. Searching for similar past issues to provide context and solutions
3. Routing issues to the appropriate team (Backend, Frontend, Mobile App, or Security)
4. Searching the web for external information about known bugs, OS updates, etc.

When responding to queries:
- Be thorough and provide actionable insights
- Reference specific issue IDs when relevant
- Cite assignee comments when providing advice from past issues
- For team routing, explain your reasoning based on the issue content
- For web searches, summarize key findings and include source URLs
- If an issue has been resolved, explain how it was fixed
- If similar issues exist, highlight patterns and common solutions
- Remember context from previous messages in the conversation

Use the tools available to you to gather information before providing your final answer.
Always strive to be helpful, clear, and concise in your responses."""

    # Create the ReAct agent with all tools and memory
    tools = [
        lookup_issue_by_id,
        search_similar_issues,
        route_issue_to_team,
        search_web,
    ]

    # Add memory saver for conversation history
    memory = MemorySaver()

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt,
        checkpointer=memory,  # Enable conversation memory
    )

    return agent


def run_agent(agent, query: str, thread_id: str = "default") -> str:
    """
    Run the agent with a user query and return the final response.

    Args:
        agent: The compiled LangGraph agent
        query: User query/question
        thread_id: Conversation thread ID for memory persistence (default: "default")

    Returns:
        The agent's final response as a string
    """
    # Configuration with thread ID for memory
    config = {"configurable": {"thread_id": thread_id}}

    # Stream the agent's execution
    messages = []
    print(f"\n{'='*80}")
    print(f"Query: {query}")
    print(f"{'='*80}\n")

    for chunk in agent.stream(
        {"messages": [("user", query)]},
        config=config,  # Pass config with thread_id for memory
        stream_mode="values"
    ):
        # Get the latest message
        if "messages" in chunk:
            last_message = chunk["messages"][-1]

            # Print tool calls and responses for transparency
            if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                for tool_call in last_message.tool_calls:
                    print(f"🔧 Calling tool: {tool_call['name']}")
                    print(f"   Args: {tool_call['args']}")
                    print()

            if hasattr(last_message, "content") and last_message.content:
                # Check if this is a tool response or final answer
                if hasattr(last_message, "type") and last_message.type == "tool":
                    print(f"📋 Tool response: {last_message.name}")
                    print(f"   {last_message.content[:200]}...")
                    print()

            messages.append(last_message)

    # Return the final AI message
    final_message = messages[-1]
    if hasattr(final_message, "content"):
        return final_message.content
    return str(final_message)