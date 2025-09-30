#!/usr/bin/env python3
"""
TAIA (Ticket AI Assistant) - Main entry point
Customer support ticket assistant using LangGraph ReAct agent
"""

import sys
from dotenv import load_dotenv
from agent import create_taia_agent, run_agent

# Load environment variables from .env file
load_dotenv()


def main():
    """Main entry point for TAIA."""
    print("🤖 TAIA - Ticket AI Assistant")
    print("=" * 80)
    print("\nInitializing agent...")

    try:
        # Create the agent
        agent = create_taia_agent()
        print("✓ Agent initialized successfully!\n")

        # Example queries from the spec
        example_queries = [
            "I am working on ISSUE-001. Tell me what it is about. Are there any similar issues that have been reported in the past? If yes, advise how I should deal with it based on the comments of the assignees.",
            "Are there any known issues in the new iOS?",
            "This issue is about a failing API endpoint that times out on requests. Which team should handle it?",
        ]

        # Interactive mode or example mode
        if len(sys.argv) > 1 and sys.argv[1] == "--examples":
            # Run example queries
            print("Running example queries from spec.md...\n")
            for i, query in enumerate(example_queries, 1):
                print(f"\n{'#'*80}")
                print(f"EXAMPLE {i} of {len(example_queries)}")
                print(f"{'#'*80}")
                response = run_agent(agent, query)
                print(f"\n🤖 TAIA: {response}\n")
                if i < len(example_queries):
                    input("Press Enter to continue to next example...")

        else:
            # Interactive mode with conversation memory
            print("Interactive mode. Type your query or 'quit' to exit.\n")
            print("Available commands:")
            print("  - Type your question naturally")
            print("  - 'examples' - Run the example queries from spec.md")
            print("  - '/new' - Start a new conversation (clear memory)")
            print("  - 'quit' or 'exit' - Exit the program\n")
            print("💡 Conversation memory is enabled - you can ask follow-up questions!\n")

            # Thread ID for the conversation session
            thread_id = "interactive-session"

            while True:
                try:
                    query = input("\n👤 You: ").strip()

                    if not query:
                        continue

                    if query.lower() in ["quit", "exit"]:
                        print("\nGoodbye! 👋")
                        break

                    if query.lower() == "/new":
                        # Generate a new thread ID to start fresh conversation
                        import time
                        thread_id = f"interactive-session-{int(time.time())}"
                        print("\n✨ Started a new conversation. Previous context cleared.\n")
                        continue

                    if query.lower() == "examples":
                        # Use a separate thread for examples
                        example_thread = "examples-session"
                        for i, example_query in enumerate(example_queries, 1):
                            print(f"\n{'#'*80}")
                            print(f"EXAMPLE {i} of {len(example_queries)}")
                            print(f"{'#'*80}")
                            response = run_agent(agent, example_query, thread_id=example_thread)
                            print(f"\n🤖 TAIA: {response}\n")
                            if i < len(example_queries):
                                cont = input("Press Enter to continue (or 'skip' to return)...").strip()
                                if cont.lower() == "skip":
                                    break
                        continue

                    # Run the agent with the user's query (with memory)
                    response = run_agent(agent, query, thread_id=thread_id)
                    print(f"\n🤖 TAIA: {response}\n")

                except KeyboardInterrupt:
                    print("\n\nGoodbye! 👋")
                    break
                except Exception as e:
                    print(f"\n❌ Error: {e}\n")
                    continue

    except ValueError as e:
        print(f"\n❌ Configuration Error: {e}")
        print("\nPlease ensure the following environment variables are set:")
        print("  - OPENAI_API_KEY (required)")
        print("  - TAVILY_API_KEY (required for web search)")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
