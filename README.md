# TAIA - Ticket AI Assistant

This is a PoC of an intelligent customer support ticket assistant built with LangGraph and OpenAI. TAIA helps support engineers by providing ticket insights, finding similar past issues, routing tickets to appropriate teams, and searching external information sources.

## Features

- 🔍 **Issue Lookup**: Query specific issues by ID from a vector database
- 🎯 **Semantic Search**: Find similar past issues using AI-powered similarity search
- 👥 **Smart Team Routing**: Automatically assign tickets to the right team (Backend, Frontend, Mobile App, or Security)
- 🌐 **Web Search**: Search external sources for known bugs, OS updates, and technical information
- 💬 **Conversation Memory**: Multi-turn conversations with context preservation
- 🤖 **ReAct Agent**: Intelligent reasoning and action workflow powered by GPT-4o

## Architecture

- **Framework**: LangGraph for agent orchestration
- **LLM**: GPT-4o (main agent), GPT-4o-mini (team routing)
- **Vector Database**: Qdrant for semantic search
- **Embeddings**: SentenceTransformer (all-MiniLM-L6-v2)
- **Memory**: In-memory conversation history with thread management

## Quick Start

### Prerequisites

- Python 3.12+
- Docker (for Qdrant)
- OpenAI API key
- Tavily API key (for web search)

### Installation

1. **Clone and setup**
   ```bash
   cd taia
   uv venv
   uv sync
   ```

2. **Configure API keys**
   ```bash
   cp .env.example .env
   # Edit .env and add your keys:
   # OPENAI_API_KEY=your_openai_key
   # TAVILY_API_KEY=your_tavily_key
   ```

3. **Start Qdrant vector database**
   ```bash
   docker run -p 6333:6333 qdrant/qdrant
   ```

4. **Load sample data**
   ```bash
   uv run python prepare_sample_data.py
   ```

5. **Run the assistant**
   ```bash
   uv run python main.py
   ```

## Usage

### Interactive Mode

Start the assistant and ask questions naturally:

```bash
uv run python main.py
```

**Example queries:**
- "Tell me about ISSUE-001. Are there similar issues?"
- "Find issues related to login problems on Safari"
- "Which team should handle an API timeout issue?"
- "Are there any known issues with the new iOS version?"

**Commands:**
- Type your question naturally
- `/new` - Start a new conversation (clear memory)
- `examples` - Run example queries from spec
- `quit` or `exit` - Exit the program

## How It Works

TAIA uses a **ReAct (Reasoning + Acting)** workflow:

1. **User Query** → Agent receives your question
2. **Reasoning** → Agent decides which tools to use
3. **Action** → Agent calls appropriate tools:
   - `lookup_issue_by_id` - Get specific issue details
   - `search_similar_issues` - Find related past issues
   - `route_issue_to_team` - Determine responsible team
   - `search_web` - Search external sources
4. **Observation** → Agent analyzes tool results
5. **Response** → Agent provides comprehensive answer

The agent can chain multiple tools and remember conversation context for follow-up questions.

## Team Routing

TAIA intelligently routes issues to teams based on detailed descriptions:

- **Backend Team**: APIs, databases, server-side logic, authentication
- **Frontend Team**: Web UI, browser compatibility, CSS/JavaScript
- **Mobile App Team**: iOS/Android apps, mobile features, device issues
- **Security Team**: Vulnerabilities, encryption, compliance, access control

## Sample Data

The system includes 12 sample support tickets covering various scenarios:
- Login crashes, authentication issues
- Performance problems (slow queries, dashboard loading)
- File upload failures
- Mobile app crashes
- Notification settings
- Billing display issues
- And more...

## Ticket Schema

Tickets are stored with the following structure:
```json
{
  "id": "ISSUE-001",
  "title": "Login page crashes on mobile Safari",
  "description": "Users report that the login page becomes unresponsive...",
  "status": "resolved|in_progress|open",
  "affected_versions": ["1.2.1", "1.2.2"],
  "fixed_in_version": "1.3.0",
  "created_date": "2024-08-15",
  "assignee": "sarah.johnson",
  "comments": [
    { "author": "sarah.johnson", "message": "Unhandled promise rejection..." }
  ]
}
```

## Project Structure

```
taia/
├── agent.py                    # ReAct agent with LangGraph
├── main.py                     # CLI entry point
├── prepare_sample_data.py      # Data loading script
├── sample_issues.json          # 12 sample tickets
├── tools/                      # Agent tools
│   ├── vector_db_tool.py      # Qdrant lookup & search
│   ├── team_router_tool.py    # LLM-based team routing
│   └── tavily_search_tool.py  # Web search
├── .env.example               # API key template
└── pyproject.toml            # Dependencies
```