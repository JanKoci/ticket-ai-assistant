"""Vector DB tool for querying issues from Qdrant."""

from typing import Annotated, Optional
from langchain_core.tools import tool
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


# Initialize clients (will be shared across tool calls)
_qdrant_client: Optional[QdrantClient] = None
_embedding_model: Optional[SentenceTransformer] = None


def get_qdrant_client(host: str = "localhost", port: int = 6333) -> QdrantClient:
    """Get or create Qdrant client singleton."""
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(host=host, port=port)
    return _qdrant_client


def get_embedding_model() -> SentenceTransformer:
    """Get or create embedding model singleton."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    return _embedding_model


@tool
def search_similar_issues(
    query: Annotated[str, "The search query to find similar issues. Can be a description of the problem or keywords."],
    limit: Annotated[int, "Maximum number of similar issues to return"] = 5
) -> str:
    """
    Search for similar issues in the vector database using semantic search.

    Use this tool to find past issues that are similar to a given problem description.
    Returns issue details including title, description, status, assignee, and comments.
    """
    try:
        client = get_qdrant_client()
        model = get_embedding_model()

        # Create embedding for the query
        query_vector = model.encode(query).tolist()

        # Search in Qdrant
        results = client.search(
            collection_name="issues",
            query_vector=query_vector,
            limit=limit
        )

        if not results:
            return "No similar issues found."

        # Format results
        output = []
        for idx, hit in enumerate(results, 1):
            payload = hit.payload
            score = hit.score

            issue_text = f"""
Issue #{idx} (Similarity: {score:.2f}):
- ID: {payload.get('issue_id')}
- Title: {payload.get('title')}
- Description: {payload.get('description')}
- Status: {payload.get('status')}
- Affected Versions: {', '.join(payload.get('affected_versions', []))}
- Fixed In: {payload.get('fixed_in_version', 'N/A')}
- Assignee: {payload.get('assignee')}
- Created: {payload.get('created_date')}
"""

            # Add comments if available
            comments = payload.get('comments', [])
            if comments:
                issue_text += "- Comments:\n"
                for comment in comments:
                    author = comment.get('author', 'Unknown')
                    message = comment.get('message', '')
                    issue_text += f"  * {author}: {message}\n"

            output.append(issue_text)

        return "\n".join(output)

    except Exception as e:
        return f"Error searching for similar issues: {str(e)}"


@tool
def lookup_issue_by_id(
    issue_id: Annotated[str, "The issue ID to look up (e.g., 'ISSUE-001')"]
) -> str:
    """
    Look up a specific issue by its ID in the vector database.

    Use this tool when you need to retrieve detailed information about a specific issue.
    Returns the full issue details including title, description, status, versions, assignee, and comments.
    """
    try:
        client = get_qdrant_client()

        # Search for the issue by ID in the payload
        results = client.scroll(
            collection_name="issues",
            scroll_filter={
                "must": [
                    {
                        "key": "issue_id",
                        "match": {"value": issue_id}
                    }
                ]
            },
            limit=1
        )

        points = results[0]  # scroll returns (points, next_page_offset)

        if not points:
            return f"Issue {issue_id} not found in the database."

        payload = points[0].payload

        # Format the issue details
        output = f"""
Issue Details for {issue_id}:
- Title: {payload.get('title')}
- Description: {payload.get('description')}
- Status: {payload.get('status')}
- Affected Versions: {', '.join(payload.get('affected_versions', []))}
- Fixed In: {payload.get('fixed_in_version', 'N/A')}
- Assignee: {payload.get('assignee')}
- Created: {payload.get('created_date')}
"""

        # Add comments if available
        comments = payload.get('comments', [])
        if comments:
            output += "\nComments:\n"
            for comment in comments:
                author = comment.get('author', 'Unknown')
                message = comment.get('message', '')
                output += f"  * {author}: {message}\n"

        return output.strip()

    except Exception as e:
        return f"Error looking up issue {issue_id}: {str(e)}"