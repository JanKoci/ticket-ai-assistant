#!/usr/bin/env python3
"""
Script to load issues from sample_issues.json into a Qdrant vector database.
Creates embeddings using SentenceTransformer with all-MiniLM-L6-v2 model.
"""

import json
import uuid
from typing import List, Dict, Any
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer


def load_issues_from_json(file_path: str = "sample_issues.json") -> List[Dict[str, Any]]:
    """Load issues from JSON file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            issues = json.load(f)
        print(f"Loaded {len(issues)} issues from {file_path}")
        return issues
    except FileNotFoundError:
        print(f"Error: File {file_path} not found")
        return []
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}")
        return []


def create_content_for_embedding(issue: Dict[str, Any]) -> str:
    """Create content string from issue title, description, and comments."""
    title = issue.get('title', '')
    description = issue.get('description', '')

    # Include comments in the embedding content
    comments = issue.get('comments', [])
    comment_text = ' '.join([f"{c.get('author', '')}: {c.get('message', '')}" for c in comments])

    if comment_text:
        return f"{title}: {description} Comments: {comment_text}"
    return f"{title}: {description}"


def initialize_qdrant_client(host: str = "localhost", port: int = 6333) -> QdrantClient:
    """Initialize Qdrant client."""
    try:
        client = QdrantClient(host=host, port=port)
        print(f"Connected to Qdrant at {host}:{port}")
        return client
    except Exception as e:
        print(f"Error connecting to Qdrant: {e}")
        print("Make sure Qdrant is running. You can start it with Docker:")
        print("docker run -p 6333:6333 qdrant/qdrant")
        raise


def create_collection(client: QdrantClient, collection_name: str, vector_size: int) -> None:
    """Create or recreate the issues collection."""
    try:
        # Delete collection if it exists
        collections = client.get_collections().collections
        if any(c.name == collection_name for c in collections):
            client.delete_collection(collection_name)
            print(f"Deleted existing collection: {collection_name}")

        # Create new collection
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
        )
        print(f"Created collection: {collection_name}")
    except Exception as e:
        print(f"Error creating collection: {e}")
        raise


def prepare_points(issues: List[Dict[str, Any]], embeddings: List[List[float]]) -> List[PointStruct]:
    """Prepare points for insertion into Qdrant."""
    points = []

    for i, (issue, embedding) in enumerate(zip(issues, embeddings)):
        # Create unique point ID
        point_id = str(uuid.uuid4())

        # Prepare payload with all metadata
        payload = {
            "issue_id": issue.get("id"),
            "title": issue.get("title"),
            "description": issue.get("description"),
            "status": issue.get("status"),
            "affected_versions": issue.get("affected_versions", []),
            "fixed_in_version": issue.get("fixed_in_version"),
            "created_date": issue.get("created_date"),
            "assignee": issue.get("assignee"),
            "comments": issue.get("comments", [])
        }

        point = PointStruct(
            id=point_id,
            vector=embedding,
            payload=payload
        )
        points.append(point)

    return points


def main():
    """Main function to load issues and store them in Qdrant."""
    print("Starting issue data preparation...")

    # Load issues from JSON
    issues = load_issues_from_json()
    if not issues:
        print("No issues to process. Exiting.")
        return

    # Initialize embedding model
    print("Loading SentenceTransformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Model loaded successfully")

    # Create content for embeddings
    print("Creating content for embeddings...")
    contents = [create_content_for_embedding(issue) for issue in issues]

    # Generate embeddings
    print("Generating embeddings...")
    embeddings = model.encode(contents)
    print(f"Generated {len(embeddings)} embeddings with dimension {len(embeddings[0])}")

    # Initialize Qdrant client
    client = initialize_qdrant_client()

    # Create collection
    collection_name = "issues"
    vector_size = len(embeddings[0])
    create_collection(client, collection_name, vector_size)

    # Prepare points
    print("Preparing points for insertion...")
    points = prepare_points(issues, embeddings.tolist())

    # Insert points into collection
    print(f"Inserting {len(points)} points into collection...")
    client.upsert(
        collection_name=collection_name,
        points=points
    )

    # Verify insertion
    collection_info = client.get_collection(collection_name)
    print(f"Collection info: {collection_info.points_count} points stored")

    print("✅ Issue data preparation completed successfully!")
    print(f"Collection '{collection_name}' now contains {len(points)} issue vectors")

    # Display some sample data
    print("\nSample issue contents:")
    for i, content in enumerate(contents[:3]):
        print(f"{i+1}. {content[:100]}...")


if __name__ == "__main__":
    main()