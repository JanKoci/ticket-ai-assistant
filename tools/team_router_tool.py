"""Team Router tool for assigning issues to appropriate teams using LLM."""

import os
from typing import Annotated, Optional
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


# Team descriptions - what each team handles
TEAM_DESCRIPTIONS = {
    "Backend Team": """
Handles server-side application logic, APIs, databases, and data processing.
Responsibilities include:
- RESTful and GraphQL API development and maintenance
- Database design, queries, and optimization
- Server-side business logic and microservices
- Authentication and authorization systems
- Data validation and processing
- Integration with third-party services
- Performance optimization and caching
- Background jobs and queue processing
""",
    "Frontend Team": """
Handles web application user interface and browser-based experiences.
Responsibilities include:
- Web UI development (React, Vue, Angular, etc.)
- HTML, CSS, JavaScript implementation
- Browser compatibility and responsive design
- User experience (UX) and accessibility
- Client-side state management
- Web performance optimization
- Component libraries and design systems
- Desktop web application features
""",
    "Mobile App Team": """
Handles native and cross-platform mobile applications for iOS and Android.
Responsibilities include:
- Native mobile app development (iOS/Android)
- Mobile UI/UX implementation
- Mobile-specific features (camera, GPS, notifications, etc.)
- App store deployment and updates
- Mobile performance optimization
- Device compatibility
- Offline functionality and data sync
- Mobile app crashes and memory issues
""",
    "Security Team": """
Handles security, authentication, privacy, and compliance issues.
Responsibilities include:
- Security vulnerabilities and exploits
- Authentication and authorization problems
- Data encryption and privacy
- GDPR, HIPAA, and compliance issues
- Security audits and penetration testing
- Access control and permissions
- Two-factor authentication (2FA)
- Security patches and updates
- Password policies and reset mechanisms
"""
}


# Singleton LLM instance
_llm_client: Optional[ChatOpenAI] = None


def get_llm_client() -> ChatOpenAI:
    """Get or create LLM client singleton."""
    global _llm_client
    if _llm_client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set")
        _llm_client = ChatOpenAI(
            model="gpt-4o-mini",  # Use mini for faster/cheaper routing
            api_key=api_key,
            temperature=0,
        )
    return _llm_client


@tool
def route_issue_to_team(
    issue_description: Annotated[str, "The issue title and/or description to analyze for team routing"]
) -> str:
    """
    Determine which team should handle a given issue based on its content.

    This tool uses an LLM to analyze the issue description and recommend the most
    appropriate team based on team responsibilities and expertise areas.

    Returns the recommended team (Backend Team, Frontend Team, Mobile App Team, or Security Team) with reasoning.
    """
    try:
        llm = get_llm_client()

        # Build the team information for the prompt
        team_info = "\n\n".join([
            f"**{team}**{description}"
            for team, description in TEAM_DESCRIPTIONS.items()
        ])

        # Create the routing prompt
        prompt = f"""You are a technical triage assistant. Based on the issue description provided, determine which team should handle it.

Available teams and their responsibilities:

{team_info}

Issue to route:
{issue_description}

Analyze the issue and determine the most appropriate team. Consider:
1. The primary nature of the problem (backend, frontend, mobile, or security)
2. Which team's expertise best matches the issue
3. If multiple teams might be involved, identify the primary team

Respond in this exact format:

Recommended Team: [Team Name]

Reasoning: [2-3 sentences explaining why this team is the best fit for this issue]

Additional Notes: [Optional: mention if other teams might need to be involved]"""

        # Call the LLM
        response = llm.invoke(prompt)

        # Extract the content from the response
        if hasattr(response, 'content'):
            return response.content
        return str(response)

    except Exception as e:
        return f"Error routing issue to team: {str(e)}\n\nAvailable teams:\n- Backend Team\n- Frontend Team\n- Mobile App Team\n- Security Team"