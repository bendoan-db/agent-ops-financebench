# Pytest configuration for sec_research_agent.
# Add fixtures here as needed (e.g., a databricks-connect Spark session for integration tests).

import sys
from pathlib import Path

# Agent modules import each other by bare name (graph, tools, retrieval), as they
# do when the app runs from src/agents/default; mirror that layout for tests.
AGENT_DIR = Path(__file__).resolve().parents[1] / "src" / "agents" / "default"
for path in (AGENT_DIR / "eval", AGENT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
