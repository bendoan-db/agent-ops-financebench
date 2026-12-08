"""default — LangGraph graph assembly.

Composes shared components into a compiled graph.
Edit tools.py to control tool selection.

Retrieval is tool-driven: the model calls search_sec_filings (tools.py /
retrieval.py) with a company / fiscal-year scope, as many times as the question
needs, instead of a fixed pre-retrieval step on the raw question.

The system prompt comes from the MLflow Prompt Registry (prompt_registry.py);
its text is versioned in prompts/system_prompt.md.
"""

import functools
import os
import logging

from langgraph.graph import START, END, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode
from databricks_langchain import ChatDatabricks
from tools import get_tools

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig

from prompt_registry import load_system_prompt


logger = logging.getLogger(__name__)
LLM_ENDPOINT = os.environ.get("LLM_ENDPOINT", "databricks-claude-sonnet-4-5")



# --- Nodes ---

@functools.lru_cache(maxsize=1)
def _llm_with_tools():
    """One client per process. Building ChatDatabricks per call re-resolves
    credentials every time (a CLI token lookup locally, an OAuth exchange in
    Apps), which adds latency and, under concurrent load, auth failures."""
    llm = ChatDatabricks(endpoint=LLM_ENDPOINT)
    tools = get_tools()
    return llm.bind_tools(tools) if tools else llm


def agent_node(state: MessagesState, config: RunnableConfig) -> dict:
    """Call the LLM with tools bound.

    The system prompt is resolved once per request by agent.py and passed in
    config["configurable"]["system_prompt"]; when the graph is invoked directly
    it's loaded here. It's prepended per call rather than stored in state, so
    it's never duplicated in checkpointed conversation history.
    """
    system_prompt = (config.get("configurable") or {}).get("system_prompt") or load_system_prompt().text
    response = _llm_with_tools().invoke([SystemMessage(content=system_prompt), *state["messages"]])
    return {"messages": [response]}


def should_continue(state: MessagesState) -> str:
    """Route to tool_node if the last message has tool calls, otherwise end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tool_node"
    return END


# --- Lakebase (Autoscaling) short-term memory: conversation checkpointer ---

# Reused across requests. databricks-langchain's AsyncCheckpointSaver is a thin
# AsyncPostgresSaver subclass backed by a Lakebase connection pool that mints and
# rotates short-lived Lakebase OAuth credentials on each physical connection, so
# the saver is safe to keep open — no per-request reconnection is needed.
_checkpointer = None
_checkpointer_ready = False


async def get_async_checkpointer():
    """Return a process-wide AsyncCheckpointSaver bound to the Lakebase endpoint.

    Returns None (agent runs without short-term memory) if LAKEBASE_ENDPOINT is
    unset or the connection fails.
    """
    global _checkpointer, _checkpointer_ready

    endpoint = os.environ.get("LAKEBASE_ENDPOINT")
    if not endpoint:
        return None

    try:
        from databricks_langchain import AsyncCheckpointSaver

        if _checkpointer is None:
            # Build and open on a local first; only publish to the module global
            # after __aenter__() succeeds. Otherwise a transient failure (e.g. a
            # scale-to-zero endpoint waking up) would leave a half-open object in
            # _checkpointer that every later request reuses without ever opening
            # its pool — permanently disabling memory until the process restarts.
            candidate = AsyncCheckpointSaver(autoscaling_endpoint=endpoint)
            # Open the underlying Lakebase pool (what `async with` does under the
            # hood) and keep it open for the process lifetime.
            await candidate.__aenter__()
            _checkpointer = candidate
        if not _checkpointer_ready:
            await _checkpointer.setup()
            _checkpointer_ready = True
            logger.info(f"Lakebase checkpointer connected to {endpoint}")
        return _checkpointer
    except Exception as e:
        logger.warning(f"Failed to connect to Lakebase ({endpoint}): {e}. Running without short-term memory.")
        return None


# --- Lakebase (Autoscaling) long-term memory: per-user semantic store ---

# AsyncDatabricksStore persists durable, per-user facts and supports semantic
# search via a Databricks embedding endpoint. Exposed to the agent through the
# get_user_memory / save_user_memory / delete_user_memory tools (see tools.py),
# which read this store from the request config. Kept open across requests.
_store = None
_store_ready = False


async def get_async_store():
    """Return a process-wide AsyncDatabricksStore bound to the Lakebase endpoint.

    Returns None (agent runs without long-term memory) if LAKEBASE_ENDPOINT is
    unset or the connection fails.
    """
    global _store, _store_ready

    endpoint = os.environ.get("LAKEBASE_ENDPOINT")
    if not endpoint:
        return None

    try:
        from databricks_langchain import AsyncDatabricksStore

        embedding_endpoint = os.environ.get("DATABRICKS_EMBEDDING_ENDPOINT", "databricks-gte-large-en")
        if _store is None:
            # Build and open on a local first; only publish to the module global
            # after __aenter__() succeeds. Otherwise a transient failure (e.g. a
            # scale-to-zero endpoint waking up) would leave a half-open object in
            # _store that every later request reuses without ever opening its
            # pool — permanently disabling memory until the process restarts.
            candidate = AsyncDatabricksStore(
                autoscaling_endpoint=endpoint,
                embedding_endpoint=embedding_endpoint,
                embedding_dims=1024,  # databricks-gte-large-en
            )
            await candidate.__aenter__()
            _store = candidate
        if not _store_ready:
            await _store.setup()
            _store_ready = True
            logger.info(f"Lakebase long-term store connected to {endpoint}")
        return _store
    except Exception as e:
        logger.warning(f"Failed to connect to Lakebase store ({endpoint}): {e}. Running without long-term memory.")
        return None


# --- Graph ---

def build_graph():
    tools = get_tools()
    builder = StateGraph(MessagesState)

    builder.add_node("agent", agent_node)
    if tools:
        builder.add_node("tool_node", ToolNode(tools))

    builder.add_edge(START, "agent")

    if tools:
        builder.add_conditional_edges("agent", should_continue, {"tool_node": "tool_node", END: END})
        builder.add_edge("tool_node", "agent")
    else:
        builder.add_edge("agent", END)

    return builder


# Export builder for per-request compilation with checkpointer
graph_builder = build_graph()

# Compiled graph without checkpointer (used at startup, fallback)
graph = graph_builder.compile()
