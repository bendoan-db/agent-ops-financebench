"""Tool selection for the default agent.

Each agent picks which tools to use. Edit this file to
customize which tools this agent has access to.
"""


import json
import logging

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.store.base import BaseStore

from retrieval import get_filings_catalog, search_filings

logger = logging.getLogger(__name__)


def sec_filings_tools() -> list:
    """Retrieval tools over the SEC filings Vector Search index (see retrieval.py)."""

    @tool(parse_docstring=True)
    def search_sec_filings(
        query: str,
        company: str | None = None,
        fiscal_years: list[int] | None = None,
        filing_types: list[str] | None = None,
        num_results: int = 8,
    ) -> str:
        """Search SEC filings (10-K, 10-Q, 8-K, earnings releases) for passages relevant to a question.

        Scope the search with company and fiscal_years whenever the question names them:
        filings repeat similar language every year, so unscoped searches mix up years and companies.

        Args:
            query: What to find, phrased like the passage you expect, e.g. "consolidated statement of cash flows purchases of property plant and equipment". Name the statement or line item rather than restating the question.
            company: Company name, e.g. "3M", "Johnson & Johnson", "AMD". Use list_sec_filings if a name isn't found.
            fiscal_years: Fiscal years of the filings to search, e.g. [2018] or [2021, 2022]. The FY2018 10-K is labeled 2018 and also contains prior-year comparatives.
            filing_types: Optional restriction to filing types: "10-K", "10-Q", "8-K", "EARNINGS", "ANNUAL REPORT".
            num_results: Number of passages to return, 1-20.
        """
        file_names = None
        note = ""
        if company or fiscal_years or filing_types:
            try:
                filings, problem = get_filings_catalog().select(company, fiscal_years, filing_types)
            except Exception as e:  # catalog unavailable: degrade to an unscoped search
                logger.warning("Filings catalog unavailable, searching unscoped: %s", e)
                note = "Note: the filings catalog was unavailable, so this search was NOT scoped.\n"
            else:
                if problem:
                    return problem
                file_names = [f.file_name for f in filings]

        docs = search_filings(query, file_names, num_results)
        if not docs:
            scope = f" in {', '.join(file_names)}" if file_names else ""
            return (
                f"No indexed passages found{scope}. Some filings in the catalog failed "
                "ingestion and have no indexed text; try other fiscal years or filing types, "
                "or say the information isn't available."
            )

        scope = f"Searched: {', '.join(sorted(file_names))}\n" if file_names else "Searched: all filings\n"
        passages = [
            f"[{i}] {d.metadata.get('file_name')} (chunk {d.metadata.get('chunk_id')})\n{d.page_content}"
            for i, d in enumerate(docs, 1)
        ]
        return note + scope + "\n\n---\n\n".join(passages)

    @tool(parse_docstring=True)
    def list_sec_filings(company: str | None = None) -> str:
        """List the SEC filings available to search.

        Use this to find how a company is named in the corpus, or which fiscal years and
        filing types exist for it, before calling search_sec_filings.

        Args:
            company: Company to list filings for. Omit to list every company with its coverage.
        """
        catalog = get_filings_catalog()
        if not company:
            return "Companies in the corpus:\n" + catalog.summary()
        filings, problem = catalog.select(company)
        if problem:
            return problem
        return f"Filings for '{company}':\n" + "\n".join(f"- {f.describe()}" for f in filings)

    return [search_sec_filings, list_sec_filings]


def memory_tools() -> list:
    """Long-term memory tools backed by the Lakebase AsyncDatabricksStore.

    Each tool reads the store and user_id from the request config
    (config["configurable"]), which agent.py populates per request. Memories are
    namespaced per user, so one user never sees another's facts.
    """

    @tool
    async def get_user_memory(query: str, config: RunnableConfig) -> str:
        """Search for relevant information about the user from long-term memory."""
        store: BaseStore | None = config.get("configurable", {}).get("store")
        if not store:
            return "Memory not available - store not configured."

        user_id = config.get("configurable", {}).get("user_id")
        if not user_id:
            return "Memory not available - no user_id provided."

        namespace = ("user_memories", user_id.replace(".", "-"))
        results = await store.asearch(namespace, query=query, limit=5)
        if not results:
            return "No memories found for this user."

        memory_items = [f"- [{item.key}]: {json.dumps(item.value)}" for item in results]
        return f"Found {len(results)} relevant memories:\n" + "\n".join(memory_items)

    @tool
    async def save_user_memory(memory_key: str, memory_data_json: str, config: RunnableConfig) -> str:
        """Save information about the user to long-term memory.

        memory_data_json must be a JSON object (e.g. '{"favorite_color": "blue"}').
        """
        store: BaseStore | None = config.get("configurable", {}).get("store")
        if not store:
            return "Cannot save memory - store not configured."

        user_id = config.get("configurable", {}).get("user_id")
        if not user_id:
            return "Cannot save memory - no user_id provided."

        namespace = ("user_memories", user_id.replace(".", "-"))
        try:
            memory_data = json.loads(memory_data_json)
            if not isinstance(memory_data, dict):
                return f"Failed: memory_data must be a JSON object, not {type(memory_data).__name__}"
            await store.aput(namespace, memory_key, memory_data)
            return f"Successfully saved memory '{memory_key}' for user."
        except json.JSONDecodeError as e:
            return f"Failed to save memory: Invalid JSON - {e}"

    @tool
    async def delete_user_memory(memory_key: str, config: RunnableConfig) -> str:
        """Delete a specific memory from the user's long-term memory."""
        store: BaseStore | None = config.get("configurable", {}).get("store")
        if not store:
            return "Cannot delete memory - store not configured."

        user_id = config.get("configurable", {}).get("user_id")
        if not user_id:
            return "Cannot delete memory - no user_id provided."

        namespace = ("user_memories", user_id.replace(".", "-"))
        await store.adelete(namespace, memory_key)
        return f"Successfully deleted memory '{memory_key}' for user."

    return [get_user_memory, save_user_memory, delete_user_memory]


def get_tools() -> list:
    """Return the tools available to this agent."""
    tools = sec_filings_tools()

    tools.extend(memory_tools())

    return tools
