"""default — MLflow AgentServer handlers.

This file contains the @invoke/@stream entry points. Graph assembly
and component wiring live in graph.py and tools.py.
"""

import asyncio
import logging
import uuid
from typing import AsyncGenerator

import mlflow
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    to_chat_completions_input,
)

from agent_version import ensure_agent_version
from graph import LLM_ENDPOINT, graph_builder, get_async_checkpointer, get_async_store
from prompt_registry import load_system_prompt
from app.utils import (
    get_session_id,
    get_user_id,
    process_agent_astream_events,
)

logger = logging.getLogger(__name__)
mlflow.langchain.autolog()


@invoke()
async def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Handle synchronous invocation requests."""
    outputs = [
        event.item
        async for event in stream_handler(request)
        if event.type == "response.output_item.done"
    ]
    return ResponsesAgentResponse(output=outputs)


@stream()
async def stream_handler(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """Handle streaming requests."""
    if not isinstance(request, ResponsesAgentRequest):
        request = ResponsesAgentRequest(**request)

    session_id = get_session_id(request)
    if session_id:
        mlflow.update_current_trace(metadata={"mlflow.trace.session": session_id})

    messages = {"messages": to_chat_completions_input([i.model_dump() for i in request.input])}


    # Resolve the system prompt once per request from the prompt registry, so the
    # whole request uses one version even if the alias moves mid-request. Loading
    # inside the trace links the prompt version to it; the tags also record a
    # fallback to the bundled text. Off the event loop: a cache miss (every 60s
    # for aliases) is a registry call.
    prompt = await asyncio.to_thread(load_system_prompt)
    # The agent version (model endpoint + prompt version + code) this request runs
    # as. Linking the trace to it is what lets you ask, for any trace, which model
    # and prompt produced it. Resolved per request because the prompt alias can
    # move without a redeploy; cached, so only a new configuration costs a lookup.
    version = await asyncio.to_thread(ensure_agent_version, LLM_ENDPOINT, prompt)
    trace_tags = {
        "agent_version": version.name,
        "llm_endpoint": LLM_ENDPOINT,
        "system_prompt_source": prompt.source,
    }
    if prompt.version is not None:
        trace_tags["system_prompt_version"] = str(prompt.version)
    mlflow.update_current_trace(tags=trace_tags, model_id=version.model_id)

    # Compile per-request, attaching whichever memory backends are configured.
    # Each backend degrades gracefully to None (agent still answers, no memory).
    configurable = {"system_prompt": prompt.text}
    compile_kwargs = {}

    # Short-term memory: conversation checkpointer keyed by thread_id.
    checkpointer = await get_async_checkpointer()
    if checkpointer:
        compile_kwargs["checkpointer"] = checkpointer
        configurable["thread_id"] = session_id or str(uuid.uuid4())


    # Long-term memory: per-user store surfaced through the memory tools.
    store = await get_async_store()
    if store:
        compile_kwargs["store"] = store
        configurable["store"] = store
        configurable["user_id"] = get_user_id(request)

    compiled = graph_builder.compile(**compile_kwargs)
    config = {"configurable": configurable}


    async for event in process_agent_astream_events(
        compiled.astream(input=messages, config=config, stream_mode=["updates", "messages"])
    ):
        yield event
