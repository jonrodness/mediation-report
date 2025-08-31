from typing import Any, List
from operator import itemgetter

from app.models import ReportOutput
from app.tools.vector_store_tools import create_chunk_retriever_tool, create_doc_retriever_tool
from llama_index.core import SummaryIndex, VectorStoreIndex
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.llms.structured_llm import StructuredLLM
from llama_index.core.memory import Memory
from llama_index.core.llms import ChatMessage
from llama_index.core.tools.types import BaseTool
from llama_index.core.tools import ToolSelection
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import CompactAndRefine
from llama_index.core.workflow import (
    Workflow,
    Event,
    StartEvent,
    StopEvent,
    Context,
    step,
)


class InputEvent(Event):
    input: List[ChatMessage]


class ChunkRetrievalEvent(Event):
    tool_call: ToolSelection


class DocRetrievalEvent(Event):
    tool_call: ToolSelection


class ReportGenerationEvent(Event):
    pass


class ReportGenerationAgent(Workflow):
    """Report generation agent."""

    def __init__(
        self,
        chunk_retriever_tool: BaseTool,
        doc_retriever_tool: BaseTool,
        paper_summary_indexes: dict[str, SummaryIndex],
        vector_index: VectorStoreIndex,
        llm: FunctionCallingLLM | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # Create tools bound to the specific indexes
        self.chunk_retriever_tool = chunk_retriever_tool
        self.doc_retriever_tool = doc_retriever_tool
        self.paper_summary_indexes = paper_summary_indexes
        self.vector_index = vector_index

        self.llm = llm
        assert self.llm.metadata.is_function_calling_model
        self.summarizer = CompactAndRefine(llm=self.llm)

        self.report_gen_sllm = self.llm
        self.report_gen_summarizer = CompactAndRefine(
            llm=self.report_gen_sllm, output_cls=ReportOutput
        )

    @step
    async def prepare_chat_history(self, ctx: Context, ev: StartEvent) -> InputEvent:
        await ctx.store.set("stored_chunks", [])
        await ctx.store.set("query", ev.input)

        if not await ctx.store.get("sources", default=None):
            await ctx.store.set("sources", [])

        memory = await ctx.store.get("memory", default=None)
        if not memory:
            memory = Memory.from_defaults(token_limit=30000)
            await ctx.store.set("memory", memory)

        # get user input
        user_input = ev.input
        user_msg = ChatMessage(role="user", content=user_input)
        await memory.aput(user_msg)

        # save memory
        await ctx.store.set("memory", memory)

        # get chat history
        chat_history = await memory.aget()
        return InputEvent(input=chat_history)

    @step
    async def handle_llm_input(
        self, ctx: Context, ev: InputEvent
    ) -> ChunkRetrievalEvent | DocRetrievalEvent | ReportGenerationEvent | StopEvent:
        chat_history = ev.input

        chat_history_with_system_prompt = [
            ChatMessage(
                role="system",
                content="You are a research assistant that needs to gather information for a report. Your tools are a chunk retriever and a document retriever. You will be given a query and you will need to use your tools to gather information. You will then need to synthesize a report based on the information you have gathered.",
            ),
            *chat_history,
        ]

        response = await self.llm.achat_with_tools(
            [self.chunk_retriever_tool, self.doc_retriever_tool],
            chat_history=chat_history_with_system_prompt,
        )

        async with ctx.store.edit_state() as state:
            await state.memory.aput(response.message)

        tool_calls = self.llm.get_tool_calls_from_response(
            response, error_on_no_tool_call=False
        )
        if not tool_calls:
            # all the content should be stored in the context, so just pass along input
            return ReportGenerationEvent(input=ev.input)

        for tool_call in tool_calls:
            if tool_call.tool_name == self.chunk_retriever_tool.metadata.name:
                return ChunkRetrievalEvent(tool_call=tool_call)
            elif tool_call.tool_name == self.doc_retriever_tool.metadata.name:
                return DocRetrievalEvent(tool_call=tool_call)
            else:
                return StopEvent(result={"response": "Invalid tool."})

    @step
    async def handle_retrieval(
        self, ctx: Context, ev: ChunkRetrievalEvent | DocRetrievalEvent
    ) -> InputEvent:
        """Handle retrieval.

        Store retrieved chunks, and go back to agent reasoning loop.

        """
        query = ev.tool_call.tool_kwargs["query"]
        if isinstance(ev, ChunkRetrievalEvent):
            retrieved_chunks = self.chunk_retriever_tool(query).raw_output
        else:
            retrieved_chunks = self.doc_retriever_tool(query).raw_output

        async with ctx.store.edit_state() as state:
            stored_chunks = state.get("stored_chunks", default=[])
            stored_chunks.extend(retrieved_chunks)
            state.stored_chunks = stored_chunks

        # synthesize an answer given the query to return to the LLM.
        response = await self.summarizer.asynthesize(query, nodes=retrieved_chunks)

        async with ctx.store.edit_state() as state:
            await state.memory.aput(
                ChatMessage(
                    role="tool",
                    content=str(response),
                    additional_kwargs={
                        "tool_call_id": ev.tool_call.tool_id,
                        "name": ev.tool_call.tool_name,
                    },
                )
            )

            # send input event back with updated chat history
            return InputEvent(input=await state.memory.aget())

    @step
    async def generate_report(
        self, ctx: Context, ev: ReportGenerationEvent
    ) -> StopEvent:
        """Generate report."""
        # given all the context, generate query
        query = await ctx.store.get("query")
        nodes = await ctx.store.get("stored_chunks")
        response = await self.report_gen_summarizer.asynthesize(query, nodes=nodes)

        return StopEvent(result={"response": response})