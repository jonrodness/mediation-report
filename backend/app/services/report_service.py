from app.agents.report_generation_agent import ReportGenerationAgent
from app.services.parsing_service import ParsingService
from app.services.vector_index_service import VectorIndexService
from app.tools.vector_store_tools import chunk_retriever_tool, doc_retriever_tool
from openai import OpenAI
from llama_index.core.workflow import Context

report_gen_system_prompt = """\
You are a report generation assistant tasked with producing a well-formatted context given parsed context.

You will be given context from one or more reports that take the form of parsed text.

You are responsible for producing a report with interleaving text and images - in the format of interleaving text and "image" blocks.
Since you cannot directly produce an image, the image block takes in a file path - you should write in the file path of the image instead.

How do you know which image to generate? Each context chunk will contain metadata including an image render of the source chunk, given as a file path. 
Include ONLY the images from the chunks that have heavy visual elements (you can get a hint of this if the parsed text contains a lot of tables).
You MUST include at least one image block in the output.

You MUST output your response as a tool call in order to adhere to the required output format. Do NOT give back normal text.

"""

# System prompts on LLMs are only supported in synthesizers
# Otherwise, use .chat() with a list of messages that include the system prompt
report_gen_llm = OpenAI(model="gpt-5-mini", system_prompt=report_gen_system_prompt)

class ReportService:
    def __init__(self):
        pass

    async def generate_report(self) -> str:
        # Parse the data
        parsing_service = ParsingService()
        (all_text_nodes, nodes_per_paper) = await parsing_service.setup_synthetic_data()

        vector_index_service = VectorIndexService()
        (vector_index, paper_summary_indexes) = vector_index_service.create_vector_index(all_text_nodes, nodes_per_paper)

        agent = ReportGenerationAgent(
            chunk_retriever_tool,
            doc_retriever_tool,
            paper_summary_indexes,
            vector_index,
            llm=report_gen_llm,
            verbose=True,
            timeout=360.0,
        )

        # Context to store state across runs
        ctx = Context(agent)

        ret = await agent.run(
            input="Help me generate a report analyzing the MetaGPT experimental techniques",
            ctx=ctx,
        )

        return ret["response"].response