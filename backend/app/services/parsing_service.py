from pathlib import Path
from llama_cloud_services import LlamaParse
import os
from llama_index.core.schema import Node

class ParsingService:
    def __init__(self):
        self.parser = LlamaParse(
            parse_mode="parse_page_with_agent",
            model="openai-gpt-4-1-mini",
            high_res_ocr=True,
            outlined_table_extraction=True,
            output_tables_as_HTML=True,
        )
    
    async def setup_synthetic_data(self) -> tuple[list[Node], dict]:
        parsed_pdfs = await self._parse_pdfs_from_dir_async()
        (all_text_nodes, nodes_per_paper) = await self._write_results_to_dir(parsed_pdfs)
        return (all_text_nodes, nodes_per_paper)

    async def _write_results_to_dir(self, results: list[dict]) -> tuple[list[Node], dict]:
        all_text_nodes = []
        nodes_per_paper = {}

        for result in results:
            if result.file_name not in nodes_per_paper:
                nodes_per_paper[result.file_name] = []

            output_dir = "./med_record_images" + os.path.basename(result.file_name).split(".")[0]
            image_nodes = await result.aget_image_nodes(
                include_object_images=False,
                include_screenshot_images=True,
                image_download_dir=output_dir,
            )
            text_nodes = result.get_markdown_nodes(split_by_page=True)

            for text_node, image_node in zip(text_nodes, image_nodes):
                text_node.metadata["image_path"] = image_node.image_path
                all_text_nodes.append(text_node)
                nodes_per_paper[result.file_name].append(text_node)
            
        return (all_text_nodes, nodes_per_paper)

    async def _parse_pdfs_from_dir_async(self) -> list[dict]:
        # Get the current file's directory
        synthetic_data_dir = Path(__file__).parent / "synthetic_data" / "jane_doe"

        if synthetic_data_dir.exists():
            pdf_files = list(synthetic_data_dir.glob("*.pdf"))
            print(f"Found {len(pdf_files)} PDF files:")
            for pdf_file in pdf_files:
                print(f"  - {pdf_file.name}")

        cwd = os.getcwd()
        relative_to_cwd = os.path.relpath(synthetic_data_dir, cwd)

        papers_to_parse = []

        for pdf_path in pdf_files:
            full_pdf_path = str(Path(relative_to_cwd) / pdf_path)
            papers_to_parse.append(full_pdf_path)

        return await self.parser.aparse(papers_to_parse)