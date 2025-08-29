from llama_index.core import (
    SummaryIndex,
    VectorStoreIndex,
)
from llama_index.core.schema import Node

class VectorIndexService:
    def __init__(self):
        pass

    def create_vector_index(self, nodes: list[Node], nodes_per_paper: dict[str, list[Node]]) -> tuple[VectorStoreIndex, dict[str, SummaryIndex]]:
        # Vector Indexing
        index = VectorStoreIndex(nodes=nodes)

        # Summary Index dictionary - store map from paper path to a summary index around it
        paper_summary_indexes = {
            paper_path: SummaryIndex(nodes=nodes)
            for paper_path, nodes in nodes_per_paper.items()
        }
        return index, paper_summary_indexes
