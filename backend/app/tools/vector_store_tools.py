from pathlib import Path
from llama_index.core import SummaryIndex, VectorStoreIndex
from llama_index.core.tools import FunctionTool
from llama_index.core.schema import NodeWithScore
from typing import List
from operator import itemgetter


# function tools
def chunk_retriever_fn(query: str, index: VectorStoreIndex) -> List[NodeWithScore]:
    """Retrieves a small set of relevant document chunks from the corpus.

    ONLY use for research questions that want to look up specific facts from the knowledge corpus,
    and don't need entire documents.

    """
    retriever = index.as_retriever(similarity_top_k=5)
    nodes = retriever.retrieve(query)
    return nodes


def _get_document_nodes(
    nodes: List[NodeWithScore], paper_summary_indexes: dict[str, SummaryIndex], top_n: int = 2
) -> List[NodeWithScore]:
    """Get document nodes from a set of chunk nodes.

    Given chunk nodes, "de-reference" into a set of documents, with a simple weighting function (cumulative total) to determine ordering.

    Cutoff by top_n.

    """
    paper_paths = {n.metadata["file_name"] for n in nodes}
    paper_path_scores = {f: 0 for f in paper_paths}
    for n in nodes:
        paper_path_scores[n.metadata["file_name"]] += n.score

    # Sort paper_path_scores by score in descending order
    sorted_paper_paths = sorted(
        paper_path_scores.items(), key=itemgetter(1), reverse=True
    )
    # Take top_n paper paths
    top_paper_paths = [path for path, score in sorted_paper_paths[:top_n]]

    # use summary index to get nodes from all paper paths
    all_nodes = []
    for paper_path in top_paper_paths:
        # NOTE: input to retriever can be blank
        all_nodes.extend(
            paper_summary_indexes[paper_path].as_retriever().retrieve("")
            # paper_summary_indexes[Path(paper_path).name].as_retriever().retrieve("")
        )

    return all_nodes


def doc_retriever_fn(query: str, index: VectorStoreIndex, paper_summary_indexes: dict[str, SummaryIndex]) -> List[NodeWithScore]:
    """Document retriever that retrieves entire documents from the corpus.

    ONLY use for research questions that may require searching over entire research reports.

    Will be slower and more expensive than chunk-level retrieval but may be necessary.
    """
    retriever = index.as_retriever(similarity_top_k=5)
    nodes = retriever.retrieve(query)
    return _get_document_nodes(nodes, paper_summary_indexes)


def create_chunk_retriever_tool(index: VectorStoreIndex) -> FunctionTool:
    """Create a chunk retriever tool bound to a specific index."""
    def bound_chunk_retriever_fn(query: str) -> List[NodeWithScore]:
        return chunk_retriever_fn(query, index)
    
    return FunctionTool.from_defaults(fn=bound_chunk_retriever_fn)


def create_doc_retriever_tool(index: VectorStoreIndex, paper_summary_indexes: dict[str, SummaryIndex]) -> FunctionTool:
    """Create a document retriever tool bound to specific index and paper summary indexes."""
    def bound_doc_retriever_fn(query: str) -> List[NodeWithScore]:
        return doc_retriever_fn(query, index, paper_summary_indexes)
    
    return FunctionTool.from_defaults(fn=bound_doc_retriever_fn)