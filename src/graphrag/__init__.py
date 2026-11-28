"""GraphRAG Scholar - knowledge-graph RAG for multi-hop questions over research papers."""

from .engine import GraphRAGEngine
from .schemas import Paper, QueryResponse

__all__ = ["GraphRAGEngine", "Paper", "QueryResponse"]
__version__ = "0.1.0"
