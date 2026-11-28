import os

os.environ["LLM_OFFLINE"] = "1"  # tests must never touch the network

import pytest

from graphrag.engine import GraphRAGEngine
from graphrag.llm import LLMClient


@pytest.fixture(scope="session")
def engine() -> GraphRAGEngine:
    return GraphRAGEngine.from_sample(llm=LLMClient(offline=True))
