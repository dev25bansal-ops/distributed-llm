"""Compatibility shim — canonical module: ``distllm.core.vectorstore``.

This file used to be a standalone, stale copy of the unified vector-store
layer (Pinecone / Qdrant / Weaviate / Milvus).  It drifted from the live
implementation: the canonical providers validate ``vectors``/``metadata``
length, support ``batch_size`` upserts, use ``metadata_filter`` (not
``filter``), and close the underlying SDK client in ``close()``.  The
canonical implementation now lives in the package
``distllm.core.vectorstore``; this module only re-exports it so legacy
``from integrations.vector_db_pack import ...`` imports keep working and get
the fixed code.
"""

from __future__ import annotations

from distllm.core.vectorstore.base import VectorDBInterface
from distllm.core.vectorstore.factory import VectorDBFactory
from distllm.core.vectorstore.providers.milvus import _MilvusStore
from distllm.core.vectorstore.providers.pinecone import _PineconeStore
from distllm.core.vectorstore.providers.qdrant import _QdrantStore
from distllm.core.vectorstore.providers.weaviate import _WeaviateStore
from distllm.core.vectorstore.rag import RAGPipeline

__all__ = [
    "VectorDBInterface",
    "VectorDBFactory",
    "RAGPipeline",
]
