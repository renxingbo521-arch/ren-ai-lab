"""
Xingbo AI Brain — 检索 API

运行：uvicorn api.search:app --host 0.0.0.0 --port 8001 --reload

端点：
  GET  /health                 健康检查
  GET  /search?q=xxx&top_k=5   语义检索
  GET  /collections            查看 collection 状态
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from vector import DeepSeekEmbeddings, QdrantVectorStore

load_dotenv()

app = FastAPI(
    title="Xingbo AI Brain",
    description="Phase 1 — 向量检索 API",
    version="0.1.0",
)

# 单例初始化（启动时加载）
_emb = None
_store = None


def get_services():
    global _emb, _store
    if _emb is None:
        _emb = DeepSeekEmbeddings()
    if _store is None:
        _store = QdrantVectorStore(vector_size=_emb.dim)
    return _emb, _store


# ---------- 数据模型 ----------

class SearchResultItem(BaseModel):
    score: float
    source: str
    source_type: str
    text: str
    chunk_index: Optional[int] = None
    total_chunks_for_file: Optional[int] = None


class SearchResponse(BaseModel):
    query: str
    top_k: int
    results: list[SearchResultItem]


# ---------- 端点 ----------

@app.get("/health")
def health():
    """健康检查"""
    try:
        emb, store = get_services()
        info = store.get_collection_info()
        return {
            "status": "ok",
            "qdrant_collection": info["name"],
            "vectors_count": info["vectors_count"],
            "embedding_dim": emb.dim,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/collections")
def collections():
    """查看 collection 状态"""
    try:
        emb, store = get_services()
        store.ensure_collection()
        return store.get_collection_info()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., description="搜索查询文本"),
    top_k: int = Query(5, ge=1, le=20, description="返回数量"),
    source_type: Optional[str] = Query(None, description="按类型过滤: markdown / code / text"),
):
    """语义检索"""
    try:
        emb, store = get_services()
        query_vector = emb.embed(q)
        raw_results = store.search(query_vector, top_k=top_k, source_type=source_type)

        results = []
        for r in raw_results:
            payload = r["payload"]
            results.append(
                SearchResultItem(
                    score=r["score"],
                    source=payload.get("source", "unknown"),
                    source_type=payload.get("source_type", "unknown"),
                    text=payload.get("text", "")[:500],
                    chunk_index=payload.get("chunk_index"),
                    total_chunks_for_file=payload.get("total_chunks_for_file"),
                )
            )

        return SearchResponse(query=q, top_k=top_k, results=results)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8001"))
    uvicorn.run("api.search:app", host=host, port=port, reload=True)
