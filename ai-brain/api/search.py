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
from vector.reranker import RRFusionReranker, CrossEncoderReranker

# Graph RAG
try:
    from graph.graph_builder import KnowledgeGraph
    from graph.graph_retriever import GraphRAGRetriever
    GRAPH_AVAILABLE = True
except ImportError:
    GRAPH_AVAILABLE = False

load_dotenv()

app = FastAPI(
    title="Xingbo AI Brain",
    description="Phase 1 — 向量检索 API",
    version="0.1.0",
)

# 单例初始化（启动时加载）
_emb = None
_store = None
_reranker = None
_ce_reranker = None
_graph = None
_graph_retriever = None


def get_services():
    global _emb, _store, _reranker, _ce_reranker, _graph, _graph_retriever
    if _emb is None:
        _emb = DeepSeekEmbeddings()
    if _store is None:
        _store = QdrantVectorStore(vector_size=_emb.dim)
    if _reranker is None:
        _reranker = RRFusionReranker()
    if _ce_reranker is None:
        # CrossEncoder 延迟加载（首次 hybrid_ce 时才下载 ~400MB）
        _ce_reranker = CrossEncoderReranker(fallback=True)
    if GRAPH_AVAILABLE and _graph is None:
        _graph = KnowledgeGraph(persist_path="data/graph.pkl")
        _graph.load()
        _graph_retriever = GraphRAGRetriever(_graph)
    return _emb, _store, _reranker, _ce_reranker, _graph, _graph_retriever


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
    query_entities: Optional[list[str]] = None  # hybrid/graph 模式才有


# ---------- 端点 ----------

@app.get("/health")
def health():
    """健康检查"""
    try:
        emb, store, _, _, graph, _ = get_services()
        info = store.get_collection_info()
        result = {
            "status": "ok",
            "qdrant_collection": info["name"],
            "vectors_count": info["vectors_count"],
            "embedding_dim": emb.dim,
            "graph_available": GRAPH_AVAILABLE,
            "crossencoder_available": True,  # 已安装
        }
        if GRAPH_AVAILABLE and graph is not None:
            result["graph_nodes"] = graph.graph.number_of_nodes()
            result["graph_edges"] = graph.graph.number_of_edges()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/collections")
def collections():
    """查看 collection 状态"""
    try:
        emb, store, _, _, _, _ = get_services()
        store.ensure_collection()
        return store.get_collection_info()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., description="搜索查询文本"),
    top_k: int = Query(5, ge=1, le=20, description="返回数量"),
    source_type: Optional[str] = Query(None, description="按类型过滤: markdown / code / text"),
    rerank: bool = Query(True, description="是否启用 RRF 融合重排序"),
    recall_top_k: int = Query(20, ge=5, le=50, description="向量召回数"),
    mode: str = Query("vector", description="检索模式: vector / graph / hybrid / ce / hybrid_ce"),
):
    """Phase 4 — 多种检索模式
    
    mode 说明:
      vector     纯向量 + RRF (原方案)
      graph      纯图谱 1-2 跳
      hybrid     向量 + 图谱 + RRF 融合
      ce         向量 → CrossEncoder 精排 (Phase 4 新增)
      hybrid_ce  向量 + 图谱扩展 → CrossEncoder 精排 (Phase 4 最佳)
    """
    try:
        emb, store, reranker, ce_reranker, graph, graph_retriever = get_services()
        query_vector = emb.embed(q)
        
        # Step 1: 向量召回
        raw_results = store.search(query_vector, top_k=recall_top_k, source_type=source_type)

        # Step 2: 根据 mode 选择融合策略
        if mode == "vector":
            final_raw = reranker.rerank(q, raw_results)[:top_k]
            
        elif mode == "graph":
            hybrid = graph_retriever.retrieve(q, raw_results, recall_top_k=top_k)
            final_raw = hybrid["results"]
            
        elif mode == "hybrid":
            hybrid = graph_retriever.retrieve(q, raw_results, recall_top_k=recall_top_k)
            # 再 RRF 重排一次
            if len(hybrid["results"]) > top_k:
                final_raw = reranker.rerank(q, hybrid["results"])[:top_k]
            else:
                final_raw = hybrid["results"]
                
        elif mode == "ce":
            # 纯 CrossEncoder 精排
            if len(raw_results) > top_k:
                final_raw = ce_reranker.rerank(q, raw_results)[:top_k]
            else:
                final_raw = raw_results
                
        elif mode == "hybrid_ce":
            # Phase 4 最佳: 向量召回 → 图谱扩展 → CrossEncoder 精排
            hybrid = graph_retriever.retrieve(q, raw_results, recall_top_k=recall_top_k)
            candidates = hybrid["results"]  # 已融合的候选
            
            if len(candidates) > top_k:
                try:
                    final_raw = ce_reranker.rerank(q, candidates)[:top_k]
                except Exception:
                    # CrossEncoder 失败 → 回退 RRF
                    print(f"⚠️ CrossEncoder 失败，回退 RRF")
                    final_raw = reranker.rerank(q, candidates)[:top_k]
            else:
                final_raw = candidates
        else:
            raise HTTPException(status_code=400, detail=f"Unknown mode: {mode}")

        results = []
        for r in final_raw:
            payload = r.get("payload", {})
            if not payload and "source" in r:
                payload = r
            results.append(
                SearchResultItem(
                    score=r.get("score", 0.0),
                    source=payload.get("source", r.get("source", "unknown")),
                    source_type=payload.get("source_type", "unknown"),
                    text=payload.get("text", "")[:500],
                    chunk_index=payload.get("chunk_index"),
                    total_chunks_for_file=payload.get("total_chunks_for_file"),
                )
            )

        resp = SearchResponse(query=q, top_k=top_k, results=results)
        
        # hybrid 模式额外信息
        if mode in ("graph", "hybrid", "hybrid_ce") and GRAPH_AVAILABLE and graph is not None:
            hybrid_info = graph_retriever.retrieve(q, raw_results, recall_top_k=top_k)
            resp.query_entities = hybrid_info["query_entities"]
        
        return resp

    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ---------- Graph RAG 专用端点 ----------

class GraphInfoResponse(BaseModel):
    nodes: int
    edges: int
    node_types: dict
    top_entities: list


@app.get("/graph", response_model=GraphInfoResponse)
def graph_info():
    """图谱概览"""
    try:
        _, _, _, graph, _ = get_services()
        if not GRAPH_AVAILABLE or graph is None:
            raise HTTPException(status_code=503, detail="Graph RAG not available")
        
        nodes = graph.graph.number_of_nodes()
        edges = graph.graph.number_of_edges()
        
        # 节点类型统计
        type_counts = {}
        for _, d in graph.graph.nodes(data=True):
            t = d.get("type", "unknown")
            type_counts[t] = type_counts.get(t, 0) + 1
        
        # Top 实体（按度数）
        degree_dict = dict(graph.graph.degree())
        entity_nodes = [(n, d) for n, d in degree_dict.items() 
                       if graph.graph.nodes[n].get("type") == "entity"]
        entity_nodes.sort(key=lambda x: x[1], reverse=True)
        top_entities = [{"name": n.replace("ent_", ""), "degree": d} 
                       for n, d in entity_nodes[:20]]
        
        return GraphInfoResponse(
            nodes=nodes, edges=edges, 
            node_types=type_counts, 
            top_entities=top_entities
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph_visualize")
def graph_visualize():
    """生成 pyvis 图谱 HTML（浏览器自动打开）"""
    try:
        _, _, _, graph, _ = get_services()
        if not GRAPH_AVAILABLE or graph is None:
            raise HTTPException(status_code=503, detail="Graph RAG not available")
        path = graph.visualize_pyvis("data/graph.html")
        import webbrowser
        webbrowser.open(f"file:///{path.replace(chr(92), '/')}")
        return {"status": "ok", "path": path}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8001"))
    uvicorn.run("api.search:app", host=host, port=port, reload=True)
