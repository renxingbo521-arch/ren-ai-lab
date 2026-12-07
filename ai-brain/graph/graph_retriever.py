"""
Graph 检索 + 向量融合

核心:
  1. query → 提取 query 实体
  2. 图检索: 实体 → 1-2 跳 → 关联 chunks
  3. 向量召回: 和之前一样
  4. 融合: RRF 融合 graph hits + vector hits → 去重排序
"""
from __future__ import annotations

from typing import List, Dict, Any, Optional, Tuple
from .entity_extractor import EntityExtractor
from .graph_builder import KnowledgeGraph


class GraphRAGRetriever:
    """Graph + Vector 混合检索"""

    def __init__(
        self,
        graph: KnowledgeGraph,
        top_k_entities: int = 5,
        graph_hop: int = 2,
        graph_weight: float = 0.3,
        vector_weight: float = 0.7,
    ):
        self.graph = graph
        self.entity_extractor = EntityExtractor(top_k_per_chunk=20)
        self.top_k_entities = top_k_entities
        self.graph_hop = graph_hop
        self.graph_weight = graph_weight
        self.vector_weight = vector_weight

    def retrieve(
        self,
        query: str,
        vector_results: List[Dict[str, Any]],
        recall_top_k: int = 20,
    ) -> Dict[str, Any]:
        """
        混合检索
        
        Args:
            query: 原始查询
            vector_results: Qdrant 返回的结果 ([{"id": ..., "score": ..., "payload": {...}}, ...])
            recall_top_k: 最终返回数量
        
        Returns:
            {
                "results": [...],          # 融合后的 top 结果
                "query_entities": [...],    # 从 query 提取的实体
                "graph_hits": [...],        # 图谱检索到的 chunks
                "vector_only": [...],       # 纯向量结果（用于对比）
            }
        """
        # Step 1: Query 实体提取
        query_entities = self.entity_extractor.extract_entities(query, use_tfidf=False)
        query_entities = query_entities[:self.top_k_entities]

        # Step 2: 图检索
        graph_hits = self.graph.get_neighbor_chunks(
            query_entities, 
            hop=self.graph_hop,
            max_chunks=recall_top_k,
        )

        # Step 3: 对齐 chunk_id（向量结果 → chunk_id）
        # Qdrant 返回的 id 是原始 chunk 的 id（我们在 ingest 时设的）
        vector_by_id: Dict[int, Dict] = {}
        for r in vector_results:
            cid = self._extract_chunk_id(r)
            if cid is not None:
                vector_by_id[cid] = r

        graph_by_id: Dict[int, float] = dict(graph_hits)  # chunk_id → graph_score

        # Step 4: RRF 融合
        all_ids = set(vector_by_id.keys()) | set(graph_by_id.keys())
        fused: List[Tuple[int, float]] = []
        
        for cid in all_ids:
            v_score = vector_by_id.get(cid, {}).get("score", 0.0)
            g_score = graph_by_id.get(cid, 0.0)
            # 归一化 graph_score (0-1 范围)
            max_g = max(graph_by_id.values()) if graph_by_id else 1.0
            g_norm = g_score / max_g if max_g > 0 else 0.0
            
            # 加权融合
            fused_score = self.vector_weight * v_score + self.graph_weight * g_norm
            fused.append((cid, fused_score))
        
        fused.sort(key=lambda x: x[1], reverse=True)
        top_ids = set(cid for cid, _ in fused[:recall_top_k])

        # Step 5: 组装结果
        results = []
        seen = set()
        for cid, fused_score in fused:
            if cid in seen:
                continue
            seen.add(cid)
            
            # 优先从 vector 结果取完整 payload
            if cid in vector_by_id:
                item = dict(vector_by_id[cid])
                item["graph_score"] = round(graph_by_id.get(cid, 0.0), 4)
                item["vector_score"] = round(vector_by_id[cid].get("score", 0.0), 4)
                item["fused_score"] = round(fused_score, 4)
                item["retrieval_method"] = "graph_vector_hybrid"
            else:
                # 纯 graph hit（可能不在 vector top 里）
                payload = self.graph.get_chunk_payload(cid) or {}
                item = {
                    "score": round(fused_score, 4),
                    "graph_score": round(graph_by_id.get(cid, 0.0), 4),
                    "vector_score": 0.0,
                    "fused_score": round(fused_score, 4),
                    "retrieval_method": "graph_only",
                    "payload": payload,
                    "id": cid,
                }
            
            results.append(item)

        return {
            "results": results[:recall_top_k],
            "query_entities": query_entities,
            "graph_hits": graph_hits,
            "vector_only": vector_results[:recall_top_k],
        }

    @staticmethod
    def _extract_chunk_id(r: Dict) -> Optional[int]:
        """从 Qdrant 结果中提取 chunk_id"""
        # Qdrant 返回的 id 可能是 int 或 str
        rid = r.get("id")
        if rid is not None:
            try:
                return int(rid)
            except (ValueError, TypeError):
                pass
        # 从 payload 尝试
        return None
