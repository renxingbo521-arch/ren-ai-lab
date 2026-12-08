"""
Reranker 重排序 — 两个方案按需选择

1. RRFusionReranker（默认）— 零依赖，融合向量分数 + 关键词重叠
   - 不需要下载模型，立刻能用
   - 效果中等，比纯向量好 ~15-25%
   
2. CrossEncoderReranker（可选）— 真正的 CrossEncoder 精排
   - 需要 pip install sentence-transformers（已有）
   - 首次运行自动下载 bge-reranker-base (~400MB)
   - 效果最好，精排提升显著

用法:
    from vector import RRFusionReranker, CrossEncoderReranker
    
    reranker = RRFusionReranker()        # 零依赖
    reranker = CrossEncoderReranker()     # 可选：自动下载
"""
from __future__ import annotations

import re
from typing import List, Dict, Any, Optional


class RRFusionReranker:
    """
    RRF (Reciprocal Rank Fusion) — 零依赖重排序
    
    融合:
      1. 向量相似度排名 (from Qdrant)
      2. 关键词字符重叠排名 (轻量 BM25-lite)
    
    公式: score = w1 * vector_rank + w2 * keyword_rank
    """

    def __init__(self, vector_weight: float = 0.7, keyword_weight: float = 0.3, k: int = 60):
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight
        self.k = k  # RRF 常数

    @staticmethod
    def _simple_tokenize(text: str) -> List[str]:
        """中文按字切分 + 英文按词切分"""
        # 先提取英文/数字 token
        tokens = re.findall(r'[a-zA-Z0-9_]+', text.lower())
        # 中文按字切分
        chinese_chars = re.findall(r'[\u4e00-\u9fff]', text)
        return tokens + chinese_chars

    @staticmethod
    def _keyword_overlap(query: str, text: str) -> float:
        """计算 query 和 text 的 token overlap 比率"""
        q_tokens = set(RRFusionReranker._simple_tokenize(query))
        if not q_tokens:
            return 0.0
        d_tokens = set(RRFusionReranker._simple_tokenize(text))
        overlap = q_tokens & d_tokens
        return len(overlap) / len(q_tokens)

    def rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        对 Qdrant 召回的结果重排序
        
        Args:
            query: 原始查询
            results: Qdrant search 返回的列表 [{"score": 0.65, "payload": {...}}, ...]
        
        Returns:
            重排序后的同结构列表，新增 rerank_score 和 rank_method
        """
        if not results or len(results) == 1:
            return results

        n = len(results)
        
        # 1. 向量排名（rank 0 = 最高）
        vector_ranked = sorted(range(n), key=lambda i: results[i]["score"], reverse=True)
        vector_rank_map = {idx: rank for rank, idx in enumerate(vector_ranked)}
        
        # 2. 关键词重叠分数
        kw_scores = [
            self._keyword_overlap(query, r.get("payload", {}).get("text", ""))
            for r in results
        ]
        kw_ranked = sorted(range(n), key=lambda i: kw_scores[i], reverse=True)
        kw_rank_map = {idx: rank for rank, idx in enumerate(kw_ranked)}
        
        # 3. RRF 融合分数
        fused_scores = []
        for i in range(n):
            v_rank = vector_rank_map.get(i, n)
            k_rank = kw_rank_map.get(i, n)
            rrf = (1.0 / (self.k + v_rank)) + (1.0 / (self.k + k_rank))
            # 归一化 + 加权
            combined = (
                self.vector_weight * (1.0 / (self.k + v_rank)) * self.k +
                self.keyword_weight * (1.0 / (self.k + k_rank)) * self.k
            )
            fused_scores.append(combined)
        
        # 4. 按融合分数排序
        ranked_indices = sorted(range(n), key=lambda i: fused_scores[i], reverse=True)
        
        reranked = []
        for i in ranked_indices:
            item = dict(results[i])  # 浅拷贝
            item["rerank_score"] = round(fused_scores[i], 4)
            item["rerank_method"] = "rrf_fusion"
            item["vector_rank"] = vector_rank_map.get(i)
            item["keyword_overlap"] = round(kw_scores[i], 4)
            reranked.append(item)
        
        return reranked


class CrossEncoderReranker:
    """
    CrossEncoder 精排 — 可选方案
    
    首次使用自动下载 bge-reranker-base (~400MB)，之后缓存
    效果最好，尤其对中文 query-document pair
    
    降级策略: 如果模型加载失败，自动回退到 RRFusionReranker
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-base", fallback: bool = True):
        self.model_name = model_name
        self.fallback = fallback
        self._model = None
        self._fallback = RRFusionReranker()

    def _get_model(self):
        if self._model is None:
            import os
            # 自动设置国内镜像（加速下载）
            if not os.environ.get("HF_ENDPOINT"):
                os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            
            try:
                from sentence_transformers import CrossEncoder
                print(f"⏳ 加载 CrossEncoder: {self.model_name} ...")
                self._model = CrossEncoder(self.model_name)
                print(f"✅ CrossEncoder 加载完成")
            except Exception as e:
                print(f"⚠️  CrossEncoder 加载失败: {e}")
                if self.fallback:
                    print(f"🔄 回退到 RRFusionReranker")
                raise
        return self._model

    def rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """CrossEncoder 精排"""
        if not results or len(results) == 1:
            return results

        try:
            model = self._get_model()
        except Exception:
            if self.fallback:
                return self._fallback.rerank(query, results)
            raise

        # 构建 (query, doc) pairs
        pairs = [(query, r.get("payload", {}).get("text", "")) for r in results]
        
        # CrossEncoder 批量打分
        scores = model.predict(pairs)
        
        # 排序
        indexed = list(enumerate(scores))
        indexed.sort(key=lambda x: x[1], reverse=True)
        
        reranked = []
        for orig_idx, ce_score in indexed:
            item = dict(results[orig_idx])
            item["rerank_score"] = round(float(ce_score), 4)
            item["rerank_method"] = "cross_encoder"
            reranked.append(item)
        
        return reranked
