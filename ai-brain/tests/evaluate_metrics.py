"""
Phase 4 评估框架 — 量化各模式检索效果

指标:
  - MRR@K (Mean Reciprocal Rank): 第一个相关结果的排名倒数的均值
  - NDCG@K (Normalized Discounted Cumulative Gain): 考虑排序位置的增益
  - Precision@K: Top-K 中相关结果的比例

用法:
    python -m tests.evaluate_metrics --modes vector,graph,hybrid,hybrid_ce

核心: 构造 ground truth (query → 应召回的文件/chunks)
      然后跑各模式的 /search，计算分数
"""
from __future__ import annotations

import sys
import json
import requests
from typing import Dict, List, Tuple

BASE = "http://127.0.0.1:8001"

# ===== Ground Truth: 手工标注 query → 应召回的文件 =====
# 格式: query → [(source_file, 重要度 1-3), ...]
# 重要度 3=必须在top3, 2=应该在top5, 1=在top10就行
GROUND_TRUTH: List[Tuple[str, List[Tuple[str, int]]]] = [
    (
        "n8n 工作流怎么配置 DeepSeek",
        [
            ("business-radar", 3),
            ("okx-ai-monitor", 3),
        ]
    ),
    (
        "OKX 监控告警到 Telegram",
        [
            ("okx-ai-monitor", 3),
        ]
    ),
    (
        "ren-ai-lab 项目有哪些 demo",
        [
            ("ren-ai-lab\\README.md", 3),
            ("ren-ai-lab\\demo\\README.md", 3),
        ]
    ),
    (
        "workflow.json 里的 API Key 怎么处理",
        [
            ("business-radar", 3),
            ("okx-ai-monitor", 3),
        ]
    ),
    (
        "Qdrant 向量数据库怎么启动",
        [
            ("xingbo-ai-brain", 2),
        ]
    ),
    (
        "jieba 分词 图谱构建",
        [
            ("xingbo-ai-brain", 2),
        ]
    ),
    (
        "Graph RAG 知识图谱",
        [
            ("xingbo-ai-brain", 2),
        ]
    ),
    (
        "embedding 模型用什么",
        [
            ("xingbo-ai-brain", 2),
        ]
    ),
]


def _fetch_results(query: str, mode: str, top_k: int = 10) -> List[str]:
    """跑 /search，返回 result 的 source 文件名（用于对比）"""
    try:
        r = requests.get(
            f"{BASE}/search",
            params={"q": query, "top_k": top_k, "mode": mode, "rerank": "true"},
            timeout=30,
        )
        if r.status_code != 200:
            return []
        data = r.json()
        return [item["source"] for item in data["results"]]
    except Exception as e:
        print(f"  ⚠️ fetch failed: {e}")
        return []


def _file_match(source: str, keyword: str) -> bool:
    """宽松匹配: source 路径里包含 keyword 就算命中"""
    return keyword.lower() in source.lower()


def compute_metrics(
    results: List[str], 
    gt_items: List[Tuple[str, int]], 
    k: int = 5
) -> Dict[str, float]:
    """
    计算 MRR@K 和 NDCG@K
    
    results: [source1, source2, ...] (排名从高到低)
    gt_items: [(keyword, relevance), ...]  relevance 1-3
    """
    top = results[:k]
    
    # --- MRR@K ---
    rr_sum = 0.0
    hits = 0
    for pos, src in enumerate(top, 1):
        for keyword, _ in gt_items:
            if _file_match(src, keyword):
                rr_sum += 1.0 / pos
                hits += 1
                break  # 每个结果只算一次
    mrr = rr_sum / len(gt_items) if gt_items else 0.0
    
    # --- NDCG@K ---
    # relevance 映射: 3→3, 2→2, 1→1, 没命中→0
    dcg = 0.0
    for pos, src in enumerate(top, 1):
        rel = 0
        for keyword, r in gt_items:
            if _file_match(src, keyword):
                rel = max(rel, r)
                break
        dcg += (2 ** rel - 1) / __import__("math").log2(pos + 1)
    
    # IDCG: 理想排序（gt 按 relevance 排前）
    idcg = 0.0
    sorted_gt = sorted(gt_items, key=lambda x: -x[1])
    for pos, (_, rel) in enumerate(sorted_gt[:k], 1):
        idcg += (2 ** rel - 1) / __import__("math").log2(pos + 1)
    
    ndcg = dcg / idcg if idcg > 0 else 0.0
    
    # --- Precision@K ---
    relevant_hits = 0
    for src in top:
        for keyword, _ in gt_items:
            if _file_match(src, keyword):
                relevant_hits += 1
                break
    precision = relevant_hits / k if k > 0 else 0.0
    
    return {
        "mrr": round(mrr, 4),
        "ndcg": round(ndcg, 4),
        "precision": round(precision, 4),
    }


def evaluate_modes(modes: List[str] = None):
    """评估多种模式"""
    if modes is None:
        modes = ["vector", "graph", "hybrid"]
    
    print("=" * 70)
    print("📊 Phase 4 检索效果评估")
    print(f"   查询数: {len(GROUND_TRUTH)}")
    print(f"   评估 K: 5")
    print("=" * 70)
    
    # 先测 health
    try:
        health = requests.get(f"{BASE}/health", timeout=10).json()
        print(f"\n✅ API 正常: {health}")
    except Exception as e:
        print(f"\n❌ API 不可用: {e}")
        print("   请先启动: uvicorn api.search:app --port 8001")
        return

    # ===== 各模式评估 =====
    mode_scores = {m: {"mrr": [], "ndcg": [], "precision": []} for m in modes}
    
    print()
    for query, gt in GROUND_TRUTH:
        print(f"🔍 '{query}'")
        gt_keywords = [k for k, _ in gt]
        
        for mode in modes:
            results = _fetch_results(query, mode, top_k=5)
            m = compute_metrics(results, gt, k=5)
            mode_scores[mode]["mrr"].append(m["mrr"])
            mode_scores[mode]["ndcg"].append(m["ndcg"])
            mode_scores[mode]["precision"].append(m["precision"])
            
            # 展示命中情况
            hit_markers = " | ".join(
                ("✅" if any(_file_match(r, kw) for kw in gt_keywords) else "—")
                for r in results[:3]
            )
            print(f"   [{mode:7s}] MRR={m['mrr']:.2f} NDCG={m['ndcg']:.2f} P={m['precision']:.2f}  top3: {hit_markers}")
        print()

    # ===== 汇总 =====
    print("=" * 70)
    print("📈 汇总对比 (MRR@5 / NDCG@5 / Precision@5)")
    print("=" * 70)
    
    best_mode = None
    best_score = 0
    
    header = f"{'Mode':<12s} {'MRR@5':>8s} {'NDCG@5':>8s} {'P@5':>8s}"
    print(header)
    print("-" * 40)
    
    for mode in modes:
        scores = mode_scores[mode]
        avg_mrr = sum(scores["mrr"]) / len(scores["mrr"])
        avg_ndcg = sum(scores["ndcg"]) / len(scores["ndcg"])
        avg_p = sum(scores["precision"]) / len(scores["precision"])
        
        score = avg_mrr + avg_ndcg  # 综合
        marker = " ← best" if score > best_score else ""
        if score > best_score:
            best_score = score
            best_mode = mode
        
        print(f"{mode:<12s} {avg_mrr:>8.4f} {avg_ndcg:>8.4f} {avg_p:>8.4f}{marker}")
    
    print(f"\n🏆 最佳模式: {best_mode}")
    print("=" * 70)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", type=str, default="vector,graph,hybrid")
    args = parser.parse_args()
    evaluate_modes([m.strip() for m in args.modes.split(",")])
