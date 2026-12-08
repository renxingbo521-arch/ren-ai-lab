"""
直接 Python 评估 — 绕过 HTTP，最快最准
"""
import sys, os, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from vector import DeepSeekEmbeddings, QdrantVectorStore
from vector.reranker import RRFusionReranker
from graph.graph_builder import KnowledgeGraph
from graph.graph_retriever import GraphRAGRetriever

# 初始化
print("⏳ 加载服务...")
emb = DeepSeekEmbeddings()
store = QdrantVectorStore(vector_size=emb.dim)
reranker = RRFusionReranker()
kg = KnowledgeGraph(persist_path="data/graph.pkl")
kg.load()
graph_retriever = GraphRAGRetriever(kg)
print(f"✅ Qdrant: {store.get_collection_info()['vectors_count']} vectors")
print(f"✅ Graph: {kg.graph.number_of_nodes()} nodes")

GROUND_TRUTH = [
    ("n8n 工作流怎么配置 DeepSeek", [("business-radar", 3), ("okx-ai-monitor", 3)]),
    ("OKX 监控告警到 Telegram", [("okx-ai-monitor", 3)]),
    ("ren-ai-lab 项目有哪些 demo", [("README.md", 3), ("demo/README.md", 3)]),
    ("workflow.json 里的 API Key 怎么处理", [("business-radar", 3), ("okx-ai-monitor", 3)]),
    ("Qdrant 向量数据库怎么启动", [("xingbo-ai-brain", 2)]),
    ("jieba 分词 图谱构建", [("xingbo-ai-brain", 2)]),
    ("Graph RAG 知识图谱", [("xingbo-ai-brain", 2)]),
    ("embedding 模型用什么", [("xingbo-ai-brain", 2)]),
]

def file_match(source, keyword):
    return keyword.lower() in source.lower()

def compute_metrics(results, gt, k=5):
    """results: [source_str, ...]"""
    top = results[:k]
    rr_sum = 0.0
    for pos, src in enumerate(top, 1):
        for kw, _ in gt:
            if file_match(src, kw):
                rr_sum += 1.0 / pos
                break
    mrr = rr_sum / len(gt) if gt else 0.0
    
    # NDCG
    dcg = 0.0
    for pos, src in enumerate(top, 1):
        rel = max([r for kw, r in gt if file_match(src, kw)] or [0])
        dcg += (2**rel - 1) / math.log2(pos + 1)
    idcg = 0.0
    sorted_gt = sorted(gt, key=lambda x: -x[1])[:k]
    for pos, (_, rel) in enumerate(sorted_gt, 1):
        idcg += (2**rel - 1) / math.log2(pos + 1)
    ndcg = dcg / idcg if idcg > 0 else 0.0
    
    hits = sum(1 for src in top for kw, _ in gt if file_match(src, kw))
    precision = hits / k
    return round(mrr, 4), round(ndcg, 4), round(precision, 4)

# ===== 三种模式评估 =====
modes = ["vector", "graph", "hybrid"]
scores = {m: {"mrr": [], "ndcg": [], "p": []} for m in modes}

print("\n" + "=" * 70)
print(f"📊 Phase 4 Baseline — 直接 Python 评估 ({len(GROUND_TRUTH)} queries)")
print("=" * 70)

for query, gt in GROUND_TRUTH:
    qv = emb.embed(query)
    raw = store.search(qv, top_k=20)
    
    print(f"\n🔍 '{query}'")
    for mode in modes:
        if mode == "vector":
            ranked = reranker.rerank(query, raw)[:5]
            sources = [r["payload"].get("source", "") for r in ranked]
        elif mode == "graph":
            # 纯 graph
            from graph.entity_extractor import EntityExtractor
            ext = EntityExtractor()
            q_ents = ext.extract_entities(query, use_tfidf=False)
            hits = kg.get_neighbor_chunks(q_ents, hop=2, max_chunks=5)
            # 从 chunk_id 映射到 source
            sources = []
            for cid, _ in hits:
                payload = kg.get_chunk_payload(cid) or {}
                src = payload.get("source", "")
                if src: sources.append(src)
        elif mode == "hybrid":
            hybrid = graph_retriever.retrieve(query, raw, recall_top_k=5)
            sources = [r.get("payload", {}).get("source", r.get("source", "")) 
                      for r in hybrid["results"]]
        
        mrr, ndcg, p = compute_metrics(sources, gt, k=5)
        scores[mode]["mrr"].append(mrr)
        scores[mode]["ndcg"].append(ndcg)
        scores[mode]["p"].append(p)
        
        gt_kw = [k for k, _ in gt]
        hit_str = " ".join("✅" if any(file_match(s, kw) for kw in gt_kw) else "—" for s in sources[:3])
        print(f"   [{mode:7s}] MRR={mrr:.2f} NDCG={ndcg:.2f} P={p:.2f}  top3: {hit_str}")

# 汇总
print("\n" + "=" * 70)
print("📈 Phase 3 Baseline 汇总")
print("=" * 70)
print(f"{'Mode':<12s} {'MRR@5':>8s} {'NDCG@5':>8s} {'P@5':>8s}")
print("-" * 40)
best = None; best_s = -1
for mode in modes:
    m = sum(scores[mode]["mrr"]) / len(scores[mode]["mrr"])
    n = sum(scores[mode]["ndcg"]) / len(scores[mode]["ndcg"])
    p = sum(scores[mode]["p"]) / len(scores[mode]["p"])
    s = m + n
    marker = " ← best" if s > best_s else ""
    if s > best_s: best_s = s; best = mode
    print(f"{mode:<12s} {m:>8.4f} {n:>8.4f} {p:>8.4f}{marker}")
print(f"\n🏆 Best: {best} (MRR+NDCG={best_s:.4f})")
