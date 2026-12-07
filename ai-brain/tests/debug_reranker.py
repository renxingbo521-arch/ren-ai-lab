"""Debug reranker"""
import sys; sys.path.insert(0, ".")
from vector import DeepSeekEmbeddings, QdrantVectorStore
from vector.reranker import RRFusionReranker

emb = DeepSeekEmbeddings()
store = QdrantVectorStore(vector_size=emb.dim)

query = "n8n 工作流怎么配置 DeepSeek"
qv = emb.embed(query)
raw = store.search(qv, top_k=20)

print(f"🔍 向量召回 {len(raw)} 条")
print(f"   第一条 keys: {list(raw[0].keys())}")
print(f"   第一条 score: {raw[0]['score']}")
print(f"   第一条 payload keys: {list(raw[0]['payload'].keys())}")
print()

reranker = RRFusionReranker()
try:
    reranked = reranker.rerank(query, raw)
    print(f"✅ RRF 重排序成功: {len(reranked)} 条")
    for r in reranked[:5]:
        print(f"   score={r['score']:.4f} → rerank={r.get('rerank_score','N/A')} | {r['payload'].get('source','?')}")
except Exception as e:
    print(f"❌ RRF 失败: {e}")
    import traceback; traceback.print_exc()
