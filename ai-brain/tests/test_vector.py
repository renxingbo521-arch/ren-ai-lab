"""
Step 2 验证：测试向量层端到端跑通

运行：python -m tests.test_vector
"""
from __future__ import annotations

import sys
import time

# 确保项目根在 path
sys.path.insert(0, ".")

from vector import DeepSeekEmbeddings, QdrantVectorStore


def main():
    print("=" * 60)
    print("🧪 Step 2 — 向量层验证")
    print("=" * 60)

    # 1. 初始化
    print("\n📦 初始化 Qdrant + Embeddings...")
    emb = DeepSeekEmbeddings()
    store = QdrantVectorStore(vector_size=emb.dim)
    store.ensure_collection()
    print(f"   Embedding 维度: {emb.dim}")

    # 2. 准备测试文本
    test_texts = [
        "DeepSeek API 提供聊天模型和 Embedding 模型，使用方式类似 OpenAI。",
        "n8n 是一个开源的工作流自动化工具，可以连接各种 API 和 AI 服务。",
        "Qdrant 是 Rust 编写的高性能向量数据库，支持 HNSW 索引和 Payload 过滤。",
        "RAG 检索增强生成的核心是将知识切片、向量化、存储后在查询时召回。",
    ]
    print(f"\n📝 准备 {len(test_texts)} 段测试文本")

    # 3. 生成 Embeddings
    print("\n🧠 生成 Embeddings...")
    t0 = time.time()
    vectors = emb.embed_batch(test_texts)
    t1 = time.time()
    print(f"   ✅ {len(vectors)} 个向量生成完成，耗时 {t1 - t0:.1f}s")

    # 4. Upsert 到 Qdrant
    print("\n💾 写入 Qdrant...")
    ids = list(range(len(test_texts)))
    payloads = [
        {"text": t, "source_type": "test", "index": i}
        for i, t in enumerate(test_texts)
    ]
    store.upsert(ids, vectors, payloads)
    info = store.get_collection_info()
    print(f"   ✅ collection '{info['name']}' 现有 {info['vectors_count']} 条")

    # 5. 搜索测试
    print("\n🔍 搜索测试...")
    queries = [
        "向量数据库",
        "工作流自动化",
    ]
    for q in queries:
        qvec = emb.embed(q)
        results = store.search(qvec, top_k=2)
        print(f"\n   Query: '{q}'")
        for r in results:
            text_preview = r["payload"]["text"][:50] + "..."
            print(f"   → [{r['score']}] {text_preview}")

    print("\n" + "=" * 60)
    print("✅ Step 2 全部通过！向量层端到端可用。")
    print("=" * 60)


if __name__ == "__main__":
    main()
