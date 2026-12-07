"""测试中文 Embedding 模型效果对比"""
from sentence_transformers import SentenceTransformer
import numpy as np

# 测试中文对
test_pairs = [
    ("DeepSeek API Key 怎么配", "DeepSeek API 使用笔记 - 基础信息 - API Key 配置"),  # 应该高
    ("什么是 RAG 检索增强生成", "RAG 原理 - 向量检索 - 语义召回"),  # 应该高
    ("n8n 工作流自动化", "n8n 工作流清单 - AI 商机雷达 - 交易监控"),  # 应该高
    ("向量数据库", "Qdrant 使用方法 - Docker 部署 - query_points"),  # 应该高
    ("DeepSeek API", "番茄炒蛋怎么做"),  # 应该低
    ("向量数据库 Qdrant", "向量数据库 PostgreSQL pgvector"),  # 中（同领域不同库）
]

models = [
    ("BAAI/bge-small-zh-v1.5", "512维 bge中文推荐"),
    ("shibing624/text2vec-base-chinese", "768维 text2vec"),
]

for model_name, label in models:
    print(f"\n{'='*60}")
    print(f"📦 模型: {label}")
    print(f"   下载/加载中...")
    try:
        model = SentenceTransformer(model_name)
        dim = model.get_sentence_embedding_dimension()
        print(f"   ✅ dim={dim}")
        
        print(f"\n   语义相似度测试（高=好）:")
        for q, doc in test_pairs:
            v1 = model.encode(q, normalize_embeddings=True)
            v2 = model.encode(doc, normalize_embeddings=True)
            sim = np.dot(v1, v2)  # cosine sim (已归一化)
            mark = "🟢" if sim > 0.5 else "🟡" if sim > 0.3 else "🔴"
            print(f"   {mark} '{q[:15]:15s}' ↔ '{doc[:15]:15s}' = {sim:.3f}")
    except Exception as e:
        print(f"   ❌ 加载失败: {e}")
