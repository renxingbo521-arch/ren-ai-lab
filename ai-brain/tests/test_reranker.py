"""测试 Reranker 模型选型 — 中文效果 + 大小 + 速度"""
import time
import numpy as np

# 测试场景：向量检索结果 vs 人工期望
queries_docs = [
    # (query, doc, should_be_ranked_high?)
    ("n8n 工作流怎么配置 DeepSeek", 
     "workflow.json 中 Authorization Bearer sk-xxx 调用 DeepSeek API", True),
    ("n8n 工作流怎么配置 DeepSeek",
     "Qdrant 向量数据库用 Docker compose 启动", False),
    ("ren-ai-lab 有哪些 demo",
     "项目包含 AI 商机雷达 business-radar 和 OKX AI Monitor", True),
    ("ren-ai-lab 有哪些 demo",
     "BAAI/bge-small-zh-v1.5 是中文 Embedding 模型", False),
]

models_to_test = [
    ("BAAI/bge-reranker-base", "~400MB base 中文rerank"),
    ("BAAI/bge-reranker-v2-m3", "~1.3GB v2 多语言"),  
    ("BAAI/bge-reranker-large", "~1.2GB large"),
]

for model_name, desc in models_to_test:
    print(f"\n{'='*60}")
    print(f"📦 {desc}")
    print(f"   加载 {model_name}...")
    try:
        start = time.time()
        from sentence_transformers import CrossEncoder
        model = CrossEncoder(model_name)
        load_time = time.time() - start
        print(f"   ✅ 加载 {load_time:.1f}s")
        
        print(f"\n   打分测试（期望相关 > 不相关）:")
        times = []
        for q, doc, should_high in queries_docs:
            start = time.time()
            score = model.predict([(q, doc)])[0]
            t = time.time() - start
            times.append(t)
            mark = "🟢" if (should_high and score > 0.3) or (not should_high and score < 0.3) else "🟡"
            print(f"   {mark} score={score:.4f} | q='{q[:15]}...' doc='{doc[:25]}...'")
        
        avg_time = np.mean(times) * 1000
        print(f"\n   ⏱️ 平均推理: {avg_time:.0f} ms/条")
        
    except Exception as e:
        print(f"   ❌ {e}")
