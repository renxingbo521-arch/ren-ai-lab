"""Reranker ON vs OFF 对比测试"""
import requests, json, urllib.parse

BASE = "http://127.0.0.1:8001"
queries = [
    "n8n 工作流怎么配置 DeepSeek",
    "OKX 监控告警到 Telegram", 
    "ren-ai-lab 项目有哪些 demo",
    "workflow.json 里的 DeepSeek API Key",
    "vector database 向量数据库 Qdrant 怎么用",
]

print("=" * 70)
print("📊 RERANK ON vs OFF 对比（5 个真实查询）")
print("=" * 70)

for q in queries:
    print(f"\n🔍 Query: '{q}'")
    
    # Rerank ON
    r_on = requests.get(f"{BASE}/search", params={"q": q, "top_k": 3, "rerank": True, "recall_top_k": 20})
    # Rerank OFF
    r_off = requests.get(f"{BASE}/search", params={"q": q, "top_k": 3, "rerank": False})
    
    if r_on.status_code != 200:
        print(f"  ❌ Rerank ON error: {r_on.text[:100]}")
        continue
    
    on_data = r_on.json()["results"]
    off_data = r_off.json()["results"]
    
    # 构造 (source, score) 列表
    on_sources = [(x["source"], x["score"]) for x in on_data]
    off_sources = [(x["source"], x["score"]) for x in off_data]
    
    print(f"  {'Rerank ON:':15s}", "  ".join([f"[{s}]" for s,_ in on_sources]))
    print(f"  {'Rerank OFF:':15s}", "  ".join([f"[{s}]" for s,_ in off_sources]))
    
    # Top-1 位置变化
    if on_sources and off_sources and on_sources[0][0] != off_sources[0][0]:
        print(f"  🔄 Top-1 发生重排! OFF={off_sources[0][0].split(chr(92))[-1]} → ON={on_sources[0][0].split(chr(92))[-1]}")
    else:
        print(f"  ➡️  Top-1 相同")

print("\n" + "=" * 70)
print("✅ 完成")
