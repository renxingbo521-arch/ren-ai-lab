"""测试完全免费的 Embedding 方案"""
import requests

texts = ["测试文本：DeepSeek 取消了 Embeddings API", "n8n 工作流自动化工具"]

# 1. HuggingFace Inference API（完全免费，无需 Key）
hf_model = "sentence-transformers/all-MiniLM-L6-v2"  # 384维，通用英文好
hf_model2 = "BAAI/bge-m3"  # 中文好，但大

print("=== 测试 HuggingFace Inference API ===")
for model in [hf_model, hf_model2]:
    try:
        r = requests.post(
            f"https://api-inference.huggingface.co/pipeline/feature-extraction/{model}",
            headers={"Authorization": "Bearer hf_free"},
            json={"inputs": texts, "options": {"wait_for_model": True}},
            timeout=30,
        )
        if r.status_code == 200:
            data = r.json()
            vec = data[0] if isinstance(data, list) else data
            print(f"✅ {model.split('/')[-1]}: dim={len(vec)}, OK!")
        else:
            print(f"❌ {model.split('/')[-1]}: {r.status_code} → {r.text[:100]}")
    except Exception as e:
        print(f"❌ {model.split('/')[-1]}: {e}")

print()
print("=== 测试本地加载（离线方案）===")
try:
    from sentence_transformers import SentenceTransformer
    print("✅ sentence-transformers 已安装")
except ImportError:
    print("❌ 未安装，可 pip install sentence-transformers")
