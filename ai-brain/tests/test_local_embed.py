"""测试本地 sentence-transformers（免费离线 Embedding）"""
from sentence_transformers import SentenceTransformer

texts = [
    "测试文本：本地 Embedding 模型",
    "n8n 工作流自动化工具",
    "向量数据库 Qdrant",
]

# 轻量模型（~23MB，384维，CPU 10ms/条）
# 先用英文模型试试能不能下载
print("⏳ 加载 all-MiniLM-L6-v2（首次运行会下载约 80MB）...")
model = SentenceTransformer("all-MiniLM-L6-v2")

vectors = model.encode(texts, show_progress_bar=False)
print(f"✅ {len(vectors)} 个向量，每个 {len(vectors[0])} 维")
print(f"✅ 耗时 {0:.1f}s 左右")

# 打印第一个向量前几个值
print(f"   向量预览: {vectors[0][:5]}...")
