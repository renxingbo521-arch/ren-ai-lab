"""Phase 1 基础冒烟测试 — 不调 API"""
import sys
sys.path.insert(0, ".")

from ingest.splitter import split_file
from ingest.sources import discover_files
from vector import QdrantVectorStore

print("✅ 所有模块 import 成功")

# splitter
chunks = split_file("test.md", "# Hello\n\nThis is a test markdown file.\n\n## Section\n\nMore content here for testing the splitter.", 100, 10)
print(f"✅ splitter 工作正常，{len(chunks)} 个 chunk")

# Qdrant 连通
store = QdrantVectorStore()
store.ensure_collection()
info = store.get_collection_info()
print(f"✅ Qdrant 连通，collection={info['name']}, vectors={info['vectors_count']}")

print("\n✅ Step 1-2 基础验证全部通过！")
print("⏳ 下一步需要 DEEPSEEK_API_KEY 才能跑 Embedding")
