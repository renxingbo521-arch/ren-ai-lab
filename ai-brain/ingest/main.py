"""
知识导入主入口

流程：扫描目录 → 读取文件 → 切片 → 批量 Embedding → upsert 到 Qdrant

运行：python -m ingest.main --sources ../ren-ai-lab
     python -m ingest.main --sources ../ren-ai-lab --clear-first
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# 确保项目根在 path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.sources import discover_files
from ingest.splitter import split_file
from vector import DeepSeekEmbeddings, QdrantVectorStore

# Graph RAG 导入（可选，失败不影响主流程）
try:
    from graph.entity_extractor import EntityExtractor
    from graph.graph_builder import KnowledgeGraph
    GRAPH_AVAILABLE = True
except ImportError:
    GRAPH_AVAILABLE = False

load_dotenv()

# 支持的文件类型 → source_type 映射
SOURCE_TYPE_MAP = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".py": "code",
    ".js": "code",
    ".ts": "code",
    ".json": "code",
    ".yml": "code",
    ".yaml": "code",
}


def main():
    parser = argparse.ArgumentParser(description="Xingbo AI Brain — 知识导入")
    parser.add_argument(
        "--sources",
        type=str,
        default=os.getenv("SOURCE_DIRS", "../ren-ai-lab"),
        help="知识源目录，多个用逗号分隔",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=int(os.getenv("CHUNK_SIZE", "500")),
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=int(os.getenv("CHUNK_OVERLAP", "50")),
    )
    parser.add_argument(
        "--clear-first",
        action="store_true",
        help="导入前清空 collection（⚠️ 会删除已有数据）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="每批 embedding 的 chunk 数（DeepSeek 建议 ≤ 256）",
    )
    args = parser.parse_args()

    # ---------- 初始化 ----------
    print("=" * 60)
    print("🧠 Xingbo AI Brain — 知识导入")
    print("=" * 60)

    source_dirs = [s.strip() for s in args.sources.split(",")]
    emb = DeepSeekEmbeddings()
    store = QdrantVectorStore(vector_size=emb.dim)

    if args.clear_first:
        print("\n🗑️ --clear-first 已设置，删除 collection...")
        store.delete_collection()

    store.ensure_collection()

    # ---------- 发现文件 ----------
    print(f"\n📂 扫描 {len(source_dirs)} 个源目录...")
    files = discover_files(source_dirs)
    print(f"   发现 {len(files)} 个可导入文件")

    if not files:
        print("\n❌ 没有找到可导入的文件。检查 --sources 路径。")
        return

    # ---------- 切片 ----------
    print(f"\n✂️  切片中 (chunk={args.chunk_size}, overlap={args.chunk_overlap})...")
    all_chunks: List[str] = []
    all_payloads: List[dict] = []

    for file_path, source_name in files:
        ext = file_path.suffix.lower()
        source_type = SOURCE_TYPE_MAP.get(ext, "other")

        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            print(f"   ⚠️ 读取失败 {file_path}: {e}")
            continue

        chunks = split_file(str(file_path), content, args.chunk_size, args.chunk_overlap)

        for i, chunk_text in enumerate(chunks):
            all_chunks.append(chunk_text)
            all_payloads.append({
                "text": chunk_text,
                "source": source_name,
                "source_type": source_type,
                "file": str(file_path),
                "chunk_index": i,
                "total_chunks_for_file": len(chunks),
            })

    print(f"   切片完成：{len(all_chunks)} 个 chunks (来自 {len(files)} 个文件)")

    if not all_chunks:
        print("\n❌ 没有可导入的内容。")
        return

    # ---------- Embedding + Upsert ----------
    print(f"\n🧠 Embedding + Upsert (batch_size={args.batch_size})...")
    t0 = time.time()
    next_id = store.get_collection_info().get("vectors_count", 0)

    for i in range(0, len(all_chunks), args.batch_size):
        batch_texts = all_chunks[i : i + args.batch_size]
        batch_payloads = all_payloads[i : i + args.batch_size]
        batch_ids = list(range(next_id, next_id + len(batch_texts)))
        next_id += len(batch_texts)

        # Embedding
        vectors = emb.embed_batch(batch_texts)

        # Upsert
        store.upsert(batch_ids, vectors, batch_payloads)

        progress = min(i + args.batch_size, len(all_chunks))
        print(f"   [{progress}/{len(all_chunks)}] ✅")

    t1 = time.time()

    # ---------- Graph RAG: 实体提取 + 图谱构建 ----------
    if GRAPH_AVAILABLE:
        print("\n🪢 Graph RAG: 实体提取 + 图谱构建...")
        t2 = time.time()
        
        # 构造带 id 的 chunks（用 payload index 当 chunk_id）
        chunks_with_id = [
            {"id": i, "text": p["text"], "payload": p}
            for i, p in enumerate(all_payloads)
        ]
        
        extractor = EntityExtractor(top_k_per_chunk=15)
        chunks_with_entities = extractor.extract_entities_batch(chunks_with_id)
        
        kg = KnowledgeGraph(persist_path="data/graph.pkl")
        kg.build_from_chunks(chunks_with_entities)
        
        print(f"   ⏳ 图谱构建耗时: {time.time() - t2:.1f}s")

    # ---------- 完成 ----------
    info = store.get_collection_info()
    print("\n" + "=" * 60)
    print(f"✅ 导入完成！耗时 {t1 - t0:.1f}s")
    print(f"   Collection: {info['name']}")
    print(f"   总 chunks:  {info['vectors_count']}")
    print(f"   文件来源:   {len(files)} 个")
    print("=" * 60)
    print("\n🔍 下一步：运行检索 API")
    print("   uvicorn api.search:app --host 0.0.0.0 --port 8001 --reload")


if __name__ == "__main__":
    main()
