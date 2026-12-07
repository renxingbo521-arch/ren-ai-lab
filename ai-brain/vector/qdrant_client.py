"""
Qdrant 向量存储封装
Docker: docker compose up -d  →  localhost:6333
Web UI: http://localhost:6333/dashboard
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

load_dotenv()


class QdrantVectorStore:
    """Qdrant 向量存储封装"""

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        collection_name: Optional[str] = None,
        vector_size: int = 1024,
    ):
        self.host = host or os.getenv("QDRANT_HOST", "localhost")
        self.port = int(port or os.getenv("QDRANT_PORT", "6333"))
        self.collection_name = collection_name or os.getenv(
            "QDRANT_COLLECTION", "xingbo_knowledge"
        )
        self.vector_size = vector_size

        self.client = QdrantClient(host=self.host, port=self.port)

    # ---------- Collection 管理 ----------

    def ensure_collection(self) -> None:
        """确保 collection 存在，不存在则创建"""
        existing = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in existing)

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            print(f"✅ Collection '{self.collection_name}' 创建成功")
        else:
            print(f"✅ Collection '{self.collection_name}' 已存在")

    def get_collection_info(self) -> Dict[str, Any]:
        """获取 collection 信息"""
        info = self.client.get_collection(self.collection_name)
        # qdrant-client 不同版本属性名不同，兼容处理
        return {
            "name": getattr(info, "name", self.collection_name),
            "vectors_count": getattr(info, "points_count", None) or getattr(info, "vectors_count", 0) or 0,
            "vector_size": self.vector_size,
        }

    # ---------- 写入 ----------

    def upsert(
        self,
        ids: List[int],
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
    ) -> None:
        """批量 upsert 向量 + payload"""
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(id=pid, vector=vec, payload=payload)
                for pid, vec, payload in zip(ids, vectors, payloads)
            ],
        )

    def delete_collection(self) -> None:
        """删除整个 collection（⚠️ 危险）"""
        self.client.delete_collection(self.collection_name)
        print(f"🗑️ Collection '{self.collection_name}' 已删除")

    # ---------- 检索 ----------

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        source_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        向量相似度搜索

        返回 list of {score, id, payload}
        """
        filter_condition = None
        if source_type:
            filter_condition = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source_type",
                        match=models.MatchValue(value=source_type),
                    )
                ]
            )

        # qdrant-client 1.20+ 用 query_points 统一端点
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            query_filter=filter_condition,
            with_payload=True,
        )
        results = response.points

        return [
            {
                "score": round(getattr(r, "score", 0) or 0, 4),
                "id": str(r.id),
                "payload": r.payload or {},
            }
            for r in results
        ]
