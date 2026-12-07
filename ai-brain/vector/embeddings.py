"""
本地 Embedding — sentence-transformers 免费离线

模型：all-MiniLM-L6-v2（384 维，通用中英文，CPU 可用）
首次加载自动下载约 80MB，之后完全离线

切换模型只需改 DEFAULT_MODEL：
  - all-MiniLM-L6-v2        → 384维，英文通用，CPU快
  - shibing624/text2vec-base-chinese → 768维，中文好
  - BAAI/bge-small-zh-v1.5  → 512维，中文好
"""
from __future__ import annotations

from typing import List

import numpy as np

# 懒加载：首次使用时才加载模型，避免 import 就卡
_model = None
# Phase 2 切换为中文模型（512维，效果好且轻量）
# 可选模型：
#   - BAAI/bge-small-zh-v1.5        512维 中文推荐（默认）
#   - shibing624/text2vec-base-chinese  768维 中文备选
#   - all-MiniLM-L6-v2              384维 英文通用
_DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        print(f"⏳ 加载 Embedding 模型: {_DEFAULT_MODEL} ...")
        _model = SentenceTransformer(_DEFAULT_MODEL)
        print(f"✅ 模型加载完成，dim={_model.get_sentence_embedding_dimension()}")
    return _model


class LocalEmbeddings:
    """本地 sentence-transformers Embeddings（免费离线）"""

    def __init__(self, model_name: str = _DEFAULT_MODEL):
        global _DEFAULT_MODEL
        _DEFAULT_MODEL = model_name
        self._model_name = model_name

    def embed(self, text: str) -> List[float]:
        """单段文本 embedding"""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量 embedding"""
        if not texts:
            return []
        model = _get_model()
        vectors = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        # numpy → list[float]
        if isinstance(vectors, np.ndarray):
            return vectors.tolist()
        return [list(v) for v in vectors]

    @property
    def dim(self) -> int:
        model = _get_model()
        return model.get_sentence_embedding_dimension()


# 向后兼容别名（DeepSeek 已废弃 Embeddings API）
class DeepSeekEmbeddings(LocalEmbeddings):
    """兼容旧名称 — 实际使用本地模型"""
    pass
