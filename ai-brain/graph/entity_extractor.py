"""
实体提取 — 轻量中文关键词/实体识别

方法: jieba 分词 → 过滤停用词/单字/纯符号 → 保留名词/动词 → 统计 top-N

零依赖（除了 jieba），不需要 LLM。效果够用。
"""
from __future__ import annotations

import re
from typing import List, Dict, Set
from collections import Counter


# 轻量停用词（可扩展）
STOPWORDS: Set[str] = {
    # 虚词
    "的", "了", "是", "在", "和", "与", "及", "或", "但", "而", "也",
    "这", "那", "这个", "那个", "这些", "那些", "其", "它", "他", "她",
    "我", "你", "我们", "你们", "他们", "自己",
    "有", "没有", "无", "不", "没", "不是", "不会", "不能",
    "要", "可以", "可能", "应该", "需要", "会", "能", "必须",
    "被", "把", "让", "给", "从", "向", "对", "关于", "对于",
    "为", "为了", "以", "因为", "由于", "所以", "因此",
    "如果", "虽然", "但是", "而且", "并且", "或者", "以及",
    # 英文停用词
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "under", "over", "again", "further", "then", "once", "here",
    "there", "when", "where", "why", "how", "all", "both", "each", "few",
    "more", "most", "other", "some", "such", "no", "nor", "not", "only",
    "own", "same", "so", "than", "too", "very", "just", "about", "up",
    "out", "off", "down", "also", "any",
}

# 单字过滤（无意义单字）
SINGLE_CHAR_BAD = set("的了是在和与或但而也这那其它他她我你有要会能不会不能不没了可")


def _lazy_import_jieba():
    """延迟加载 jieba（首次调用才初始化词典）"""
    import jieba
    import jieba.analyse
    return jieba


class EntityExtractor:
    """从文本中提取关键实体/关键词"""

    def __init__(self, top_k_per_chunk: int = 15, min_len: int = 2):
        self.top_k = top_k_per_chunk
        self.min_len = min_len
        self._jieba = None

    def _get_jieba(self):
        if self._jieba is None:
            self._jieba = _lazy_import_jieba()
        return self._jieba

    def extract_entities(self, text: str, use_tfidf: bool = True) -> List[str]:
        """
        从单段文本提取实体
        
        Args:
            text: 输入文本
            use_tfidf: True=jieba TF-IDF 加权，False=纯分词+频率
        
        Returns:
            实体/关键词列表 (去重, 已排序)
        """
        if not text or len(text.strip()) < 3:
            return []

        jieba = self._get_jieba()

        if use_tfidf:
            # TF-IDF 关键词提取（更准）
            tags = jieba.analyse.extract_tags(text, topK=self.top_k * 2, withWeight=True)
            entities = []
            for word, weight in tags:
                if self._is_valid(word):
                    entities.append(word)
                if len(entities) >= self.top_k:
                    break
            return entities
        else:
            # 纯分词 + 频率
            tokens = jieba.lcut(text)
            tokens = [t.strip() for t in tokens if self._is_valid(t)]
            counter = Counter(tokens)
            return [w for w, _ in counter.most_common(self.top_k)]

    def extract_entities_batch(self, chunks: List[Dict]) -> List[Dict]:
        """
        批量提取 — 同时提取全局 top 实体（跨 chunk 去重）
        
        Args:
            chunks: [{"id": 0, "text": "...", "payload": {...}}, ...]
        
        Returns:
            同样结构，新增 "entities" 字段
        """
        jieba = self._get_jieba()
        
        # 1. 全局 TF-IDF（跨所有 chunk）
        all_texts = [c.get("text", "") for c in chunks]
        corpus = " ".join(all_texts)
        top_global = jieba.analyse.extract_tags(
            corpus, topK=100, withWeight=True
        )
        global_entities = {w for w, _ in top_global if self._is_valid(w)}

        # 2. 每个 chunk 的实体
        for chunk in chunks:
            text = chunk.get("text", "")
            local = self.extract_entities(text, use_tfidf=True)
            # 与全局 top 实体交集（过滤噪音）
            filtered = [e for e in local if e in global_entities][:self.top_k]
            chunk["entities"] = filtered

        return chunks

    @staticmethod
    def _is_valid(word: str) -> bool:
        """判断词是否有效（非停用词、非单字、非纯数字/符号）"""
        if not word or len(word.strip()) < 2:
            return False
        word = word.strip().lower()
        if word in STOPWORDS:
            return False
        if all(c in SINGLE_CHAR_BAD for c in word):
            return False
        # 纯数字/符号/英文短串
        if re.match(r'^[\d\s\W_]+$', word):
            return False
        if re.match(r'^[a-z]{1,2}$', word):  # 2字母以下英文
            return False
        return True
