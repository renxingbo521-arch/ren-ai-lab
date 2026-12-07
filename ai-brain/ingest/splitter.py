"""
文本切片策略
使用 LangChain TextSplitters，对 Markdown 和代码分别处理
"""
from __future__ import annotations

from typing import List

from langchain_text_splitters import (
    Language,
    MarkdownTextSplitter,
    RecursiveCharacterTextSplitter,
)


def get_splitter(file_path: str, chunk_size: int = 500, chunk_overlap: int = 50):
    """根据文件扩展名选择合适的 splitter"""
    ext = file_path.lower().rsplit(".", 1)[-1] if "." in file_path else ""

    if ext == "md" or file_path.lower().endswith(".markdown"):
        return MarkdownTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    # 代码文件（langchain_text_splitters 新版本已移除 Language.JSON/YAML）
    # 只保留明确支持的语言，其他回退到通用 splitter
    code_langs = {
        "py": Language.PYTHON,
        "js": Language.JS,
        "ts": Language.TS,
        "go": Language.GO,
        "rs": Language.RUST,
        "java": Language.JAVA,
    }
    if ext in code_langs:
        return RecursiveCharacterTextSplitter.from_language(
            language=code_langs[ext],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    # 默认通用 splitter
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def split_file(
    file_path: str,
    content: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[str]:
    """将单个文件内容切片，返回文本块列表"""
    if not content.strip():
        return []

    splitter = get_splitter(file_path, chunk_size, chunk_overlap)
    chunks = splitter.split_text(content)
    return chunks
