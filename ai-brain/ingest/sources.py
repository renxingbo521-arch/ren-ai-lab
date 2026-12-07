"""
知识源发现 — 扫描目录找到所有可导入的文件
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

# 可导入的文件扩展名
ALLOWED_EXTS = {".md", ".markdown", ".txt", ".py", ".js", ".ts", ".json", ".yml", ".yaml"}

# 跳过的目录
SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".trae",
    ".trae-html-share-packages",
    "venv",
    ".venv",
}


def discover_files(source_dirs: List[str]) -> List[Tuple[Path, str]]:
    """
    扫描目录，返回 [(file_path, relative_source_name), ...]

    返回的 source_name 是用于 payload 中标识来源的相对路径
    """
    results = []

    for src in source_dirs:
        root = Path(src).resolve()
        if not root.exists():
            print(f"  ⚠️ 跳过不存在的目录: {root}")
            continue

        for file_path in root.rglob("*"):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in ALLOWED_EXTS:
                continue
            # 跳过隐藏目录内的文件
            if any(part in SKIP_DIRS or part.startswith(".") for part in file_path.parts):
                continue

            # 计算相对路径作为 source 标识
            try:
                rel = file_path.relative_to(root)
            except ValueError:
                rel = file_path.name

            results.append((file_path, str(rel)))

    return results
