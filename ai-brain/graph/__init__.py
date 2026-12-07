"""
Graph RAG — 轻量知识图谱检索增强生成

核心:
  1. 实体提取: jieba 分词 + 规则过滤 → 关键实体
  2. 关系构建: 共现(co-occur) + 路径包含(contains) + 类型关联(type)
  3. 图存储: NetworkX (内存) + pickle 持久化
  4. 图检索: query 实体 → 1-2 跳邻居 → 关联 chunks

文件结构:
  graph/
  ├── entity_extractor.py   实体提取
  ├── graph_builder.py      构建 + 持久化
  ├── graph_retriever.py    图检索 + 向量融合
  └── visualize.py          pyvis 图谱可视化
"""
