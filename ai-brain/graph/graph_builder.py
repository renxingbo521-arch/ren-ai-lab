"""
图构建 + 持久化

关系类型:
  - co_occur: 两个实体在同一个 chunk 里出现 (A ↔ B, weight=共现次数)
  - contains: 文件 → chunk (A → B, 指向关系)
  - has_entity: chunk → 实体 (A → B)
  - same_source: 同一文件的 chunks 之间

存储: pickle (.graph.pkl) — 下次导入直接 load
"""
from __future__ import annotations

import os
import pickle
import networkx as nx
from typing import List, Dict, Optional, Tuple
from collections import Counter


class KnowledgeGraph:
    """NetworkX 图封装 — 支持实体/关系增删查存"""

    def __init__(self, persist_path: str = "data/graph.pkl"):
        self.persist_path = persist_path
        self.graph = nx.Graph()  # 无向图（实体间关系）
        self._chunk_info: Dict[int, Dict] = {}  # chunk_id → payload
        
    # ============ 持久化 ============
    
    def save(self, path: Optional[str] = None):
        path = path or self.persist_path
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        data = {
            "graph": self.graph,
            "chunk_info": self._chunk_info,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path: Optional[str] = None) -> bool:
        path = path or self.persist_path
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.graph = data["graph"]
        self._chunk_info = data.get("chunk_info", {})
        return True

    def clear(self):
        self.graph = nx.Graph()
        self._chunk_info = {}

    # ============ 构建 ============
    
    def build_from_chunks(self, chunks: List[Dict], entities_key: str = "entities"):
        """
        从带实体标注的 chunks 构建图谱
        
        chunks: [{"id": 0, "text": "...", "entities": [...], "payload": {...}}, ...]
        """
        self.clear()
        
        # 1. 添加所有 chunk 节点
        for chunk in chunks:
            cid = chunk.get("id", chunk.get("chunk_index", 0))
            self._chunk_info[cid] = chunk.get("payload", {})
            self.graph.add_node(f"chunk_{cid}", type="chunk", chunk_id=cid)
        
        # 2. 实体 + 共现关系
        co_occur_counter = Counter()
        chunk_has_entities: Dict[int, List[str]] = {}
        
        for chunk in chunks:
            cid = chunk.get("id", chunk.get("chunk_index", 0))
            entities = chunk.get(entities_key, [])
            
            for ent in entities:
                # 实体节点
                self.graph.add_node(f"ent_{ent}", type="entity", name=ent)
                # chunk → 实体
                self.graph.add_edge(f"chunk_{cid}", f"ent_{ent}", 
                                   relation="has_entity", weight=1.0)
            
            # 共现（同一 chunk 内的实体对）
            for i in range(len(entities)):
                for j in range(i + 1, len(entities)):
                    pair = tuple(sorted([entities[i], entities[j]]))
                    co_occur_counter[pair] += 1
            
            chunk_has_entities[cid] = entities

        # 3. 实体间 co_occur 边（权重 = 共现次数）
        for (a, b), weight in co_occur_counter.most_common():
            if weight < 2:
                continue  # 过滤只共现 1 次的弱关系
            self.graph.add_edge(
                f"ent_{a}", f"ent_{b}", 
                relation="co_occur", 
                weight=float(weight)
            )

        # 4. 文件 → chunk 的 contains 关系（通过 source 字段）
        source_chunks: Dict[str, List[int]] = {}
        for chunk in chunks:
            cid = chunk.get("id", chunk.get("chunk_index", 0))
            src = chunk.get("payload", {}).get("source", "unknown")
            source_chunks.setdefault(src, []).append(cid)
        
        for src, cids in source_chunks.items():
            self.graph.add_node(f"file_{src}", type="file", name=src)
            for cid in cids:
                self.graph.add_edge(f"file_{src}", f"chunk_{cid}", 
                                   relation="contains", weight=1.0)
        
        # 5. 同一文件的 chunks 两两连边（same_source）
        for src, cids in source_chunks.items():
            if len(cids) < 2:
                continue
            for i in range(len(cids)):
                for j in range(i + 1, len(cids)):
                    self.graph.add_edge(f"chunk_{cids[i]}", f"chunk_{cids[j]}",
                                       relation="same_source", weight=0.5)
        
        # 持久化
        self.save()
        
        # 打印统计
        self._print_stats()

    def _print_stats(self):
        n_nodes = self.graph.number_of_nodes()
        n_edges = self.graph.number_of_edges()
        n_entities = sum(1 for _, d in self.graph.nodes(data=True) if d.get("type") == "entity")
        n_chunks = sum(1 for _, d in self.graph.nodes(data=True) if d.get("type") == "chunk")
        n_files = sum(1 for _, d in self.graph.nodes(data=True) if d.get("type") == "file")
        print(f"🪢 知识图谱构建完成")
        print(f"   节点: {n_nodes} (实体{n_entities} + chunks{n_chunks} + 文件{n_files})")
        print(f"   边:   {n_edges}")

    # ============ 查询 ============
    
    def get_neighbor_chunks(
        self, 
        query_entities: List[str], 
        hop: int = 2,
        max_chunks: int = 15,
    ) -> List[Tuple[int, float]]:
        """
        根据 query 实体找到关联 chunks
        
        流程:
          query 实体 → 1-2 跳邻居 → 收集所有 chunk 节点 → 按关联强度排序
        
        Returns:
            [(chunk_id, score), ...]  关联度越高越靠前
        """
        scored_chunks: Dict[int, float] = {}
        
        for qent in query_entities:
            node = f"ent_{qent}"
            if node not in self.graph:
                continue
            
            # BFS 1-2 跳
            for current_hop in range(1, hop + 1):
                neighbors = nx.single_source_shortest_path_length(
                    self.graph, node, cutoff=current_hop
                )
                # 只取恰好 current_hop 距离的节点
                hop_neighbors = [n for n, d in neighbors.items() if d == current_hop]
                
                for nb in hop_neighbors:
                    if self.graph.nodes[nb].get("type") == "chunk":
                        cid = self.graph.nodes[nb]["chunk_id"]
                        # hop 越近分越高
                        score = 1.0 / current_hop
                        scored_chunks[cid] = scored_chunks.get(cid, 0) + score
        
        # 排序 + 去重
        ranked = sorted(scored_chunks.items(), key=lambda x: x[1], reverse=True)
        return ranked[:max_chunks]

    def get_chunk_payload(self, chunk_id: int) -> Optional[Dict]:
        return self._chunk_info.get(chunk_id)

    # ============ 可视化 ============
    
    def export_graph_data(self) -> Dict:
        """导出前端可视化用的数据"""
        nodes = []
        edges = []
        
        type_colors = {"entity": "#66c2a5", "chunk": "#8da0cb", "file": "#fc8d62"}
        
        for node, data in self.graph.nodes(data=True):
            ntype = data.get("type", "unknown")
            nodes.append({
                "id": node,
                "label": data.get("name", node),
                "type": ntype,
                "color": type_colors.get(ntype, "#888"),
            })
        
        for u, v, data in self.graph.edges(data=True):
            edges.append({
                "source": u,
                "target": v,
                "relation": data.get("relation", ""),
                "weight": data.get("weight", 1.0),
            })
        
        return {"nodes": nodes, "edges": edges}

    def visualize_pyvis(self, output_path: str = "data/graph.html"):
        """生成 pyvis 交互图 HTML"""
        from pyvis.network import Network
        
        net = Network(height="800px", width="100%", notebook=False)
        type_colors = {"entity": "#66c2a5", "chunk": "#8da0cb", "file": "#fc8d62"}
        
        for node, data in self.graph.nodes(data=True):
            ntype = data.get("type", "unknown")
            label = data.get("name", node)
            size = 20 if ntype == "entity" else (15 if ntype == "chunk" else 25)
            net.add_node(node, label=label, color=type_colors.get(ntype, "#888"), size=size)
        
        for u, v, data in self.graph.edges(data=True):
            rel = data.get("relation", "")
            w = data.get("weight", 1.0)
            net.add_edge(u, v, title=rel, value=w)
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        net.write_html(output_path)
        print(f"📊 图谱可视化已生成: {output_path}")
        return output_path
