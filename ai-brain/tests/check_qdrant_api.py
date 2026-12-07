"""看 query_points 签名"""
from qdrant_client import QdrantClient, models
import inspect

sig = inspect.signature(QdrantClient.query_points)
print("query_points params:", list(sig.parameters.keys()))
print()
help(QdrantClient.query_points)
