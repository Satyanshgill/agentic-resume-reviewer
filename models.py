from sentence_transformers import SentenceTransformer, CrossEncoder


# ── Models ────────────────────────────────────────────────────────────────────
print("Embedder and Reranker loading - In Progress!")
embedder = SentenceTransformer('BAAI/bge-small-en-v1.5')
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
print("Embedder and Reranker loading - Completed!")