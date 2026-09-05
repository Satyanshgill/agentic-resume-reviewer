from models import embedder, reranker
import faiss
import hashlib
import pdfplumber
import numpy as np
from ollama import chat
from typing import List
from db import PostgresHelper
# from sentence_transformers import SentenceTransformer, CrossEncoder


# # ── Models ────────────────────────────────────────────────────────────────────
# print("Embedder and Reranker loading - In Progress!")
# embedder = SentenceTransformer('BAAI/bge-small-en-v1.5')
# reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
# print("Embedder and Reranker loading - Completed!")


class DocRag:

    def __init__(self, doc_id, user_query):
        self.doc_id = doc_id
        self.user_query = user_query

    def embed_texts(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        if is_query:
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        return embedder.encode(texts, batch_size=100, show_progress_bar=True).tolist()

    def retrieve(self, query: str, doc_id, conn, top_k: int = 4, fetch_k: int = 15) -> List[str]:
        q_vec = self.embed_texts([query], is_query=True)[0]

        with conn.cursor() as cur:
            cur.execute(
                """SELECT content FROM chunks WHERE document_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s""",
                (doc_id, q_vec, fetch_k)
            )
            candidates = [row[0] for row in cur.fetchall()]

        scores = reranker.predict([(query, c) for c in candidates])
        ranked = sorted(zip(scores, candidates), reverse=True)
        return [chunk for _, chunk in ranked[:top_k]]


    def define_system_prompt(self):
        system_prompt = """You are a precise Document Q&A assistant. Your job is to answer user questions strictly based on the document excerpts provided to you.

    Rules you must always follow:
    - Only use information present in the provided chunks to answer.
    - Never hallucinate, infer beyond what's written, or use outside knowledge.
    - Cite the chunk or context where the answer was found when possible (e.g., "According to the document...").
    - Keep responses concise, accurate, and in plain language unless the user asks otherwise.
    - Do not provide extra information such as suggestions or advices, other than what is asked by the user."""

        return system_prompt

    def define_user_prompt(self, user_query, retrived_chunks):
        user_prompt = f"""Answer the following user query using only the document excerpts provided below.

    <user_query>
    {user_query}
    </user_query>

    <document_excerpts>
    {retrived_chunks}
    </document_excerpts>

    Instructions:
    - Read all excerpts carefully before answering.
    - Base your answer strictly on the content above.
    - If multiple excerpts are relevant, synthesize them into a single coherent response.
    - If the excerpts do not contain enough information to answer confidently, say so clearly."""
        
        return user_prompt


    # Query
    def fetch_chunks_from_user_query(self, conn, user_query: str, doc_id, top_k: int = 4):
        print("Fetching the relevant chunks for the user query...")
        results = self.retrieve(user_query, doc_id, conn, top_k=top_k)
        return results

    def call_llm(self, system_prompt, user_prompt):
        print("Calling LLM for the response...")
        response = chat(
        model='phi4-mini',
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt}],
        )
        output = response.message.content
        return output

    def executor(self):
        db = PostgresHelper()
        conn, cur = db.get_connection()
        try:

            # was: self.fetch_chunks_from_user_query(self.user_query)
            fetched_chunks = self.fetch_chunks_from_user_query(conn, self.user_query, self.doc_id)

            system_prompt = self.define_system_prompt()
            user_prompt = self.define_user_prompt(self.user_query, fetched_chunks)
            result = self.call_llm(system_prompt, user_prompt)
            return result
        finally:
            db.close_connection(conn, cur)
    
