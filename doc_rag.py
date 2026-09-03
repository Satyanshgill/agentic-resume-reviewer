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

    def __init__(self, pdf_path, user_query):
        self.pdf_path = pdf_path
        self.user_query = user_query

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract full text from a PDF using pdfplumber.
        pdfplumber preserves layout better than pypdf for most documents.
        """
        print("Extracting Text from PDF...")
        text_parts: List[str] = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    # Prepend a page marker so chunks can reference page numbers
                    text_parts.append(f"[Page {i + 1}]\n{page_text}")
        return "\n\n".join(text_parts)


    # ── Chunking ──────────────────────────────────────────────────────────────────
    # def split_text(self, text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> List[str]:
    #     print("Splitting Text extracted from PDF...")
    #     separators = ["\n\n", "\n", ".", " "]

    #     def split_by_separator(text, separators):
    #         if not separators:
    #             return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

    #         sep = separators[0]
    #         splits = text.split(sep)
    #         chunks, current = [], ""

    #         for split in splits:
    #             if len(current) + len(split) + len(sep) <= chunk_size:
    #                 current += split + sep
    #             else:
    #                 if current:
    #                     chunks.append(current.strip())
    #                 current = split + sep

    #         if current.strip():
    #             chunks.append(current.strip())

    #         return chunks

    #     raw_chunks = split_by_separator(text, separators)

    #     overlapped = []
    #     for i, chunk in enumerate(raw_chunks):
    #         if i == 0:
    #             overlapped.append(chunk)
    #         else:
    #             prev = overlapped[-1]
    #             overlap_text = prev[-chunk_overlap:] + " " + chunk
    #             overlapped.append(overlap_text.strip())

    #     return overlapped


    def split_text(self, text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> List[str]:
        print("Splitting Text extracted from PDF...")
        
        separators = ["\n\n", "\n", ".", " "]
        
        # ── Strategy lives here, swap as needed ──
        raw_chunks = self._recursive_split(text, separators, chunk_size)
        
        # ── Overlap applied after, independently ──
        return self._apply_overlap(raw_chunks, chunk_overlap)


    def _recursive_split(self, text: str, separators: List[str], chunk_size: int) -> List[str]:
        if len(text) <= chunk_size or not separators:
            return [text]

        sep = separators[0]
        parts = text.split(sep)
        chunks, current = [], ""

        for part in parts:
            candidate = current + sep + part if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                if len(part) > chunk_size:
                    chunks.extend(self._recursive_split(part, separators[1:], chunk_size))
                    current = ""
                else:
                    current = part

        if current.strip():
            chunks.append(current.strip())

        return chunks


    def _apply_overlap(self, chunks: List[str], chunk_overlap: int) -> List[str]:
        overlapped = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped.append(chunk)
            else:
                prev_words = overlapped[-1].split()
                overlap_words, char_count = [], 0
                for word in reversed(prev_words):
                    if char_count + len(word) + 1 > chunk_overlap:
                        break
                    overlap_words.insert(0, word)
                    char_count += len(word) + 1

                overlapped.append((" ".join(overlap_words) + " " + chunk).strip())

        return overlapped


    # ── Embedding ─────────────────────────────────────────────────────────────────
    def embed_texts(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        if is_query:
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        return embedder.encode(texts, batch_size=100, show_progress_bar=True).tolist()


    # ── Build FAISS Index ─────────────────────────────────────────────────────────
    # def build_index(self, chunks: List[str]):
    #     embeddings = np.array(self.embed_texts(chunks), dtype="float32")
    #     embeddings = np.ascontiguousarray(embeddings)
    #     faiss.normalize_L2(embeddings)

    #     index = faiss.IndexFlatIP(embeddings.shape[1])
    #     index.add(embeddings)

    #     print(f"✅ Index built — {index.ntotal} vectors of dim {embeddings.shape[1]}")
        # return index

    def store_chunks(self, conn, document_id: int, chunks: List[str]):
        embeddings = self.embed_texts(chunks)
        with conn.cursor() as cur:
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
                cur.execute(
                    """INSERT INTO chunks (document_id, chunk_index, content, embedding)
                    VALUES (%s, %s, %s, %s)""",
                    (document_id, i, chunk, emb)
                )
        conn.commit()


    # # ── Save / Load ───────────────────────────────────────────────────────────────
    # def save(sefl, index, chunks: List[str], index_path: str = "index.faiss", chunks_path: str = "chunks.npy"):
    #     faiss.write_index(index, index_path)
    #     np.save(chunks_path, np.array(chunks))
    #     print(f"✅ Saved index to {index_path} and chunks to {chunks_path}")

    # def load(self, index_path: str = "index.faiss", chunks_path: str = "chunks.npy"):
    #     index = faiss.read_index(index_path)
    #     chunks = np.load(chunks_path, allow_pickle=True).tolist()
    #     print(f"✅ Loaded index with {index.ntotal} vectors")
    #     return index, chunks


    # ── Retrieve ──────────────────────────────────────────────────────────────────
    # def retrieve(self, query: str, index, chunks: List[str], top_k: int = 4, fetch_k: int = 15) -> List[str]:
    #     # Step 1: FAISS broad search
    #     q_vec = np.array(self.embed_texts([query], is_query=True), dtype="float32")
    #     q_vec = np.ascontiguousarray(q_vec)
    #     faiss.normalize_L2(q_vec)

    #     _, indices = index.search(q_vec, fetch_k)
    #     candidates = [chunks[i] for i in indices[0] if i < len(chunks)]

    #     # Step 2: Re-rank with CrossEncoder
    #     scores = reranker.predict([(query, chunk) for chunk in candidates])
    #     ranked = sorted(zip(scores, candidates), reverse=True)

    #     return [chunk for _, chunk in ranked[:top_k]]

    def retrieve(self, query: str, conn, top_k: int = 4, fetch_k: int = 15) -> List[str]:
        q_vec = self.embed_texts([query], is_query=True)[0]

        with conn.cursor() as cur:
            cur.execute(
                """SELECT content FROM chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s""",
                (q_vec, fetch_k)
            )
            candidates = [row[0] for row in cur.fetchall()]

        scores = reranker.predict([(query, c) for c in candidates])
        ranked = sorted(zip(scores, candidates), reverse=True)
        return [chunk for _, chunk in ranked[:top_k]]


    # ── Create Index and Save Chunks ──────────────────────────────────────────────────────────────────────
    # def create_and_save_chunks(self, raw_text):
    #     print("Creating Index and Saving Chunks of the splitted text...")
    #     # Build
    #     chunks = self.split_text(raw_text, chunk_size=500, chunk_overlap=100)
    #     chunks = self._apply_overlap(chunks, chunk_overlap=100)
    #     print(f"📄 Total chunks: {len(chunks)}")

    #     index = self.build_index(chunks)
    #     self.save(index, chunks)


    def compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def create_document_and_chunks(self, conn, filepath: str, raw_text: str):
        content_hash = self.compute_hash(raw_text)

        with conn.cursor() as cur:
            cur.execute("SELECT id FROM documents WHERE content_hash = %s", (content_hash,))
            existing = cur.fetchone()

        if existing:
            print(f"Document already indexed (id={existing[0]}), skipping re-embedding.")
            return existing[0]


        chunks = self.split_text(raw_text, chunk_size=500, chunk_overlap=100)
        chunks = self._apply_overlap(chunks, chunk_overlap=100)
        filename = filepath.split("/")[-1]

        with conn.cursor() as cur:
            cur.execute("INSERT INTO documents (document_name, document_path, content_hash) VALUES (%s, %s, %s) RETURNING id", (filename, filepath, content_hash))
            document_id = cur.fetchone()[0]
        conn.commit()

        self.store_chunks(conn, document_id, chunks)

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
    def fetch_chunks_from_user_query(self, conn, user_query: str, top_k: int = 4):
        print("Fetching the relevant chunks for the user query...")
        results = self.retrieve(user_query, conn, top_k=top_k)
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
            pdf_text = self.extract_text_from_pdf(self.pdf_path)

            # was: self.create_and_save_chunks(pdf_text)
            self.create_document_and_chunks(conn, filepath=self.pdf_path, raw_text=pdf_text)

            # was: self.fetch_chunks_from_user_query(self.user_query)
            fetched_chunks = self.fetch_chunks_from_user_query(conn, self.user_query)

            system_prompt = self.define_system_prompt()
            user_prompt = self.define_user_prompt(self.user_query, fetched_chunks)
            result = self.call_llm(system_prompt, user_prompt)
            return result
        finally:
            db.close_connection(conn, cur)
    
