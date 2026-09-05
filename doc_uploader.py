from models import embedder, reranker
import hashlib
import pdfplumber
from typing import List
from db import PostgresHelper


class DocumentUploader:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path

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


    def embed_texts(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        if is_query:
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        return embedder.encode(texts, batch_size=100, show_progress_bar=True).tolist()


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

    def executor(self):
        db = PostgresHelper()
        conn, cur = db.get_connection()
        try:
            pdf_text = self.extract_text_from_pdf(self.pdf_path)

            # was: self.create_and_save_chunks(pdf_text)
            self.create_document_and_chunks(conn, filepath=self.pdf_path, raw_text=pdf_text)
        finally:
            db.close_connection(conn, cur)