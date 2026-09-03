import os
import shutil
from doc_rag import DocRag
from db import PostgresHelper

class GeneralController:

    def __init__(self):
        self.UPLOAD_DIR = "uploaded_files"
        return
    
    def upload_doc_and_save_to_db(self, file):
        """Accepts a PDF file upload and stores it temporarily."""
        db = PostgresHelper()
        conn, cur = db.get_connection()
        try:
            os.makedirs(self.UPLOAD_DIR, exist_ok=True)
            file_path = os.path.join(self.UPLOAD_DIR, file.filename)
        
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            # conn, cur = PostgresHelper().get_connection()
            cur.execute("INSERT INTO upload_document (doc_id, doc_name, upload_time, upload_status, doc_path) VALUES (%s, %s, NOW(), %s, %s)",
                        (1, file.filename, "SUCCESS", file_path))
            conn.commit()
        except Exception as e:
            print(f"Error in Uploading Document: {e}")
            conn.rollback()
            cur.execute("INSERT INTO upload_document (doc_name, upload_time, upload_status, doc_path) VALUES (%s, %s, NOW(), %s, NULL)",
                                    (file.filename, "FAILED"))
            db.close_connection(conn, cur)


    def fetch_path_for_doc(self, doc_id):
        db = PostgresHelper()
        conn, cur = db.get_connection()
        try:
            cur.execute("SELECT doc_path from upload_document where doc_id = %s and upload_status = 'SUCCESS'", (doc_id))
            rows = cur.fetchone()

            doc_path = rows[0]
            return doc_path
        except Exception as e:
            print(f"Error in fetch_path_for_doc(): {e}")
            db.close_connection(conn, cur)


    def execute_query(self, doc_id, user_query):
        try:
            file_path = self.fetch_path_for_doc(doc_id)

            rag = DocRag(pdf_path=file_path, user_query=user_query)
            result = rag.executor()

            return result
        except Exception as e:
            print(f"Exception in execute_query(): {e}")


    def fetch_records_from_db(self):
        db = PostgresHelper()
        conn, cur = db.get_connection()
        try:
            cur.execute("SELECT * from upload_document")
            rows = cur.fetchone()

            result = rows[0]
            print(f"Result : {rows}")
            return rows
        except Exception as e:
            print(f"Error in fetch_path_for_doc(): {e}")
            db.close_connection(conn, cur)