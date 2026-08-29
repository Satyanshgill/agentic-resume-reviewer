from dotenv import load_dotenv
import psycopg2

class PostgresHelper:

    def __init__(self):
        return

    def get_connection(self):
        conn = psycopg2.connect(
            host="localhost",
            port=5432,
            dbname="rag",
            user="postgres",
            password="postgres"
        )

        cur = conn.cursor()
        return conn, cur

    def close_connection(self, cur, conn):
        cur.close()
        conn.close()
