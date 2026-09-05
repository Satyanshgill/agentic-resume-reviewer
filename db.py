import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

class PostgresHelper:

    def __init__(self):
        return

    def get_connection(self):
        conn = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST"),
            port=os.getenv("POSTGRES_PORT"),
            dbname=os.getenv("POSTGRES_DB"),
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PASSWORD")
        )

        cur = conn.cursor()
        return conn, cur

    def close_connection(self, cur, conn):
        cur.close()
        conn.close()
