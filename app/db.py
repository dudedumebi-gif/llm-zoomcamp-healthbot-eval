"""
db.py

Simple SQLite storage for conversation logs and user feedback.
This powers the monitoring dashboard in monitoring/dashboard.py.
"""

import sqlite3
import time
import uuid
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "data" / "healthbot.db"


def get_conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return conn


def init_db():
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            timestamp REAL,
            question TEXT,
            answer TEXT,
            retriever TEXT,
            prompt_style TEXT,
            response_time_seconds REAL,
            num_sources INTEGER
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id TEXT PRIMARY KEY,
            conversation_id TEXT,
            timestamp REAL,
            rating INTEGER,  -- 1 for thumbs up, -1 for thumbs down
            FOREIGN KEY(conversation_id) REFERENCES conversations(id)
        )
    """)
    conn.commit()
    conn.close()


def log_conversation(question: str, answer: str, retriever: str, prompt_style: str,
                      response_time_seconds: float, num_sources: int) -> str:
    conv_id = str(uuid.uuid4())
    conn = get_conn()
    conn.execute(
        "INSERT INTO conversations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (conv_id, time.time(), question, answer, retriever, prompt_style,
         response_time_seconds, num_sources)
    )
    conn.commit()
    conn.close()
    return conv_id


def log_feedback(conversation_id: str, rating: int):
    conn = get_conn()
    conn.execute(
        "INSERT INTO feedback VALUES (?, ?, ?, ?)",
        (str(uuid.uuid4()), conversation_id, time.time(), rating)
    )
    conn.commit()
    conn.close()


def get_all_conversations():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM conversations ORDER BY timestamp DESC").fetchall()
    conn.close()
    return rows


def get_all_feedback():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM feedback").fetchall()
    conn.close()
    return rows
