
import sqlite3
from datetime import datetime
from pathlib import Path

from config import DB_PATH


def connect():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    with connect() as con:

        con.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                activity TEXT NOT NULL,
                scenario TEXT,
                learner_text TEXT,
                feedback TEXT,
                grammar_score REAL,
                clarity_score REAL,
                politeness_score REAL,
                relevance_score REAL
            )
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS driver_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                rating INTEGER NOT NULL,
                ease_of_use TEXT,
                helpfulness TEXT,
                comments TEXT
            )
        """)


def save_session(
    activity, scenario="", learner_text="", feedback="",
    grammar=None, clarity=None, politeness=None, relevance=None
):
    with connect() as con:
        con.execute("""
            INSERT INTO sessions
            (created_at, activity, scenario, learner_text, feedback,
             grammar_score, clarity_score, politeness_score, relevance_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(timespec="seconds"),
            activity, scenario, learner_text, feedback,
            grammar, clarity, politeness, relevance
        ))


def get_sessions():
    with connect() as con:
        return con.execute("""
            SELECT created_at, activity, scenario, learner_text, feedback,
                   grammar_score, clarity_score, politeness_score, relevance_score
            FROM sessions
            ORDER BY created_at DESC
        """).fetchall()


def save_driver_feedback(rating, ease_of_use, helpfulness, comments):
    with connect() as con:
        con.execute("""
            INSERT INTO driver_feedback
            (created_at, rating, ease_of_use, helpfulness, comments)
            VALUES (?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(timespec="seconds"),
            rating,
            ease_of_use,
            helpfulness,
            comments
        ))


def get_driver_feedback():
    with connect() as con:
        return con.execute("""
            SELECT created_at, rating, ease_of_use, helpfulness, comments
            FROM driver_feedback
            ORDER BY created_at DESC
        """).fetchall()
