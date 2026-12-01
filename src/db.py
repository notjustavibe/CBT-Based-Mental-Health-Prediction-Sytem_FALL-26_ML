"""
MindCheck "filing cabinet" - a tiny SQLite helper (Step 6).

The notebooks only use these functions:
    init_db()                         create the tables if they don't exist
    create_user(...) -> user_id       add a user profile
    get_user(user_id)                 look a user up by id
    get_user_by_username(username)    look a user up by username
    save_assessment(user_id, answers, report) -> assessment_id
    list_assessments(user_id)         newest first, one row per saved report
    get_assessment(assessment_id)     one saved report including full JSON

Rows come back as sqlite3.Row objects, so dict(row) works.
The database file (mindcheck.db) lives in the repository root.
"""
import json
import sqlite3
import datetime
from contextlib import closing
from pathlib import Path

DB_PATH = str(Path(__file__).resolve().parent.parent / "mindcheck.db")


def _connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """Create the 'users' and 'assessments' tables if they are missing."""
    with closing(_connect()) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT NOT NULL UNIQUE,
                full_name     TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                gender        TEXT,
                age_group     TEXT,
                country       TEXT,
                created_at    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS assessments (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id        INTEGER NOT NULL REFERENCES users(id),
                created_at     TEXT NOT NULL,
                patient_name   TEXT,
                country        TEXT,
                overall_label  TEXT,
                overall_score  REAL,
                confidence     REAL,
                logistic_label TEXT,
                answers_json   TEXT,
                report_json    TEXT
            );
            """
        )


def create_user(username, full_name, password_hash, gender=None, age_group=None, country=None):
    """Add a user and return the new user id."""
    now = datetime.datetime.now().isoformat(timespec="seconds")
    with closing(_connect()) as conn, conn:
        cursor = conn.execute(
            "INSERT INTO users (username, full_name, password_hash, gender, age_group, country, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (username, full_name, password_hash, gender, age_group, country, now),
        )
        return cursor.lastrowid


def get_user(user_id):
    with closing(_connect()) as conn:
        return conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def get_user_by_username(username):
    with closing(_connect()) as conn:
        return conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()


def save_assessment(user_id, answers, report):
    """Store one finished report (plus the raw slider answers) and return its id."""
    now = datetime.datetime.now().isoformat(timespec="seconds")
    with closing(_connect()) as conn, conn:
        cursor = conn.execute(
            "INSERT INTO assessments (user_id, created_at, patient_name, country, overall_label, "
            "overall_score, confidence, logistic_label, answers_json, report_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                now,
                report.get("patient_name"),
                report.get("demo", {}).get("country"),
                report.get("overall_label"),
                report.get("overall_score"),
                report.get("confidence"),
                report.get("logistic_label"),
                json.dumps(answers, ensure_ascii=False),
                json.dumps(report, ensure_ascii=False),
            ),
        )
        return cursor.lastrowid


def list_assessments(user_id):
    """Summary rows for one user, newest first."""
    with closing(_connect()) as conn:
        return conn.execute(
            "SELECT id, created_at, patient_name, country, overall_label, overall_score, "
            "confidence, logistic_label FROM assessments WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()


def get_assessment(assessment_id):
    with closing(_connect()) as conn:
        return conn.execute("SELECT * FROM assessments WHERE id = ?", (assessment_id,)).fetchone()
