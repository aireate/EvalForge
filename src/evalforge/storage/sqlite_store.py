"""Local-first SQLite persistence for evaluation runs (no forced cloud lock-in)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from evalforge.core.models import EvalRunReport


class SQLiteRunStore:
    def __init__(self, db_path: str | Path = ".evalforge/evalforge.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    run_name TEXT NOT NULL,
                    agent_version TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    pass_rate REAL NOT NULL,
                    total_cases INTEGER NOT NULL,
                    report_json TEXT NOT NULL
                )
                """
            )

    def save_run(self, report: EvalRunReport) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO eval_runs
                (run_id, run_name, agent_version, created_at, pass_rate, total_cases, report_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.run_id,
                    report.run_name,
                    report.agent_version,
                    report.created_at.isoformat(),
                    report.pass_rate,
                    report.total_cases,
                    report.model_dump_json(),
                ),
            )

    def load_run(self, run_id: str) -> EvalRunReport:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT report_json FROM eval_runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Evaluation run '{run_id}' not found in {self.db_path}.")
        return EvalRunReport.model_validate_json(row[0])

    def list_runs(self, limit: int = 20) -> list[dict[str, object]]:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT run_id, run_name, agent_version, created_at, pass_rate, total_cases
                FROM eval_runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "run_id": r[0],
                "run_name": r[1],
                "agent_version": r[2],
                "created_at": r[3],
                "pass_rate": r[4],
                "total_cases": r[5],
            }
            for r in rows
        ]
