"""SQLite 持久化存储（线程安全封装）。

使用标准库 sqlite3 配合可重入锁，保证在 FastAPI 异步事件循环与后台推理
线程之间安全读写视频、白名单、脱敏任务、审计报告以及任务请求体。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from shared.contracts import (
    PrivacyAuditReport,
    ShieldJobRequest,
    ShieldJobResult,
    VideoAsset,
    WhitelistProfile,
)
from backend.paths import db_path


class Store:
    """基于 SQLite 的结构化数据仓库。"""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self._fixed_path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._conn_path: Optional[Path] = None

    def _get_conn(self) -> sqlite3.Connection:
        target = self._fixed_path or db_path()
        with self._lock:
            if self._conn is not None and self._conn_path == target:
                return self._conn
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
            target.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(target), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            self._conn = conn
            self._conn_path = target
            self._init_schema(conn)
            return conn

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS whitelists (
                profile_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL,
                request_payload TEXT
            );
            CREATE TABLE IF NOT EXISTS audits (
                audit_id TEXT PRIMARY KEY,
                payload TEXT NOT NULL
            );
            """
        )
        conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
                self._conn_path = None

    # ---------------- 视频资产 ---------------- #

    def save_video(self, video: VideoAsset) -> None:
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                "INSERT OR REPLACE INTO videos (video_id, payload) VALUES (?, ?)",
                (video.video_id, video.model_dump_json()),
            )
            conn.commit()

    def get_video(self, video_id: str) -> Optional[VideoAsset]:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT payload FROM videos WHERE video_id = ?", (video_id,)
            ).fetchone()
            if row is None:
                return None
            return VideoAsset.model_validate_json(row["payload"])

    def list_videos(self) -> List[VideoAsset]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute("SELECT payload FROM videos ORDER BY rowid DESC").fetchall()
            return [VideoAsset.model_validate_json(r["payload"]) for r in rows]

    # ---------------- 白名单 ---------------- #

    def save_whitelist(self, profile: WhitelistProfile) -> None:
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                "INSERT OR REPLACE INTO whitelists (profile_id, payload) VALUES (?, ?)",
                (profile.profile_id, profile.model_dump_json()),
            )
            conn.commit()

    def get_whitelist(self, profile_id: str) -> Optional[WhitelistProfile]:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT payload FROM whitelists WHERE profile_id = ?", (profile_id,)
            ).fetchone()
            if row is None:
                return None
            return WhitelistProfile.model_validate_json(row["payload"])

    def list_whitelists(self) -> List[WhitelistProfile]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT payload FROM whitelists ORDER BY rowid DESC"
            ).fetchall()
            return [WhitelistProfile.model_validate_json(r["payload"]) for r in rows]

    # ---------------- 脱敏任务 ---------------- #

    def save_job(
        self, job: ShieldJobResult, request: Optional[ShieldJobRequest] = None
    ) -> None:
        with self._lock:
            conn = self._get_conn()
            req_json: Optional[str] = None
            if request is not None:
                req_json = request.model_dump_json()
            else:
                row = conn.execute(
                    "SELECT request_payload FROM jobs WHERE job_id = ?", (job.job_id,)
                ).fetchone()
                req_json = row["request_payload"] if row is not None else None
            conn.execute(
                "INSERT OR REPLACE INTO jobs (job_id, payload, request_payload) VALUES (?, ?, ?)",
                (job.job_id, job.model_dump_json(), req_json),
            )
            conn.commit()

    def update_job(self, job: ShieldJobResult) -> None:
        self.save_job(job, request=None)

    def get_job(self, job_id: str) -> Optional[ShieldJobResult]:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT payload FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            return ShieldJobResult.model_validate_json(row["payload"])

    def get_job_request(self, job_id: str) -> Optional[ShieldJobRequest]:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT request_payload FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None or not row["request_payload"]:
                return None
            return ShieldJobRequest.model_validate_json(row["request_payload"])

    def list_jobs(self) -> List[ShieldJobResult]:
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute("SELECT payload FROM jobs ORDER BY rowid DESC").fetchall()
            return [ShieldJobResult.model_validate_json(r["payload"]) for r in rows]

    # ---------------- 审计报告 ---------------- #

    def save_audit(self, report: PrivacyAuditReport) -> None:
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                "INSERT OR REPLACE INTO audits (audit_id, payload) VALUES (?, ?)",
                (report.audit_id, report.model_dump_json()),
            )
            conn.commit()

    def get_audit(self, audit_id: str) -> Optional[PrivacyAuditReport]:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT payload FROM audits WHERE audit_id = ?", (audit_id,)
            ).fetchone()
            if row is None:
                return None
            return PrivacyAuditReport.model_validate_json(row["payload"])


_default_store: Optional[Store] = None


def get_store() -> Store:
    """获取全局存储单例。"""
    global _default_store
    if _default_store is None:
        _default_store = Store()
    return _default_store
