"""后端运行时目录解析工具（全部基于相对路径与环境变量，禁止硬编码本机路径）。"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_repo_root() -> Path:
    """返回项目仓库根目录。"""
    return REPO_ROOT


def storage_dir() -> Path:
    """解析并创建运行时存储根目录，可通过 PSS_STORAGE_DIR 覆盖。"""
    raw = os.environ.get("PSS_STORAGE_DIR") or "storage"
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = REPO_ROOT / p
    p = p.resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def uploads_dir() -> Path:
    """上传视频目录：storage/uploads。"""
    p = storage_dir() / "uploads"
    p.mkdir(parents=True, exist_ok=True)
    return p


def outputs_dir() -> Path:
    """脱敏输出视频目录：storage/outputs。"""
    p = storage_dir() / "outputs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def audits_dir() -> Path:
    """审计报告截图目录：storage/audits。"""
    p = storage_dir() / "audits"
    p.mkdir(parents=True, exist_ok=True)
    return p


def whitelists_dir() -> Path:
    """白名单参考图片目录：storage/whitelists。"""
    p = storage_dir() / "whitelists"
    p.mkdir(parents=True, exist_ok=True)
    return p


def db_path() -> Path:
    """SQLite 数据库文件路径，可通过 PSS_DB_PATH 覆盖。"""
    raw = os.environ.get("PSS_DB_PATH")
    if raw:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = REPO_ROOT / p
        p = p.resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return storage_dir() / "privacy_shield.db"


def ensure_storage_layout() -> None:
    """确保全部运行时子目录存在。"""
    uploads_dir()
    outputs_dir()
    audits_dir()
    whitelists_dir()
