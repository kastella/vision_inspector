"""
app/core/config.py
전역 앱 설정 관리 — TOML 기반
경로 상수, 로거 설정 포함
"""
from __future__ import annotations
import tomllib
import tomli_w
from pathlib import Path
from dataclasses import dataclass, field, asdict

# ─────────────────────────────────────────────
# 경로 상수 (구 app/core/paths.py)
# ─────────────────────────────────────────────
import platform

# ── 운영체제 감지 ──────────────────────────────
_SYSTEM = platform.system()   # "Windows" | "Darwin" | "Linux"

IS_WINDOWS = _SYSTEM == "Windows"
IS_MAC     = _SYSTEM == "Darwin"
IS_LINUX   = _SYSTEM == "Linux"

# ── 프로젝트 루트 (이 파일 기준 두 단계 위) ────
# app/core/config.py  →  app/  →  <PROJECT_ROOT>
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ── 주요 디렉토리 ──────────────────────────────
CONFIGS_DIR  = PROJECT_ROOT / "configs"
MODELS_DIR   = PROJECT_ROOT / "models"
LOGS_DIR     = PROJECT_ROOT / "logs"
HISTORY_DIR  = PROJECT_ROOT / "history"
VEHICLE_DB_DIR = PROJECT_ROOT / "vehicle_db"

# ── 파일 경로 ──────────────────────────────────
APP_CONFIG_FILE = CONFIGS_DIR / "app.toml"
LOG_FILE        = LOGS_DIR / "app.log"
DB_FILE         = HISTORY_DIR / "inspection.db"
IMAGES_DIR      = HISTORY_DIR / "images"


def sqlite_url(db_path: Path | str) -> str:
    """SQLAlchemy SQLite URL — Windows 절대경로 슬래시 처리 포함"""
    p = Path(db_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if IS_WINDOWS:
        # sqlite:///C:/path/to/db.db  (슬래시 3개 + 드라이브 문자)
        return f"sqlite:///{p.as_posix()}"
    return f"sqlite:///{p}"


def recipe_path(name: str) -> Path:
    return CONFIGS_DIR / f"{name}.toml"


# ─────────────────────────────────────────────
# 로거 설정 (구 app/core/logger.py)
# ─────────────────────────────────────────────
import logging
import sys


def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, level, logging.INFO))
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


# ─────────────────────────────────────────────
# 앱 설정 데이터클래스
# ─────────────────────────────────────────────

CONFIG_PATH = APP_CONFIG_FILE


@dataclass
class SocketConfig:
    host: str = "192.168.1.100"
    port: int = 5555
    protocol: str = "tcp"          # tcp | ipc
    enabled: bool = True
    reconnect_interval_ms: int = 3000


@dataclass
class DatabaseConfig:
    path: str = str(DB_FILE)
    image_dir: str = str(IMAGES_DIR)
    max_days: int = 90              # 이력 보관 기간


@dataclass
class PipelineConfig:
    """파이프라인 동작 설정 — 차종 자동 식별 관련."""
    id_camera_index: int  = -1       # -1 = 비활성 (현재 활성 차종 고정)
    id_method:       str  = "ocr"    # ocr | barcode
    id_roi:          list = field(default_factory=list)  # [] = 전체 이미지


@dataclass
class AppConfig:
    active_recipe: str = "default"
    socket:   SocketConfig   = field(default_factory=SocketConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    language:  str = "ko"
    log_level: str = "INFO"

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "AppConfig":
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        socket_cfg   = SocketConfig(**raw.get("socket", {}))
        db_cfg       = DatabaseConfig(**raw.get("database", {}))
        pipe_raw     = raw.get("pipeline", {})
        pipeline_cfg = PipelineConfig(**{
            k: v for k, v in pipe_raw.items()
            if k in PipelineConfig.__dataclass_fields__
        })
        return cls(
            active_recipe=raw.get("active_recipe", "default"),
            socket=socket_cfg,
            database=db_cfg,
            pipeline=pipeline_cfg,
            language=raw.get("language", "ko"),
            log_level=raw.get("log_level", "INFO"),
        )

    def save(self, path: Path = CONFIG_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "active_recipe": self.active_recipe,
            "socket":        asdict(self.socket),
            "database":      asdict(self.database),
            "pipeline":      asdict(self.pipeline),
            "language":      self.language,
            "log_level":     self.log_level,
        }
        with open(path, "wb") as f:
            tomli_w.dump(data, f)
