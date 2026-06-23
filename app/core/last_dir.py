"""
app/core/last_dir.py
폴더/파일 다이얼로그 마지막 경로 기억 유틸리티

사용법:
    from app.core.last_dir import open_file, open_files, save_file, open_dir

    path, _ = open_file(parent, "yaml 선택", "last_dataset_yaml", "YAML (*.yaml)")
    folder  = open_dir(parent,  "폴더 선택", "last_image_folder")
"""
from __future__ import annotations
from pathlib import Path
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog, QWidget

_ORG  = "VisionInspector"
_APP  = "VisionInspector"
_GRP  = "LastDirs"


def _settings() -> QSettings:
    return QSettings(_ORG, _APP)


def get_last(key: str, fallback: str = "") -> str:
    """저장된 마지막 경로 반환. 없으면 fallback."""
    s = _settings()
    s.beginGroup(_GRP)
    val = s.value(key, fallback)
    s.endGroup()
    # 실제로 존재하는 경로만 반환
    if val and Path(val).exists():
        return str(val)
    return fallback


def set_last(key: str, path: str) -> None:
    """경로를 저장. path가 파일이면 부모 폴더를 저장."""
    p = Path(path)
    save = str(p.parent) if p.is_file() else str(p)
    s = _settings()
    s.beginGroup(_GRP)
    s.setValue(key, save)
    s.endGroup()


# ── 편의 래퍼 ──────────────────────────────────────────

def open_file(
    parent: QWidget,
    title: str,
    key: str,
    filter_: str = "",
) -> tuple[str, str]:
    """QFileDialog.getOpenFileName + 경로 기억."""
    start = get_last(key)
    path, filt = QFileDialog.getOpenFileName(parent, title, start, filter_)
    if path:
        set_last(key, path)
    return path, filt


def open_files(
    parent: QWidget,
    title: str,
    key: str,
    filter_: str = "",
) -> tuple[list[str], str]:
    """QFileDialog.getOpenFileNames + 경로 기억."""
    start = get_last(key)
    paths, filt = QFileDialog.getOpenFileNames(parent, title, start, filter_)
    if paths:
        set_last(key, paths[0])
    return paths, filt


def save_file(
    parent: QWidget,
    title: str,
    key: str,
    filter_: str = "",
    default_name: str = "",
) -> tuple[str, str]:
    """QFileDialog.getSaveFileName + 경로 기억."""
    start = str(Path(get_last(key)) / default_name) if default_name else get_last(key)
    path, filt = QFileDialog.getSaveFileName(parent, title, start, filter_)
    if path:
        set_last(key, path)
    return path, filt


def open_dir(
    parent: QWidget,
    title: str,
    key: str,
) -> str:
    """QFileDialog.getExistingDirectory + 경로 기억."""
    start = get_last(key)
    folder = QFileDialog.getExistingDirectory(parent, title, start)
    if folder:
        set_last(key, folder)
    return folder
