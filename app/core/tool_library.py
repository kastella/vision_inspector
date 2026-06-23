"""
app/core/tool_library.py
전역 툴 라이브러리 — InspectionTool 템플릿을 JSON으로 영속 저장.
검사 설정에서 툴 추가 시 라이브러리 항목을 복사해 사용.
"""
from __future__ import annotations
import json
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from app.core.recipe import InspectionTool


def _default_lib_path() -> Path:
    return Path("configs") / "tool_library.json"


def _tool_from_dict(d: dict) -> InspectionTool:
    return InspectionTool(
        id=d.get("id", ""),
        name=d.get("name", ""),
        camera_index=0,
        engine=d.get("engine", "yolo"),
        model_path=d.get("model_path", ""),
        ok_classes=list(d.get("ok_classes", [])),
        spec_key=d.get("spec_key", ""),
        confidence_threshold=float(d.get("confidence_threshold", 0.6)),
        iou_threshold=float(d.get("iou_threshold", 0.45)),
        device=d.get("device", "auto"),
        roi=[],
        crop_offset=[],
    )


class ToolLibraryRepository:
    _instance: Optional["ToolLibraryRepository"] = None

    @classmethod
    def instance(cls) -> "ToolLibraryRepository":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self, path: str = ""):
        self._path = Path(path) if path else _default_lib_path()
        self._tools: list[InspectionTool] = []
        self._load()

    def _load(self):
        if not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self._tools = [_tool_from_dict(d) for d in data.get("tools", [])]
        except Exception:
            self._tools = []

    def save(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for t in self._tools:
            d = asdict(t)
            d.pop("camera_index", None)
            d.pop("roi", None)
            d.pop("crop_offset", None)
            rows.append(d)
        self._path.write_text(
            json.dumps({"tools": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def all(self) -> list[InspectionTool]:
        return list(self._tools)

    def get(self, tool_id: str) -> Optional[InspectionTool]:
        return next((t for t in self._tools if t.id == tool_id), None)

    def add(self, tool: InspectionTool) -> InspectionTool:
        if not tool.id:
            tool.id = f"LIB_{uuid.uuid4().hex[:8].upper()}"
        self._tools.append(tool)
        self.save()
        return tool

    def update(self, tool: InspectionTool):
        for i, t in enumerate(self._tools):
            if t.id == tool.id:
                self._tools[i] = tool
                self.save()
                return

    def delete(self, tool_id: str):
        self._tools = [t for t in self._tools if t.id != tool_id]
        self.save()
