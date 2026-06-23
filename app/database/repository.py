"""
app/database/repository.py
SQLAlchemy 기반 검사 이력 저장/조회
"""
from __future__ import annotations
import json
import logging
from datetime import datetime
from pathlib import Path

from sqlalchemy import (
    create_engine, Column, Integer, String, Float,
    DateTime, Text, Boolean, JSON
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from app.core.inspection_result import InspectionFrame, JudgeResult
from app.core.config import DatabaseConfig

logger = logging.getLogger(__name__)
Base = declarative_base()


class InspectionRecord(Base):
    __tablename__ = "inspections"

    id = Column(Integer, primary_key=True, autoincrement=True)
    sequence_no = Column(Integer, index=True)
    timestamp = Column(DateTime, index=True)
    recipe_name = Column(String(100), index=True)
    final_result = Column(String(10), index=True)   # OK | NG
    ng_reasons = Column(Text)                        # JSON 배열
    vehicle_id = Column(String(100), index=True)
    spc_variables = Column(Text)                     # JSON
    detections = Column(Text)                        # JSON
    ocr_text = Column(String(500))
    total_ms = Column(Float)
    image_path = Column(String(500))                 # NG 이미지 경로


class InspectionRepository:
    def __init__(self, config: DatabaseConfig):
        self.config = config
        Path(config.path).parent.mkdir(parents=True, exist_ok=True)
        Path(config.image_dir).mkdir(parents=True, exist_ok=True)
        from app.core.config import sqlite_url
        engine = create_engine(
            sqlite_url(config.path),
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(engine)
        self._Session = sessionmaker(bind=engine)

        # 레시피 판정 설정 — pipeline.initialize() 에서 주입
        # None 이면 기본(NG만, 기본 파일명) 으로 동작한다.
        self._judgement = None  # type: ignore

    def configure_save(self, judgement) -> None:
        """Pipeline 초기화 시 JudgementConfig 를 주입해 저장 동작을 구성한다."""
        self._judgement = judgement
        # 사용자 지정 save_dir 이 있으면 미리 생성
        try:
            if judgement and getattr(judgement, "save_dir", ""):
                Path(judgement.save_dir).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.warning(f"결과 저장 경로 생성 실패: {e}")

    def save(self, frame: InspectionFrame):
        try:
            session: Session = self._Session()
            vehicle_id = ""
            if frame.vehicle_data:
                vehicle_id = str(frame.vehicle_data.get("id", ""))
            elif frame.all_ocr_items:
                vehicle_id = frame.all_ocr_items[0].text

            j = self._judgement
            is_ng = frame.final_result == JudgeResult.NG
            want_save = (
                bool(frame.camera_frames) and (
                    (is_ng and (j is None or getattr(j, "save_ng_image", True)))
                    or (not is_ng and (j is not None and getattr(j, "save_ok_image", False)))
                )
            )

            image_path = ""
            if want_save:
                image_path = self._save_image(frame)

            record = InspectionRecord(
                sequence_no=frame.sequence_no,
                timestamp=frame.timestamp,
                recipe_name=frame.recipe_name,
                final_result=frame.final_result.value,
                ng_reasons=json.dumps(frame.ng_reasons, ensure_ascii=False),
                vehicle_id=vehicle_id,
                spc_variables=json.dumps(
                    [v.to_dict() for v in frame.all_spc_variables],
                    ensure_ascii=False,
                ),
                detections=json.dumps(
                    [{"class": d.class_name, "conf": d.confidence}
                     for d in frame.all_detections],
                    ensure_ascii=False,
                ),
                ocr_text=", ".join(o.text for o in frame.all_ocr_items),
                total_ms=frame.total_ms,
                image_path=image_path,
            )
            session.add(record)
            session.commit()
        except Exception as e:
            logger.error(f"DB 저장 오류: {e}")
        finally:
            session.close()

    def _save_image(self, frame: InspectionFrame) -> str:
        import cv2
        try:
            j = self._judgement
            # 저장 경로 결정
            save_dir = ""
            if j is not None:
                save_dir = getattr(j, "save_dir", "") or ""
            img_dir = Path(save_dir) if save_dir else Path(self.config.image_dir)
            img_dir.mkdir(parents=True, exist_ok=True)

            # 파일명 결정 — 템플릿이 설정돼 있으면 사용
            from app.core.filename_template import render_filename
            pattern = getattr(j, "filename_pattern", "") if j is not None else ""
            option_keys = list(getattr(j, "option_keys", []) or []) if j is not None else []
            if pattern:
                fname = render_filename(pattern, frame, option_keys, ext="jpg")
            else:
                ts = frame.timestamp.strftime("%Y%m%d_%H%M%S")
                prefix = "NG" if frame.final_result == JudgeResult.NG else "OK"
                fname = f"{prefix}_{frame.sequence_no:06d}_{ts}.jpg"
            fpath = img_dir / fname

            # 첫 번째 카메라 결과 이미지 저장
            saved = False
            for cf in frame.camera_frames:
                if cf.result_image is not None:
                    cv2.imwrite(str(fpath), cf.result_image)
                    saved = True
                    break
            if not saved:
                return ""

            # ── 사이드카 JSON (이력조회 파일시스템 모드 지원) ──
            try:
                from app.core.filename_template import build_token_dict
                tokens = build_token_dict(frame, option_keys)
                sidecar = {
                    "tokens": tokens,
                    "recipe_name": frame.recipe_name,
                    "sequence_no": frame.sequence_no,
                    "timestamp": frame.timestamp.isoformat(),
                    "final_result": frame.final_result.value,
                    "ng_reasons": frame.ng_reasons,
                    "vehicle_id": tokens.get("vehicle_id", ""),
                    "options": tokens.get("options", ""),
                    "total_ms": round(frame.total_ms, 1),
                    "image": fname,
                }
                (fpath.with_suffix(".json")).write_text(
                    json.dumps(sidecar, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception as _e:
                logger.warning(f"사이드카 JSON 저장 실패: {_e}")

            return str(fpath)
        except Exception as e:
            logger.error(f"이미지 저장 오류: {e}")
            return ""

    def query(
        self,
        start_dt: datetime = None,
        end_dt: datetime = None,
        result_filter: str = None,   # "OK" | "NG" | None
        recipe_name: str = None,
        vehicle_id: str = None,
        limit: int = 500,
    ) -> list[dict]:
        session: Session = self._Session()
        try:
            q = session.query(InspectionRecord)
            if start_dt:
                q = q.filter(InspectionRecord.timestamp >= start_dt)
            if end_dt:
                q = q.filter(InspectionRecord.timestamp <= end_dt)
            if result_filter:
                q = q.filter(InspectionRecord.final_result == result_filter)
            if recipe_name:
                q = q.filter(InspectionRecord.recipe_name == recipe_name)
            if vehicle_id:
                q = q.filter(InspectionRecord.vehicle_id.contains(vehicle_id))
            records = (q.order_by(InspectionRecord.timestamp.desc())
                        .limit(limit).all())
            return [self._to_dict(r) for r in records]
        finally:
            session.close()

    def get_spc_data(
        self, measurement_id: str, recipe_name: str, limit: int = 200
    ) -> list[float]:
        """SPC 차트용 단일 측정 항목 시계열 데이터"""
        session: Session = self._Session()
        try:
            records = (
                session.query(InspectionRecord)
                .filter(InspectionRecord.recipe_name == recipe_name)
                .order_by(InspectionRecord.timestamp.desc())
                .limit(limit)
                .all()
            )
            values = []
            for r in reversed(records):
                spcs = json.loads(r.spc_variables or "[]")
                for v in spcs:
                    if v.get("id") == measurement_id:
                        values.append(v.get("value_mm", 0.0))
            return values
        finally:
            session.close()

    @staticmethod
    def _to_dict(r: InspectionRecord) -> dict:
        spc_list = json.loads(r.spc_variables or "[]")
        return {
            "id": r.id,
            "sequence_no": r.sequence_no,
            "timestamp": r.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "recipe_name": r.recipe_name,
            "final_result": r.final_result,
            "ng_reasons": json.loads(r.ng_reasons or "[]"),
            "vehicle_id": r.vehicle_id,
            "spc_variables": spc_list,
            "ocr_text": r.ocr_text,
            "total_ms": r.total_ms,
            "image_path": r.image_path,
        }
