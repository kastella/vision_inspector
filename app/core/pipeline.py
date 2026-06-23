"""
app/core/pipeline.py

★ 검사 파이프라인 오케스트레이터 ★
카메라 → 추론(YOLO/Cognex) → 판정 → DB저장 → 소켓송신
모든 흐름을 조율한다.
"""
from __future__ import annotations
import logging
import time
from datetime import datetime
from typing import Optional

from PySide6.QtCore import QObject, Signal, QMutex, QMutexLocker

from app.core.recipe import Recipe
from app.core.inspection_result import (
    InspectionFrame, CameraFrame, JudgeResult
)
from app.camera.manager import CameraManager
from app.inference.adapter import create_adapter, BaseInferenceAdapter
from app.inference.ocr_engine import OcrEngine
from app.judgement.engine import JudgementEngine
from app.database.repository import InspectionRepository
from app.socket.sender import SocketSender
from app.core.adapter_registry import AdapterRegistry

logger = logging.getLogger(__name__)


class InspectionPipeline(QObject):
    """
    검사 파이프라인 (QThread 위에서 동작)

    Signals:
        frame_ready(InspectionFrame): 판정 완료된 프레임
        error(str): 오류 메시지
    """
    frame_ready = Signal(object)   # InspectionFrame
    error = Signal(str)
    status_changed = Signal(str)

    def __init__(
        self,
        recipe: Recipe,
        repository: InspectionRepository,
        sender: SocketSender,
        active_vt_id: str = "",
        id_camera_index: int = -1,   # -1 = 자동 차종 식별 비활성
        id_method: str = "ocr",      # ocr | barcode
        parent=None,
    ):
        super().__init__(parent)
        self.recipe = recipe
        self.repository = repository
        self.sender = sender
        self.active_vt_id = active_vt_id

        # 차종 자동 식별 설정
        self.id_camera_index = id_camera_index
        self.id_method       = id_method

        self._running = False
        self._seq = 0
        self._mutex = QMutex()

        # 모듈 초기화
        self._cam_manager: Optional[CameraManager] = None
        self._tool_adapters: dict[str, BaseInferenceAdapter] = {}
        self._ocr_engine: Optional[OcrEngine] = None
        self._judgement_engine: Optional[JudgementEngine] = None

        # 분류 학습용 크롭 수집 모드 (런타임 토글)
        self.collect_crops: bool = False

    # ─────────────────────────────────────────
    # 초기화 / 해제
    # ─────────────────────────────────────────
    def initialize(self) -> bool:
        try:
            # 카메라 — 실패해도 더미 이미지로 진행 (나머지 엔진은 정상 세팅)
            self._cam_manager = CameraManager(self.recipe.cameras)
            if not self._cam_manager.open_all():
                logger.warning("카메라 초기화 실패 — 더미 이미지로 진행")
                self.error.emit("카메라 초기화 실패 (더미 모드)")

            # 툴별 추론 어댑터 — AdapterRegistry 우선, 없으면 직접 로드
            registry = AdapterRegistry.instance()
            reg_adapters = (registry.get_adapters(self.active_vt_id)
                            if self.active_vt_id and registry.is_loaded(self.active_vt_id)
                            else {})
            # 레지스트리 어댑터가 현재 recipe.tools를 모두 커버하는지 확인
            _non_infer = {"none", "ocr", ""}
            _need_tools = [t for t in self.recipe.tools if t.engine not in _non_infer]
            _covered = all(t.id in reg_adapters for t in _need_tools)

            if reg_adapters and _covered:
                self._tool_adapters = reg_adapters
                logger.info(
                    f"AdapterRegistry에서 어댑터 {len(self._tool_adapters)}개 로드"
                )
            else:
                # Fallback: 직접 로드 (레지스트리 미사용 또는 해당 차종 미등록 시)
                from app.core.vehicle_type import VehicleContext
                from app.core.recipe import InferenceConfig
                self._tool_adapters = {}
                num_cameras = len(self.recipe.cameras)
                for tool in self.recipe.tools:
                    if tool.camera_index >= num_cameras:
                        logger.warning(
                            f"툴 '{tool.name}' 스킵: CAM{tool.camera_index} 없음"
                        )
                        continue
                    inf_cfg = InferenceConfig(
                        engine=tool.engine,
                        confidence_threshold=tool.confidence_threshold,
                        iou_threshold=tool.iou_threshold,
                        device=tool.device,
                        roi=list(tool.roi),
                        ok_classes=list(tool.ok_classes),
                    )
                    model = tool.model_path or \
                        VehicleContext.instance().model_path_for_tool(tool.id)
                    if model:
                        inf_cfg.model_path = model
                    try:
                        adapter = create_adapter(inf_cfg, tool.camera_index)
                        if not adapter.load():
                            logger.warning(f"툴 로드 실패: {tool.name} — 스킵")
                            continue
                    except Exception as _e:
                        logger.warning(f"툴 로드 예외: {tool.name} — 스킵 ({_e})")
                        continue
                    self._tool_adapters[tool.id] = adapter

            # OCR
            self._ocr_engine = OcrEngine(self.recipe.ocr)
            try:
                self._ocr_engine.load()
            except Exception as _ocr_err:
                logger.warning(f"OCR 엔진 로드 실패 (파이프라인 계속): {_ocr_err}")
                self._ocr_engine = None

            # 판정 엔진
            self._judgement_engine = JudgementEngine(self.recipe)

            # 저장소에 판정 설정 주입 (저장 경로/파일명 템플릿/옵션 키)
            try:
                self.repository.configure_save(self.recipe.judgement)
            except Exception as _e:
                logger.warning(f"저장소 판정 설정 주입 실패: {_e}")

            # 초기화 완료 요약 로그
            logger.info(
                f"파이프라인 초기화 완료 — "
                f"툴:{len(self.recipe.tools)}개 "
                f"어댑터:{len(self._tool_adapters)}개 "
                f"카메라:{len(self.recipe.cameras)}개 "
                f"OCR:{self.recipe.ocr.engine if self.recipe.ocr.enabled else 'OFF'}"
            )
            for t in self.recipe.tools:
                has = t.id in self._tool_adapters
                logger.info(
                    f"  툴 [{t.id}] {t.name!r}  engine={t.engine}"
                    f"  cam={t.camera_index}  adapter={'✓' if has else '✗ (없음)'}"
                )
            self.status_changed.emit("준비 완료")
            return True

        except Exception as e:
            logger.exception(f"파이프라인 초기화 오류: {e}")
            self.error.emit(str(e))
            return False

    def shutdown(self):
        self._running = False
        if self._cam_manager:
            self._cam_manager.close_all()
        # AdapterRegistry 소유 어댑터는 여기서 언로드하지 않음
        # (레지스트리가 프로그램 종료 시 일괄 언로드)
        registry = AdapterRegistry.instance()
        if not (self.active_vt_id and registry.is_loaded(self.active_vt_id)):
            for adapter in self._tool_adapters.values():
                adapter.unload()
        self._tool_adapters.clear()
        if self._ocr_engine:
            self._ocr_engine.unload()
        logger.info("파이프라인 종료")

    # ─────────────────────────────────────────
    # 단일 검사 실행 (소프트웨어 트리거)
    # ─────────────────────────────────────────
    def inspect_once(
        self,
        camera_filter: Optional[list] = None,   # None or [] = 전체, [0,2] = 지정 카메라만
        meta: Optional[dict] = None,            # 트리거 부가 정보 (거리값 등)
    ) -> Optional[InspectionFrame]:
        """
        한 번의 검사 사이클 수행.
        UI 트리거, 자동 루프, 또는 HW 트리거 이벤트에서 호출.
        camera_filter: None 또는 빈 리스트이면 전체 카메라 검사.
        """
        t_start = time.perf_counter()
        with QMutexLocker(self._mutex):
            self._seq += 1
            seq = self._seq

        frame = InspectionFrame(
            recipe_name=self.recipe.name,
            timestamp=datetime.now(),
            sequence_no=seq,
        )
        if meta:
            frame.meta = meta   # 거리값 등 트리거 부가 정보

        try:
            if self._cam_manager is None:
                import numpy as _np
                images = [_np.zeros((480, 640, 3), dtype=_np.uint8)
                          for _ in self.recipe.cameras]
                cam_status = [False] * len(self.recipe.cameras)
            else:
                images = self._cam_manager.grab_all()
                cam_status = self._cam_manager.connection_status()

            # 이미지가 None인 카메라는 더미 이미지로 대체 (검사 진행 보장)
            import numpy as _np
            for _ci in range(len(images)):
                if images[_ci] is None:
                    images[_ci] = _np.zeros((480, 640, 3), dtype=_np.uint8)
            for ci, img in enumerate(images):
                if ci >= len(self.recipe.cameras):
                    break
                cam_cfg = self.recipe.cameras[ci]
                if not cam_cfg.enabled:
                    continue
                label = cam_cfg.label or f"CAM{ci}"
                is_real = ci < len(cam_status) and cam_status[ci]
                if img is None:
                    logger.warning(f"  CAM{ci}({label}): ✗ 이미지 취득 실패")
                elif is_real:
                    logger.info(
                        f"  CAM{ci}({label}): ✓ 취득 성공"
                        f"  {img.shape[1]}×{img.shape[0]}"
                    )
                else:
                    logger.info(
                        f"  CAM{ci}({label}): ○ 더미 이미지"
                        f"  {img.shape[1]}×{img.shape[0]}"
                    )

            # ── [1단계] 차종 자동 식별 ─────────────────────────────────────
            if (self.id_camera_index >= 0
                    and self.id_camera_index < len(images)
                    and images[self.id_camera_index] is not None):
                id_image = images[self.id_camera_index]
                detected_vt_id = self._identify_vehicle_type(id_image)
                if detected_vt_id and detected_vt_id != self.active_vt_id:
                    logger.info(f"차종 식별: {detected_vt_id} (이전: {self.active_vt_id})")
                    self._reload_for_vt(detected_vt_id)
                    self.status_changed.emit(f"차종 전환: {detected_vt_id}")
                elif not detected_vt_id:
                    # 차종 미식별 → 이미지만 저장, 검사/전송 스킵
                    logger.info("차종 미식별 — 검사 스킵, 이미지만 저장")
                    self.status_changed.emit("차종 미식별 — 대기 중")
                    self._save_id_images_only(images)
                    frame.total_ms = (time.perf_counter() - t_start) * 1000
                    return frame   # DB저장·소켓전송 없이 반환

            # ── [2단계] 검사 실행 ──────────────────────────────────────────
            for i, (cam_cfg, image) in enumerate(
                zip(self.recipe.cameras, images)
            ):
                # 카메라 필터: 지정된 경우 해당 인덱스만 처리
                if camera_filter and i not in camera_filter:
                    continue
                if not cam_cfg.enabled:
                    continue

                cam_frame = CameraFrame(
                    camera_index=i,
                    camera_label=cam_cfg.label,
                    image=image.copy(),
                )

                # 바이패스 — 실제 검사 건너뛰고 결과 강제
                _bypass = (cam_cfg.bypass_result or "").strip().upper()
                if _bypass in ("OK", "NG"):
                    from app.core.inspection_result import JudgeResult
                    cam_frame.frame_result = (
                        JudgeResult.OK if _bypass == "OK" else JudgeResult.NG
                    )
                    if _bypass == "NG":
                        cam_frame.ng_reasons.append(f"BYPASS_NG (CAM{i})")
                    cam_frame.result_image = self._draw_overlay(image, cam_frame)
                    frame.camera_frames.append(cam_frame)
                    continue

                # 1) 이 카메라에 속한 툴별 추론
                # use_inference 플래그 무관하게 툴이 있으면 실행
                cam_tools = [t for t in self.recipe.tools if t.camera_index == i]
                if cam_tools:
                    for tool in cam_tools:
                        adapter = self._tool_adapters.get(tool.id)
                        if not adapter:
                            continue
                        # 툴별 ROI 크롭
                        if len(tool.roi) == 4:
                            rx, ry, rw, rh = [int(v) for v in tool.roi]
                            infer_img = image[ry:ry + rh, rx:rx + rw]
                        else:
                            rx = ry = 0
                            infer_img = image

                        prev_count = len(cam_frame.detections)
                        cam_frame = adapter.infer(infer_img, cam_frame)
                        # 이 툴로 추가된 detection에 tool_id 태깅 + ROI 좌표 복원
                        for det in cam_frame.detections[prev_count:]:
                            det.tool_id = tool.id
                            if rx or ry:
                                det.bbox_px = [
                                    det.bbox_px[0] + rx, det.bbox_px[1] + ry,
                                    det.bbox_px[2] + rx, det.bbox_px[3] + ry,
                                ]

                        # 분류 학습용 크롭 저장 (수집 모드 ON + crop_offset 설정 시)
                        if (self.collect_crops
                                and len(getattr(tool, "crop_offset", []) or []) == 4):
                            new_dets = cam_frame.detections[prev_count:]
                            self._save_crops_for_tool(image, tool, i, new_dets)

                # 툴이 없을 때 기존 infer_img 정의 (OCR 공용)
                infer_img = image
                rx = ry = 0

                # 2) OCR — use_ocr 플래그 or OCR 툴이 이 카메라에 설정된 경우
                _ocr_enabled = (
                    self.recipe.ocr.enabled and (
                        cam_cfg.use_ocr                          # 카메라 패널 체크박스
                        or self.recipe.ocr.camera_index == i     # ocr.camera_index 일치
                        or any(t.engine == "ocr" and t.camera_index == i
                               for t in self.recipe.tools)       # OCR 툴 직접 설정
                    )
                )
                if _ocr_enabled and self.recipe.ocr.camera_index == i and self._ocr_engine is not None:
                    cam_frame = self._ocr_engine.run(infer_img, cam_frame)
                    for ocr_item in cam_frame.ocr_items:
                        if ocr_item.text:
                            from app.core.vehicle_type import VehicleContext
                            VehicleContext.instance().set_vin(ocr_item.text)
                            break

                # 4) 결과 이미지 생성
                cam_frame.result_image = self._draw_overlay(
                    image, cam_frame
                )

                frame.camera_frames.append(cam_frame)

            # 5) 전체 변수 집계
            frame.collect()

            # ★ 6) 판정 엔진 실행
            #    이 시점에서 frame.all_spc_variables 에는
            #    Cognex 결과든 OpenCV 결과든 모두 SpcVariable 형식으로
            #    정규화되어 있다.
            if self._judgement_engine is None:
                self._judgement_engine = JudgementEngine(self.recipe)
            frame = self._judgement_engine.judge(frame)

            frame.total_ms = (time.perf_counter() - t_start) * 1000

            # 7) DB 저장
            self.repository.save(frame)

            # 8) 소켓 송신
            self.sender.send(frame)

            # 9) UI 업데이트 시그널
            self.frame_ready.emit(frame)

            # 10) 검사 결과 로그
            _log_inspection_result(frame, logger)

            return frame

        except Exception as e:
            logger.exception(f"검사 오류: {e}")
            self.error.emit(str(e))
            return None

    # ─────────────────────────────────────────
    # 분류 학습용 크롭 저장
    # ─────────────────────────────────────────
    def _save_crops_for_tool(self, image, tool, cam_index: int, detections: list):
        """검출 박스 중심 기준 tool.crop_offset 영역을 잘라
        <root>/cam{N}/{class}/{option}_{ts}.png 로 저장."""
        import os, cv2
        from datetime import datetime
        from app.core.vehicle_type import VehicleContext

        if not detections:
            return
        try:
            dx, dy, w, h = [int(v) for v in tool.crop_offset]
        except Exception:
            return
        if w <= 0 or h <= 0:
            return

        # 데이터셋 루트
        root = (self.recipe.judgement.crop_dataset_dir or "").strip()
        if not root:
            base = getattr(self.repository, "image_dir", "") or "captured"
            root = os.path.join(base, "crops")

        # MES 옵션값 (tool.spec_key → specs)
        specs = VehicleContext.instance().current_specs() or {}
        opt_raw = specs.get(tool.spec_key, "") if tool.spec_key else ""
        if isinstance(opt_raw, list):
            opt_raw = "_".join(str(x) for x in opt_raw)
        opt = "".join(c if c.isalnum() or c in "-_" else "_"
                      for c in str(opt_raw))[:32] or "noopt"

        ih, iw = image.shape[:2]
        ts_base = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        for k, det in enumerate(detections):
            x1, y1, x2, y2 = [int(v) for v in det.bbox_px]
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            # crop_offset = 중심 기준 [dx, dy, w, h]
            ax = max(0, cx + dx - w // 2)
            ay = max(0, cy + dy - h // 2)
            bx = min(iw, ax + w)
            by = min(ih, ay + h)
            if bx - ax <= 0 or by - ay <= 0:
                continue
            patch = image[ay:by, ax:bx]
            cls_name = (det.class_name or "unknown").strip() or "unknown"
            cls_safe = "".join(c if c.isalnum() or c in "-_" else "_"
                               for c in cls_name)[:48] or "unknown"
            sub = os.path.join(root, f"cam{cam_index}", cls_safe)
            try:
                os.makedirs(sub, exist_ok=True)
                fname = f"{opt}_{ts_base}_{k:02d}.png"
                cv2.imwrite(os.path.join(sub, fname), patch)
            except Exception as _e:
                logger.warning(f"크롭 저장 실패: {_e}")

    # ─────────────────────────────────────────
    # 결과 오버레이 이미지 생성
    # ─────────────────────────────────────────
    def _draw_overlay(
        self, image, cam_frame: CameraFrame
    ):
        import cv2
        import numpy as np
        overlay = image.copy()

        # 탐지 박스
        for det in cam_frame.detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox_px]
            color = (0, 200, 0) if cam_frame.frame_result == JudgeResult.OK \
                else (0, 0, 220)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                overlay,
                f"{det.class_name} {det.confidence:.2f}",
                (x1, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
            )

        # 측정 라인
        for idx, var in enumerate(cam_frame.spc_variables):
            color = (0, 200, 100) if var.in_tolerance else (0, 60, 220)
            if var.edge_px and len(var.edge_px) >= 2:
                p0 = (int(var.edge_px[0][0]), int(var.edge_px[0][1]))
                p1 = (int(var.edge_px[1][0]), int(var.edge_px[1][1]))
                cv2.line(overlay, p0, p1, color, 2)
                cv2.circle(overlay, p0, 4, color, -1)
                cv2.circle(overlay, p1, 4, color, -1)
            label = f"{var.id}:{var.value_mm:.2f}mm"
            cv2.putText(
                overlay, label,
                (10, 30 + idx * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1,
            )

        # OCR 결과
        for ocr in cam_frame.ocr_items:
            color = (0, 200, 0) if ocr.vehicle_db_match else (0, 60, 220)
            if ocr.bbox_px:
                x1, y1, x2, y2 = [int(v) for v in ocr.bbox_px]
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1)
            cv2.putText(
                overlay, ocr.text,
                (10, overlay.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1,
            )

        return overlay

    # ─────────────────────────────────────────
    # 차종 자동 식별
    # ─────────────────────────────────────────
    def _save_id_images_only(self, images: list):
        """차종 미식별 시 ID 카메라 이미지만 파일로 저장 (검사 결과 없음)."""
        try:
            import cv2
            from datetime import datetime
            from pathlib import Path
            img = images[self.id_camera_index]
            if img is None:
                return
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            save_dir = Path(self.repository.config.image_dir) / "unidentified"
            save_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_dir / f"{ts}_id_cam{self.id_camera_index}.jpg"), img)
        except Exception as e:
            logger.warning(f"미식별 이미지 저장 실패: {e}")

    def _identify_vehicle_type(self, image) -> str:
        """
        ID 카메라 이미지에서 차종을 식별한다.
        성공 시 vt_id 반환, 실패 시 빈 문자열.
        """
        from app.core.vehicle_type import VehicleTypeRepository
        vt_repo = VehicleTypeRepository()

        if self.id_method == "ocr":
            if self._ocr_engine is None:
                return ""
            from app.core.inspection_result import CameraFrame
            from app.core.vehicle_type import VehicleContext
            dummy = CameraFrame(camera_index=self.id_camera_index)
            result = self._ocr_engine.run(image, dummy)
            got_any = False
            for item in result.ocr_items:
                if item.text:
                    got_any = True
                    vt = vt_repo.find_by_vin(item.text)
                    if vt:
                        return vt.id
                    VehicleContext.instance().set_vin(item.text)
            # OCR 실패 fallback: 직전 검사한 차의 다음차 커밋 사용
            if not got_any:
                fb = VehicleContext.instance().fallback_commit
                if fb:
                    logger.info(f"OCR 실패 — 서열 fallback 커밋={fb} 사용")
                    VehicleContext.instance().set_vin(fb)

        elif self.id_method == "barcode":
            try:
                from pyzbar.pyzbar import decode  # type: ignore
                import cv2
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                for sym in decode(gray):
                    text = sym.data.decode(errors="ignore").strip()
                    if text:
                        vt = vt_repo.find_by_vin(text)
                        if vt:
                            return vt.id
                        from app.core.vehicle_type import VehicleContext
                        VehicleContext.instance().set_vin(text)
            except ImportError:
                logger.warning("바코드 식별: pyzbar 미설치")

        return ""

    def _reload_for_vt(self, vt_id: str):
        """
        카메라를 닫지 않고 차종만 교체한다.
        AdapterRegistry에 미리 로드된 어댑터를 재사용하므로 빠르다.
        """
        from app.core.vehicle_type import VehicleTypeRepository
        vt = VehicleTypeRepository().get(vt_id)
        if vt is None:
            logger.warning(f"_reload_for_vt: 차종 '{vt_id}' 없음")
            return

        new_recipe = vt.to_recipe()

        # 어댑터 교체 (레지스트리 우선)
        registry = AdapterRegistry.instance()
        if registry.is_loaded(vt_id):
            self._tool_adapters = registry.get_adapters(vt_id)
        else:
            logger.warning(f"차종 '{vt_id}' 어댑터 미로드 — 빈 어댑터로 진행")
            self._tool_adapters = {}

        # 판정 엔진 재생성
        self._judgement_engine = JudgementEngine(new_recipe)

        self.recipe        = new_recipe
        self.active_vt_id  = vt_id

    # ─────────────────────────────────────────
    # 레시피 교체 (런타임)
    # ─────────────────────────────────────────
    def reload_recipe(self, new_recipe: Recipe, vt_id: str = ""):
        self.shutdown()
        self.recipe = new_recipe
        if vt_id:
            self.active_vt_id = vt_id
        self._seq = 0
        self.initialize()


# ─────────────────────────────────────────────
# 검사 결과 상세 로그 헬퍼
# ─────────────────────────────────────────────

def _log_inspection_result(frame, log) -> None:
    """InspectionFrame 전체 결과를 로그에 기록."""
    from app.core.inspection_result import JudgeResult

    ok = frame.final_result == JudgeResult.OK
    mark = "✅" if ok else "❌"
    header = (
        f"── 검사 #{frame.sequence_no} ─── "
        f"{mark} {frame.final_result.value}"
        f"  ({frame.total_ms:.1f}ms) ────────────────"
    )
    if ok:
        log.info(header)
    else:
        log.warning(header)

    # NG 원인
    if frame.ng_reasons:
        log.warning(f"  NG 원인: {', '.join(frame.ng_reasons)}")

    # 카메라별 결과
    for cf in frame.camera_frames:
        cam_ok = cf.frame_result == JudgeResult.OK
        cam_mark = "✅" if cam_ok else "❌"
        parts: list[str] = [
            f"  {cam_mark} CAM{cf.camera_index}({cf.camera_label}): {cf.frame_result.value}"
        ]

        # 탐지 결과
        if cf.detections:
            det_strs = [
                f"{d.class_name}({d.confidence:.2f})"
                for d in cf.detections
            ]
            parts.append(f"탐지=[{', '.join(det_strs)}]")

        # SPC 측정 결과
        if cf.spc_variables:
            spc_strs = []
            for v in cf.spc_variables:
                state = "OK" if v.in_tolerance else "NG"
                spc_strs.append(
                    f"{v.id}:{v.value_mm:.3f}mm"
                    f"[{state}, 기준{v.nominal_mm:.3f}"
                    f"±{v.upper_tol:.3f}/{v.lower_tol:.3f}]"
                )
            parts.append(f"측정=[{', '.join(spc_strs)}]")

        # OCR 결과
        if cf.ocr_items:
            ocr_strs = [
                f"{o.text}(매칭={'Y' if o.vehicle_db_match else 'N'})"
                for o in cf.ocr_items if o.text
            ]
            if ocr_strs:
                parts.append(f"OCR=[{', '.join(ocr_strs)}]")

        # 카메라 NG 원인
        if cf.ng_reasons:
            parts.append(f"불량=[{', '.join(cf.ng_reasons)}]")

        line = "  ".join(parts)
        if cam_ok:
            log.info(line)
        else:
            log.warning(line)

    if not frame.camera_frames:
        log.info("  카메라 프레임 없음 (차종 미식별 또는 필터됨)")
