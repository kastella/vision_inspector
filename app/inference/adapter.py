"""
app/inference/adapter.py

★ 추론 어댑터 ★
YOLO(OpenCV/ONNX) 결과를 공통 InspectionFrame 형식으로 변환.

추가 엔진 연동 시 BaseInferenceAdapter 를 상속하여 구현.
"""
from __future__ import annotations
import logging
import time
from abc import ABC, abstractmethod
import numpy as np

from app.core.inspection_result import CameraFrame, DetectionItem
from app.core.recipe import InferenceConfig

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 베이스 어댑터
# ─────────────────────────────────────────────
class BaseInferenceAdapter(ABC):
    """모든 추론 엔진이 구현해야 할 인터페이스"""

    def __init__(self, config: InferenceConfig, camera_index: int):
        self.config = config
        self.camera_index = camera_index

    @abstractmethod
    def load(self) -> bool:
        """모델/연결 초기화. 성공 시 True"""
        ...

    @abstractmethod
    def infer(
        self,
        image: np.ndarray,
        frame: CameraFrame,
    ) -> CameraFrame:
        """
        이미지 추론 후 frame.detections 를 채워서 반환.
        측정(SPC)은 MeasurementEngine이 별도로 처리.
        """
        ...

    @abstractmethod
    def unload(self):
        """리소스 해제"""
        ...


# ─────────────────────────────────────────────
# YOLO (ONNX Runtime) 어댑터
# ─────────────────────────────────────────────
class YoloAdapter(BaseInferenceAdapter):
    """YOLOv11 ONNX Runtime 추론"""

    def __init__(self, config: InferenceConfig, camera_index: int):
        super().__init__(config, camera_index)
        self._session = None
        self._input_name: str = ""
        self._class_names: list[str] = []

    def load(self) -> bool:
        model_path = self.config.model_path
        if not model_path:
            logger.info(f"CAM{self.camera_index}: 모델 경로 미설정 — 추론 스킵")
            return True   # 모델 없으면 추론 없이 통과
        try:
            import onnxruntime as ort
            providers = self._get_providers()
            self._session = ort.InferenceSession(
                str(model_path), providers=providers
            )
            self._input_name = self._session.get_inputs()[0].name
            # ONNX 메타데이터에서 클래스명 읽기 (Ultralytics 내보내기 표준)
            try:
                import ast
                meta = self._session.get_modelmeta()
                names_raw = meta.custom_metadata_map.get("names", "")
                if names_raw:
                    names_dict = ast.literal_eval(names_raw)
                    self._class_names = [names_dict[i]
                                         for i in sorted(names_dict.keys())]
            except Exception:
                pass  # 메타데이터 없으면 숫자 ID 사용
            logger.info(
                f"YOLO 모델 로드: {self.config.model_path} "
                f"classes={len(self._class_names)} providers={providers}"
            )
            return True
        except Exception as e:
            logger.error(f"YOLO 로드 실패: {e}")
            return False

    def _get_providers(self) -> list[str]:
        import onnxruntime as ort
        available = ort.get_available_providers()
        device = self.config.device

        if device == "auto":
            for ep in ["CoreMLExecutionProvider",
                       "CUDAExecutionProvider",
                       "DirectMLExecutionProvider"]:
                if ep in available:
                    return [ep, "CPUExecutionProvider"]
            return ["CPUExecutionProvider"]
        elif device == "mps":
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        elif device == "cuda":
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            return ["CPUExecutionProvider"]

    def infer(
        self, image: np.ndarray, frame: CameraFrame
    ) -> CameraFrame:
        if self._session is None:
            return frame
        t0 = time.perf_counter()
        try:
            input_tensor = self._preprocess(image)
            outputs = self._session.run(None, {self._input_name: input_tensor})
            frame.detections = self._postprocess(
                outputs, image.shape,
                self.config.confidence_threshold,
                self.config.iou_threshold,
            )
        except Exception as e:
            logger.error(f"YOLO 추론 오류: {e}")
        frame.inference_ms = (time.perf_counter() - t0) * 1000
        return frame

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        import cv2
        img = cv2.resize(image, (640, 640))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        return img.transpose(2, 0, 1)[np.newaxis]

    def _postprocess(
        self, outputs, orig_shape, conf_thr, iou_thr
    ) -> list[DetectionItem]:
        """YOLOv11 ONNX 출력 파싱 (간략 구현)"""
        detections = []
        try:
            pred = outputs[0][0].T          # (num_boxes, 4+num_classes)
            h, w = orig_shape[:2]
            sx, sy = w / 640, h / 640

            for row in pred:
                scores = row[4:]
                conf = float(scores.max())
                if conf < conf_thr:
                    continue
                cls_id = int(scores.argmax())
                cx, cy, bw, bh = row[:4]
                x1 = int((cx - bw / 2) * sx)
                y1 = int((cy - bh / 2) * sy)
                x2 = int((cx + bw / 2) * sx)
                y2 = int((cy + bh / 2) * sy)
                cls_name = (self._class_names[cls_id]
                            if cls_id < len(self._class_names)
                            else str(cls_id))
                detections.append(DetectionItem(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox_px=[x1, y1, x2, y2],
                    source="yolo",
                ))
        except Exception as e:
            logger.error(f"YOLO 후처리 오류: {e}")
        return detections

    def unload(self):
        self._session = None


# ─────────────────────────────────────────────
# 어댑터 팩토리
# ─────────────────────────────────────────────
def create_adapter(
    config: InferenceConfig,
    camera_index: int,
) -> BaseInferenceAdapter:
    """
    engine 설정값에 따라 적절한 어댑터 반환.

    caliper / blob / pattern 은 Cognex VisionPro SDK(Windows 전용).
    비-Windows 환경에서는 UI 단계에서 선택이 차단되므로 여기에는 도달하지 않음.
    """
    if config.engine == "yolo":
        return YoloAdapter(config, camera_index)
    elif config.engine == "barcode":
        return _BarcodeAdapter(config, camera_index)
    elif config.engine == "caliper":
        return _CognexCaliperAdapter(config, camera_index)
    elif config.engine == "blob":
        return _CognexBlobAdapter(config, camera_index)
    elif config.engine == "pattern":
        return _CognexPatternAdapter(config, camera_index)
    elif config.engine == "cognex_dl":
        return _CognexDeepLearningAdapter(config, camera_index)
    else:
        # engine == "none" 또는 미정의: 검사 없이 통과
        return _NullAdapter(config, camera_index)


class _NullAdapter(BaseInferenceAdapter):
    """검사 없이 통과 (engine=none / 미구현 엔진)"""
    def load(self) -> bool:
        return True
    def infer(self, image, frame):
        return frame
    def unload(self):
        pass


# ─────────────────────────────────────────────
# Cognex VisionPro 공통 유틸 (Windows 전용)
# ─────────────────────────────────────────────
def _parse_kv(ok_classes: list) -> dict:
    """["key=val", ...] → {"key": "val", ...}"""
    result = {}
    for item in ok_classes:
        if "=" in item:
            k, _, v = item.partition("=")
            result[k.strip().lower()] = v.strip()
    return result


def _add_visionpro_path() -> None:
    """Cognex VisionPro bin 디렉터리를 sys.path에 추가 (Windows)."""
    import sys, os
    candidates = [
        r"C:\Program Files\Cognex\VisionPro\bin",
        r"C:\Program Files (x86)\Cognex\VisionPro\bin",
    ]
    for p in candidates:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def _np_bgr_to_cog8(image: np.ndarray):
    """
    numpy BGR ndarray → Cognex CogImage8Grey (pythonnet).
    이 함수는 Windows + pythonnet + VisionPro DLL 로드 후에만 호출해야 함.
    """
    import cv2
    from System import Array, Byte  # type: ignore[import]
    from Cognex.VisionPro import CogImage8Grey  # type: ignore[import]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    net_arr = Array[Byte](gray.tobytes())
    return CogImage8Grey(w, h, net_arr, w)


def _draw_cognex_hud(overlay, lines: list, color, cv2_mod) -> None:
    """좌상단 HUD 박스 그리기."""
    font = cv2_mod.FONT_HERSHEY_SIMPLEX
    scale, thickness, pad, line_h = 0.65, 1, 6, 24
    max_w = max(cv2_mod.getTextSize(l, font, scale, thickness)[0][0]
                for l in lines) + pad * 2
    box_h = line_h * len(lines) + pad
    cv2_mod.rectangle(overlay, (0, 0), (max_w, box_h), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        y = pad + line_h * i + line_h - pad
        cv2_mod.putText(overlay, line, (pad, y),
                        font, scale, color, thickness, cv2_mod.LINE_AA)


# ─────────────────────────────────────────────
# Cognex Caliper 어댑터 (CogCaliperTool)
# ─────────────────────────────────────────────
class _CognexCaliperAdapter(BaseInferenceAdapter):
    """
    Cognex VisionPro CogCaliperTool 래퍼 — Windows 전용.

    config.roi      = [x1, y1, x2, y2]  캘리퍼 중심선 두 끝점 (이미지 좌표)
    config.px_per_mm                     픽셀/mm 배율 (캘리브레이션값)
    config.ok_classes (key=val 형식):
      threshold1=30   엣지 대비 임계값 (CogCaliperRunParams.ContrastThreshold)
      nominal=10.0    기준 치수 (mm)
      upper=0.5       상한 공차 (mm)
      lower=0.5       하한 공차 (mm)

    의존성: pythonnet (pip install pythonnet),
            Cognex VisionPro 설치 (Windows 전용)
    """

    _OK_COLOR = (0, 220, 60)
    _NG_COLOR = (0, 60, 220)

    def load(self) -> bool:
        try:
            import clr  # type: ignore[import]
            _add_visionpro_path()
            clr.AddReference("Cognex.VisionPro")
            clr.AddReference("Cognex.VisionPro.Caliper")
            from Cognex.VisionPro.Caliper import CogCaliperTool  # noqa  # type: ignore[import]
            logger.info("CognexCaliperAdapter: VisionPro Caliper DLL 로드 완료")
            return True
        except Exception as e:
            logger.error(f"CognexCaliperAdapter 로드 실패: {e}")
            return False

    def infer(self, image: np.ndarray, frame: CameraFrame) -> CameraFrame:
        import cv2, math, time

        t0 = time.perf_counter()
        overlay = (frame.result_image.copy()
                   if frame.result_image is not None else image.copy())

        roi = self.config.roi
        kv  = _parse_kv(self.config.ok_classes)

        thr1    = int(kv.get("threshold1", 30))
        nominal = float(kv.get("nominal", 0.0))
        upper   = float(kv.get("upper", 0.5))
        lower   = float(kv.get("lower", 0.5))
        px_mm   = max(self.config.px_per_mm, 0.001)

        if len(roi) != 4:
            logger.warning("CognexCaliper: ROI(선분) 미설정")
            frame.result_image = overlay
            return frame

        x1, y1, x2, y2 = [int(v) for v in roi]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)

        if length < 2:
            frame.result_image = overlay
            return frame

        try:
            import clr  # type: ignore[import]
            from Cognex.VisionPro.Caliper import CogCaliperTool  # type: ignore[import]
            from Cognex.VisionPro import CogRectangleAffine  # type: ignore[import]

            cog_img = _np_bgr_to_cog8(image)
            tool = CogCaliperTool()
            tool.InputImage = cog_img

            # 중심선 방향으로 정렬된 직사각형 영역 설정 (폭 40 px)
            angle = math.atan2(dy, dx)
            region = CogRectangleAffine()
            region.CenterX = (x1 + x2) / 2.0
            region.CenterY = (y1 + y2) / 2.0
            region.SideXLength = length
            region.SideYLength = 40.0
            region.Rotation    = angle
            tool.Region = region

            tool.RunParams.ContrastThreshold = thr1
            tool.RunParams.ExpectedLineCount = 2    # E1 + E2 (양쪽 캘리퍼)

            tool.Run()

            # P1에 가장 가까운 엣지 → E1, P2에 가장 가까운 엣지 → E2
            dist_px = 0.0
            ep1 = ep2 = None
            if tool.Results is not None and len(tool.Results) > 0:
                edges = [(float(r.PositionX), float(r.PositionY))
                         for r in tool.Results]
                ref1, ref2 = (x1, y1), (x2, y2)
                ep1 = min(edges, key=lambda p: math.hypot(p[0]-ref1[0], p[1]-ref1[1]))
                ep2 = min(edges, key=lambda p: math.hypot(p[0]-ref2[0], p[1]-ref2[1]))
                dist_px = math.hypot(ep2[0]-ep1[0], ep2[1]-ep1[1])

            dist_mm = dist_px / px_mm
            in_tol  = ((nominal - lower) <= dist_mm <= (nominal + upper)
                       if nominal > 0 else True)
            color   = self._OK_COLOR if in_tol else self._NG_COLOR

            # 오버레이
            if ep1 and ep2:
                cv2.line(overlay, (int(ep1[0]), int(ep1[1])),
                         (int(ep2[0]), int(ep2[1])), color, 2)
                for pt in (ep1, ep2):
                    cv2.circle(overlay, (int(pt[0]), int(pt[1])), 5, color, -1)
                mx = int((ep1[0]+ep2[0])/2)
                my = int((ep1[1]+ep2[1])/2) - 12
                cv2.putText(overlay, f"{dist_mm:.3f} mm",
                            (mx - 30, my), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, 1, cv2.LINE_AA)

            # 가이드라인 (회색)
            cv2.line(overlay, (x1, y1), (x2, y2), (80, 80, 80), 1, cv2.LINE_AA)

            verdict = "OK" if in_tol else "NG"
            _draw_cognex_hud(overlay, [
                f"CALIPER [Cognex]  {verdict}",
                f"측정값: {dist_mm:.3f} mm",
                f"기준:   {nominal:.3f} mm" if nominal > 0 else "기준:   —",
                f"공차:   +{upper} / -{lower} mm",
            ], color, cv2)

            # SpcVariable
            from app.core.inspection_result import SpcVariable
            frame.spc_variables.append(SpcVariable(
                id=f"CAL{self.camera_index}",
                name="caliper",
                value_mm=dist_mm,
                nominal_mm=nominal,
                upper_tol=upper,
                lower_tol=lower,
                in_tolerance=in_tol,
                edge_px=[list(ep1), list(ep2)] if ep1 and ep2 else [],
                source="cognex",
            ))

            frame.detections.append(DetectionItem(
                class_id=0,
                class_name=f"{dist_mm:.3f}mm",
                confidence=1.0 if in_tol else 0.0,
                bbox_px=[min(x1,x2), min(y1,y2), max(x1,x2), max(y1,y2)],
                source="cognex",
            ))

        except Exception as e:
            logger.exception(f"CognexCaliperAdapter.infer 오류: {e}")

        frame.result_image = overlay
        frame.inference_ms = (time.perf_counter() - t0) * 1000
        return frame

    def unload(self):
        pass


# ─────────────────────────────────────────────
# Cognex Blob 어댑터 (CogBlobTool)
# ─────────────────────────────────────────────
class _CognexBlobAdapter(BaseInferenceAdapter):
    """
    Cognex VisionPro CogBlobTool 래퍼 — Windows 전용.

    config.roi      = [x1, y1, x2, y2]  검사 영역 (이미지 좌표)
    config.ok_classes (key=val 형식):
      lo=N    그레이스케일 하한 (0~255, GrayThresholdMin)
      hi=N    그레이스케일 상한 (0~255, GrayThresholdMax)
      min=N   OK 판정 최소 픽셀 면적 합 (AreaMin)
      max=N   OK 판정 최대 픽셀 면적 합 (AreaMax)

    의존성: pythonnet, Cognex VisionPro (Windows 전용)
    """

    _OK_COLOR = (0, 220, 60)
    _NG_COLOR = (60, 60, 220)

    def load(self) -> bool:
        try:
            import clr  # type: ignore[import]
            _add_visionpro_path()
            clr.AddReference("Cognex.VisionPro")
            clr.AddReference("Cognex.VisionPro.Blob")
            from Cognex.VisionPro.Blob import CogBlobTool  # noqa  # type: ignore[import]
            logger.info("CognexBlobAdapter: VisionPro Blob DLL 로드 완료")
            return True
        except Exception as e:
            logger.error(f"CognexBlobAdapter 로드 실패: {e}")
            return False

    def infer(self, image: np.ndarray, frame: CameraFrame) -> CameraFrame:
        import cv2, time

        t0 = time.perf_counter()
        overlay = (frame.result_image.copy()
                   if frame.result_image is not None else image.copy())

        roi  = self.config.roi
        kv   = _parse_kv(self.config.ok_classes)
        lo   = int(kv.get("lo",  0))
        hi   = int(kv.get("hi",  255))
        pmin = int(kv.get("min", 0))
        pmax = int(kv.get("max", 10_000_000))

        if len(roi) == 4:
            rx1, ry1, rx2, ry2 = [int(v) for v in roi]
            rx1, ry1 = max(0, rx1), max(0, ry1)
            rx2 = min(image.shape[1], rx2)
            ry2 = min(image.shape[0], ry2)
            crop = image[ry1:ry2, rx1:rx2]
        else:
            rx1 = ry1 = 0
            rx2, ry2 = image.shape[1], image.shape[0]
            crop = image

        try:
            import clr  # type: ignore[import]
            from Cognex.VisionPro.Blob import (  # type: ignore[import]
                CogBlobTool, CogBlobConnectivityConstants
            )

            cog_img = _np_bgr_to_cog8(crop)
            tool = CogBlobTool()
            tool.InputImage = cog_img
            tool.RunParams.ConnectivityMode  = CogBlobConnectivityConstants.Foreground
            tool.RunParams.GrayThresholdMin  = lo
            tool.RunParams.GrayThresholdMax  = hi
            tool.RunParams.AreaMin           = pmin
            tool.RunParams.AreaMax           = pmax
            tool.Run()

            # 모든 블롭 면적 합산
            area_sum = 0
            blob_count = 0
            if tool.Results is not None:
                blobs = tool.Results.GetBlobs()
                if blobs is not None:
                    for blob in blobs:
                        area_sum += int(blob.Area)
                        blob_count += 1

            is_ok = pmin <= area_sum <= pmax
            color = self._OK_COLOR if is_ok else self._NG_COLOR

            # ROI 사각형 + HUD
            cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), color, 2)
            _draw_cognex_hud(overlay, [
                f"BLOB [Cognex]  {'OK' if is_ok else 'NG'}",
                f"블롭 수: {blob_count}",
                f"면적 합: {area_sum} px",
                f"범위: {pmin}~{pmax}",
                f"밝기: {lo}~{hi}",
            ], color, cv2)

            frame.detections.append(DetectionItem(
                class_id=0,
                class_name=f"blob:{area_sum}px {'OK' if is_ok else 'NG'}",
                confidence=1.0 if is_ok else 0.0,
                bbox_px=[rx1, ry1, rx2, ry2],
                source="cognex",
            ))

        except Exception as e:
            logger.exception(f"CognexBlobAdapter.infer 오류: {e}")

        frame.result_image = overlay
        frame.inference_ms = (time.perf_counter() - t0) * 1000
        return frame

    def unload(self):
        pass


# ─────────────────────────────────────────────
# Cognex Pattern 어댑터 (CogPMAlignTool / PatMax)
# ─────────────────────────────────────────────
class _CognexPatternAdapter(BaseInferenceAdapter):
    """
    Cognex VisionPro CogPMAlignTool (PatMax) 래퍼 — Windows 전용.

    config.model_path            템플릿 이미지 경로 (.png / .jpg)
    config.confidence_threshold  매칭 스코어 임계값 (0 ~ 1)
    config.roi                   = [x1, y1, x2, y2]  검색 영역

    의존성: pythonnet, Cognex VisionPro (Windows 전용)
    """

    _OK_COLOR = (0, 220, 60)
    _NG_COLOR = (60, 60, 220)

    def __init__(self, config: InferenceConfig, camera_index: int):
        super().__init__(config, camera_index)
        self._tool = None
        self._tpl_w = self._tpl_h = 0

    def load(self) -> bool:
        try:
            import clr  # type: ignore[import]
            _add_visionpro_path()
            clr.AddReference("Cognex.VisionPro")
            clr.AddReference("Cognex.VisionPro.PMAlign")
            from Cognex.VisionPro.PMAlign import CogPMAlignTool  # noqa  # type: ignore[import]
            if self.config.model_path:
                self._train()
            logger.info("CognexPatternAdapter: VisionPro PMAlign DLL 로드 완료")
            return True
        except Exception as e:
            logger.error(f"CognexPatternAdapter 로드 실패: {e}")
            return False

    def _train(self) -> None:
        """템플릿 이미지로 PatMax 패턴 학습."""
        import cv2
        from Cognex.VisionPro.PMAlign import CogPMAlignTool  # type: ignore[import]

        raw = np.frombuffer(
            open(self.config.model_path, "rb").read(), dtype=np.uint8
        )
        tpl = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if tpl is None:
            logger.warning(f"PatMax 템플릿 이미지 로드 실패: {self.config.model_path}")
            return

        self._tpl_h, self._tpl_w = tpl.shape[:2]
        cog_tpl = _np_bgr_to_cog8(tpl)

        self._tool = CogPMAlignTool()
        self._tool.Pattern.TrainImage       = cog_tpl
        self._tool.RunParams.AcceptThreshold = self.config.confidence_threshold
        self._tool.Pattern.Train()
        logger.info(f"PatMax 학습 완료: {self.config.model_path}")

    def infer(self, image: np.ndarray, frame: CameraFrame) -> CameraFrame:
        import cv2, time

        t0 = time.perf_counter()
        overlay = (frame.result_image.copy()
                   if frame.result_image is not None else image.copy())

        if self._tool is None:
            logger.warning("CognexPatternAdapter: 템플릿 미학습")
            frame.result_image = overlay
            return frame

        roi = self.config.roi
        if len(roi) == 4:
            rx1, ry1, rx2, ry2 = [int(v) for v in roi]
            rx1, ry1 = max(0, rx1), max(0, ry1)
            rx2 = min(image.shape[1], rx2)
            ry2 = min(image.shape[0], ry2)
            search = image[ry1:ry2, rx1:rx2]
        else:
            rx1 = ry1 = 0
            rx2, ry2 = image.shape[1], image.shape[0]
            search = image

        try:
            cog_img = _np_bgr_to_cog8(search)
            self._tool.InputImage = cog_img
            self._tool.Run()

            results = self._tool.Results
            if results is not None and results.Count > 0:
                r     = results[0]
                score = float(r.Score)
                is_ok = score >= self.config.confidence_threshold
                color = self._OK_COLOR if is_ok else self._NG_COLOR

                # 매칭 위치 (검색 영역 내 좌표 → 전체 이미지 좌표 복원)
                pose = r.GetPose()
                mx = int(pose.TranslationX) + rx1
                my = int(pose.TranslationY) + ry1

                cv2.rectangle(overlay,
                              (mx, my),
                              (mx + self._tpl_w, my + self._tpl_h),
                              color, 2)
                cv2.putText(overlay,
                            f"score:{score:.3f} {'OK' if is_ok else 'NG'}",
                            (mx, my - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

                _draw_cognex_hud(overlay, [
                    f"PATTERN [Cognex]  {'OK' if is_ok else 'NG'}",
                    f"스코어: {score:.4f}",
                    f"임계값: {self.config.confidence_threshold:.2f}",
                ], color, cv2)

                frame.detections.append(DetectionItem(
                    class_id=0,
                    class_name=f"pattern:{score:.3f}",
                    confidence=score,
                    bbox_px=[mx, my, mx + self._tpl_w, my + self._tpl_h],
                    source="cognex",
                ))

        except Exception as e:
            logger.exception(f"CognexPatternAdapter.infer 오류: {e}")

        frame.result_image = overlay
        frame.inference_ms = (time.perf_counter() - t0) * 1000
        return frame

    def unload(self):
        self._tool = None


# ─────────────────────────────────────────────
# Cognex Deep Learning (vidi2.dll) 어댑터 — Windows 전용
# ─────────────────────────────────────────────
class _CognexDeepLearningAdapter(BaseInferenceAdapter):
    """
    Cognex ViDi Suite (VisionPro Deep Learning) 래퍼 — Windows 전용.

    vidi2.dll (C API) 를 ctypes 로 직접 호출한다.

    config.model_path           학습된 ViDi 런타임 데이터베이스 경로 (.vidb 또는 폴더)
    config.confidence_threshold 결과 스코어 임계값 (0.0 ~ 1.0)
    config.ok_classes           설정값 (key=val 형식):
      stream=Stream1   ViDi 스트림 이름 (기본값: "Stream1")
      tool=Analyze     ViDi 툴 이름   (기본값: 전체 실행)
      그 외 class 이름들을 나열하면 OK 판정 클래스로 사용
      예: ["stream=Inspect", "tool=Classify", "OK", "PASS"]
    config.roi                  = [x1, y1, x2, y2]  선택적 크롭 영역

    의존성:
      - Windows 전용 (vidi2.dll)
      - Cognex ViDi Suite / VisionPro Deep Learning 설치 필요
      - DLL 탐색 경로:
          C:\\Program Files\\Cognex\\VisionPro Deep Learning\\bin\\vidi2.dll
          C:\\Program Files (x86)\\Cognex\\VisionPro Deep Learning\\bin\\vidi2.dll
    """

    _OK_COLOR = (0, 220, 60)
    _NG_COLOR = (60, 60, 220)
    _VIDI_OK  = 0   # VIDI_SUCCESS

    def __init__(self, config: InferenceConfig, camera_index: int):
        super().__init__(config, camera_index)
        self._lib        = None   # ctypes CDLL
        self._runtime    = None   # vidi runtime handle (c_void_p)
        self._stream     = None   # ViDi 스트림 이름 (bytes)
        self._tool_name  = None   # ViDi 툴 이름 (bytes or None)
        self._ok_classes: list[str] = []

    # ── DLL 경로 탐색 ──────────────────────────
    @staticmethod
    def _find_dll() -> str | None:
        import os
        candidates = [
            r"C:\Program Files\Cognex\VisionPro Deep Learning\bin\vidi2.dll",
            r"C:\Program Files (x86)\Cognex\VisionPro Deep Learning\bin\vidi2.dll",
            r"C:\Program Files\Cognex\ViDi Suite\bin\vidi2.dll",
            r"C:\Program Files (x86)\Cognex\ViDi Suite\bin\vidi2.dll",
            "vidi2.dll",   # 시스템 PATH 에 등록된 경우
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    # ── BaseInferenceAdapter 구현 ──────────────
    def load(self) -> bool:
        import sys
        if sys.platform != "win32":
            logger.warning("CognexDeepLearningAdapter: Windows 전용 — 비-Windows 환경에서 건너뜀")
            return True   # 비-Windows에서 조용히 통과 (NullAdapter처럼 동작)

        model_path = self.config.model_path
        if not model_path:
            logger.info(f"CAM{self.camera_index}: Cognex DL 모델 경로 미설정 — 추론 스킵")
            return True

        dll_path = self._find_dll()
        if dll_path is None:
            logger.error(
                "CognexDeepLearningAdapter: vidi2.dll 을 찾을 수 없습니다. "
                "Cognex VisionPro Deep Learning 이 설치되어 있는지 확인하세요."
            )
            return False

        try:
            import ctypes
            lib = ctypes.CDLL(dll_path)
            logger.info(f"CognexDeepLearningAdapter: vidi2.dll 로드 완료 [{dll_path}]")

            # ── API 시그니처 설정 ─────────────────
            lib.vidi_init.argtypes             = [ctypes.c_char_p]
            lib.vidi_init.restype              = ctypes.c_uint
            lib.vidi_runtime_open.argtypes     = [ctypes.c_char_p,
                                                   ctypes.POINTER(ctypes.c_void_p)]
            lib.vidi_runtime_open.restype      = ctypes.c_uint
            lib.vidi_runtime_close.argtypes    = [ctypes.c_void_p]
            lib.vidi_runtime_close.restype     = ctypes.c_uint
            lib.vidi_runtime_process.argtypes  = [
                ctypes.c_void_p,   # runtime
                ctypes.c_char_p,   # stream name
                ctypes.c_char_p,   # tool name (NULL = 전체)
                ctypes.c_void_p,   # image data (grayscale bytes)
                ctypes.c_int,      # width
                ctypes.c_int,      # height
                ctypes.c_int,      # stride (bytes per row)
                ctypes.c_int,      # channels
                ctypes.c_char_p,   # result XML output buffer
                ctypes.c_int,      # buffer size
            ]
            lib.vidi_runtime_process.restype   = ctypes.c_uint

            # ── 초기화 ──────────────────────────
            ret = lib.vidi_init(None)
            if ret != self._VIDI_OK:
                logger.warning(f"vidi_init 반환값: {ret} — 라이선스 문제일 수 있음")

            # ── 런타임(데이터베이스) 열기 ────────
            rt_ptr = ctypes.c_void_p()
            ret = lib.vidi_runtime_open(
                model_path.encode("utf-8"),
                ctypes.byref(rt_ptr),
            )
            if ret != self._VIDI_OK:
                logger.error(f"vidi_runtime_open 실패 (code={ret}): {model_path}")
                return False

            self._lib     = lib
            self._runtime = rt_ptr

            # ok_classes 에서 stream / tool 설정값 파싱
            kv = {}
            ok_cls = []
            for item in self.config.ok_classes:
                if "=" in item:
                    k, _, v = item.partition("=")
                    kv[k.strip().lower()] = v.strip()
                else:
                    if item.strip():
                        ok_cls.append(item.strip())

            self._stream    = kv.get("stream", "Stream1").encode("utf-8")
            tool_raw        = kv.get("tool", "")
            self._tool_name = tool_raw.encode("utf-8") if tool_raw else None
            self._ok_classes = ok_cls

            logger.info(
                f"CognexDeepLearningAdapter: 런타임 오픈 완료 "
                f"[stream={self._stream.decode()} "
                f"tool={tool_raw or '(전체)'}]"
            )
            return True

        except Exception as e:
            logger.error(f"CognexDeepLearningAdapter 로드 실패: {e}")
            return False

    def infer(self, image: np.ndarray, frame: CameraFrame) -> CameraFrame:
        import sys
        if sys.platform != "win32" or self._lib is None or self._runtime is None:
            return frame

        import cv2
        import ctypes
        import time

        t0 = time.perf_counter()
        overlay = (frame.result_image.copy()
                   if frame.result_image is not None else image.copy())

        # ROI 크롭
        roi = self.config.roi
        if len(roi) == 4:
            rx1, ry1, rx2, ry2 = (max(0, int(roi[0])), max(0, int(roi[1])),
                                   min(image.shape[1], int(roi[2])),
                                   min(image.shape[0], int(roi[3])))
            crop = image[ry1:ry2, rx1:rx2]
        else:
            rx1 = ry1 = 0
            rx2, ry2  = image.shape[1], image.shape[0]
            crop      = image

        try:
            gray   = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            h, w   = gray.shape
            stride = w

            result_buf = ctypes.create_string_buffer(1024 * 64)  # 64 KB
            ret = self._lib.vidi_runtime_process(
                self._runtime,
                self._stream,
                self._tool_name,
                gray.tobytes(),
                ctypes.c_int(w), ctypes.c_int(h), ctypes.c_int(stride), ctypes.c_int(1),
                result_buf,
                ctypes.c_int(len(result_buf)),
            )

            if ret != self._VIDI_OK:
                logger.warning(f"vidi_runtime_process 반환값: {ret}")
                frame.result_image = overlay
                frame.inference_ms = (time.perf_counter() - t0) * 1000
                return frame

            xml_str    = result_buf.value.decode("utf-8", errors="ignore")
            detections = self._parse_vidi_xml(xml_str, rx1, ry1)

            # OK 판정
            thr = self.config.confidence_threshold
            ok_filter = self._ok_classes
            all_ok = True
            for d in detections:
                is_ok  = d.confidence >= thr and (not ok_filter or d.class_name in ok_filter)
                color  = self._OK_COLOR if is_ok else self._NG_COLOR
                all_ok = all_ok and is_ok
                x1, y1, x2, y2 = d.bbox_px
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                cv2.putText(overlay,
                            f"{d.class_name} {d.confidence:.2f}",
                            (x1, max(0, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                frame.detections.append(d)

            verdict  = ("OK" if (detections and all_ok)
                        else "NG" if detections else "NO_DET")
            hud_clr  = self._OK_COLOR if verdict == "OK" else self._NG_COLOR
            _draw_cognex_hud(overlay, [
                f"COGNEX DL  {verdict}",
                f"검출: {len(detections)}개",
                f"임계값: {thr:.2f}",
            ], hud_clr, cv2)

            if len(roi) == 4:
                cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (80, 80, 255), 1)

        except Exception as e:
            logger.exception(f"CognexDeepLearningAdapter.infer 오류: {e}")

        frame.result_image = overlay
        frame.inference_ms = (time.perf_counter() - t0) * 1000
        return frame

    @staticmethod
    def _parse_vidi_xml(xml_str: str, ox: int, oy: int) -> list[DetectionItem]:
        """
        vidi_runtime_process 결과 XML 파싱.

        ViDi 결과 XML 예시:
          <results>
            <feature score="0.95" label="OK">
              <bounding_box left="10" top="20" width="100" height="80"/>
            </feature>
          </results>
        """
        import xml.etree.ElementTree as ET
        detections: list[DetectionItem] = []
        if not xml_str.strip():
            return detections
        try:
            root = ET.fromstring(xml_str)
            for feat in root.iter("feature"):
                score = float(feat.get("score", 0))
                label = feat.get("label", "unknown")
                bb    = feat.find("bounding_box")
                if bb is not None:
                    x  = int(float(bb.get("left",   0))) + ox
                    y  = int(float(bb.get("top",    0))) + oy
                    bw = int(float(bb.get("width",  0)))
                    bh = int(float(bb.get("height", 0)))
                else:
                    x, y, bw, bh = ox, oy, 0, 0
                detections.append(DetectionItem(
                    class_id=0,
                    class_name=label,
                    confidence=score,
                    bbox_px=[x, y, x + bw, y + bh],
                    source="cognex_dl",
                ))
        except Exception as e:
            logger.debug(f"ViDi XML 파싱 오류: {e}  raw={xml_str[:200]!r}")
        return detections

    def unload(self):
        if self._lib is not None and self._runtime is not None:
            try:
                self._lib.vidi_runtime_close(self._runtime)
            except Exception:
                pass
        self._lib     = None
        self._runtime = None


class _BarcodeAdapter(BaseInferenceAdapter):
    """
    1D + 2D 바코드 / QR / Data Matrix 전체 검출.

    우선순위:
      1) zxing-cpp  (pip install zxing-cpp)  — 가장 많은 포맷 지원
      2) pyzbar     (pip install pyzbar)     — 1D + QR
      3) cv2 QRCodeDetector                  — QR 전용 최후 fallback

    ok_classes (InspectionTool.ok_classes):
      비어 있으면 모든 바코드 허용.
      값이 있으면 각 항목을 정규식으로 간주해 re.search 매칭되는 것만 사용.
      예: ["^KIA", "\\d{13}"]
    """

    _OVERLAY_COLOR  = (0, 220, 60)    # BGR 초록
    _REJECT_COLOR   = (60, 60, 220)   # BGR 파랑 (필터 미매칭)
    _TEXT_BG        = (0, 0, 0)
    _FONT           = None            # cv2.FONT_HERSHEY_SIMPLEX (지연 import)
    _FONT_SCALE     = 0.7
    _THICKNESS      = 2

    def load(self) -> bool:
        try:
            import cv2  # noqa
            return True
        except ImportError:
            logger.error("BarcodeAdapter: opencv-python 미설치")
            return False

    def infer(self, image: np.ndarray, frame: CameraFrame) -> CameraFrame:
        import cv2
        import re
        import time

        t0 = time.perf_counter()

        # result_image 초기화 (없으면 원본 복사)
        overlay = (frame.result_image.copy()
                   if frame.result_image is not None
                   else image.copy())

        filters: list[str] = self.config.ok_classes   # 필터 패턴 목록

        raw_results = self._detect_all(image)
        accepted: list[tuple[str, str, list]] = []    # (text, btype, polygon_pts)
        rejected: list[tuple[str, str, list]] = []

        for text, btype, pts in raw_results:
            if not text:
                continue
            if filters:
                match = any(
                    re.search(pat, text, re.IGNORECASE)
                    for pat in filters
                )
            else:
                match = True

            (accepted if match else rejected).append((text, btype, pts))

        # ── 오버레이 그리기 ──────────────────────
        for text, btype, pts, color in [
            *[(t, b, p, self._OVERLAY_COLOR) for t, b, p in accepted],
            *[(t, b, p, self._REJECT_COLOR)  for t, b, p in rejected],
        ]:
            if pts and len(pts) >= 2:
                poly = np.array(pts, dtype=np.int32)
                if len(pts) >= 3:
                    cv2.polylines(overlay, [poly], True, color, self._THICKNESS)
                else:
                    # 2점 = rect (x1,y1),(x2,y2)
                    cv2.rectangle(overlay,
                                  tuple(pts[0]), tuple(pts[1]),
                                  color, self._THICKNESS)

        # ── 왼쪽 위 텍스트 오버레이 ─────────────
        if accepted:
            lines = [f"{b}: {t}" for t, b, _ in accepted]
            self._draw_top_left_hud(overlay, lines, self._OVERLAY_COLOR, cv2)
        elif raw_results:
            lines = [f"[필터 미매칭] {t}" for t, _, _ in rejected[:3]]
            self._draw_top_left_hud(overlay, lines, self._REJECT_COLOR, cv2)
        else:
            self._draw_top_left_hud(overlay, ["바코드 없음"], (100, 100, 100), cv2)

        frame.result_image = overlay

        # ── DetectionItem 등록 (허용된 것만) ────
        for text, btype, pts in accepted:
            x1, y1, x2, y2 = self._pts_to_bbox(pts, image.shape)
            frame.detections.append(DetectionItem(
                class_id=0,
                class_name=text,
                confidence=1.0,
                bbox_px=[x1, y1, x2, y2],
                source="barcode",
            ))

        frame.inference_ms = (time.perf_counter() - t0) * 1000
        return frame

    # ── 바코드 검출 (라이브러리 우선순위) ────────
    def _detect_all(
        self, image: np.ndarray
    ) -> list[tuple[str, str, list]]:
        """
        반환값: [(decoded_text, barcode_type, polygon_points), ...]
        polygon_points: [(x,y), ...] 꼭짓점 리스트
        """
        # ── 1순위: zxing-cpp ─────────────────────
        try:
            import zxingcpp
            results = zxingcpp.read_barcodes(image)
            if results is not None:
                out = []
                for r in results:
                    pts = self._zxing_pts(r)
                    out.append((r.text, r.format.name, pts))
                if out:
                    return out
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"zxingcpp 오류: {e}")

        # ── 2순위: pyzbar ────────────────────────
        try:
            from pyzbar import pyzbar
            import cv2
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            barcodes = pyzbar.decode(gray)
            if barcodes:
                out = []
                for bc in barcodes:
                    text = bc.data.decode("utf-8", errors="replace")
                    pts  = [(p.x, p.y) for p in bc.polygon] if bc.polygon else [
                        (bc.rect.left, bc.rect.top),
                        (bc.rect.left + bc.rect.width, bc.rect.top + bc.rect.height),
                    ]
                    out.append((text, bc.type, pts))
                return out
        except ImportError:
            pass
        except Exception as e:
            logger.debug(f"pyzbar 오류: {e}")

        # ── 3순위: cv2 QRCodeDetector (QR 전용) ──
        try:
            import cv2
            detector = cv2.QRCodeDetectorAruco() if hasattr(
                cv2, "QRCodeDetectorAruco") else cv2.QRCodeDetector()
            data, pts, _ = detector.detectAndDecode(image)
            if data and pts is not None:
                polygon = [(int(p[0]), int(p[1])) for p in pts[0]]
                return [(data, "QR_CODE", polygon)]
        except Exception as e:
            logger.debug(f"cv2 QRCodeDetector 오류: {e}")

        return []

    # ── 유틸 ─────────────────────────────────────
    @staticmethod
    def _zxing_pts(result) -> list:
        try:
            pos = result.position
            return [
                (pos.top_left.x,     pos.top_left.y),
                (pos.top_right.x,    pos.top_right.y),
                (pos.bottom_right.x, pos.bottom_right.y),
                (pos.bottom_left.x,  pos.bottom_left.y),
            ]
        except Exception:
            return []

    @staticmethod
    def _pts_to_bbox(pts: list, shape) -> tuple:
        if not pts:
            h, w = shape[:2]
            return 0, 0, w, h
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))

    @staticmethod
    def _draw_top_left_hud(overlay, lines: list[str], color, cv2_mod):
        font       = cv2_mod.FONT_HERSHEY_SIMPLEX
        scale      = 0.65
        thickness  = 1
        pad        = 6
        line_h     = 24
        max_w      = max(
            cv2_mod.getTextSize(l, font, scale, thickness)[0][0]
            for l in lines
        ) + pad * 2
        box_h = line_h * len(lines) + pad
        cv2_mod.rectangle(overlay, (0, 0), (max_w, box_h), (0, 0, 0), -1)
        for i, line in enumerate(lines):
            y = pad + line_h * i + line_h - pad
            cv2_mod.putText(overlay, line, (pad, y),
                            font, scale, color, thickness,
                            cv2_mod.LINE_AA)

    def unload(self):
        pass
