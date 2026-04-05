"""
app/camera/manager.py
pypylon 기반 Basler 카메라 멀티 관리

지원 기능:
- 시리얼번호 / 인덱스 기반 카메라 선택
- 소프트웨어 / 하드웨어 트리거 모드
- 모노 · Bayer(컬러) 자동 변환
- 연결 끊김 감지 및 자동 재연결
- FPS 제어 (software 트리거 시)
- pypylon 미설치 시 더미 이미지 폴백
"""
from __future__ import annotations
import json
import logging
import threading
import time
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Optional
from app.core.recipe import CameraConfig
from app.core.config import CONFIGS_DIR

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# 카메라 하드웨어 설정 (구 app/core/camera_repository.py)
# ─────────────────────────────────────────────

_CAMERAS_FILE = CONFIGS_DIR / "cameras.json"


@dataclass
class CameraHardware:
    index: int = 0
    serial: str = ""
    label: str = "CAM"
    exposure_us: float = 10000.0
    gain_db: float = 0.0
    width: int = 1920
    height: int = 1080
    offset_x: int = 0
    offset_y: int = 0
    trigger_mode: str = "software"   # software | hardware
    focal_length_mm: float = 0.0
    sensor_width_mm: float = 0.0
    working_distance_mm: float = 0.0
    px_per_mm: float = 0.0
    dummy_image_path: str = ""       # 테스트용 더미 이미지 경로 (실카메라 없을 때 사용)


class CameraRepository:
    _instance: "CameraRepository | None" = None

    def __init__(self):
        self._cameras: list[CameraHardware] = []
        self.load()

    @classmethod
    def instance(cls) -> "CameraRepository":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls):
        """테스트/재로드용 싱글턴 초기화."""
        cls._instance = None

    @property
    def all(self) -> list[CameraHardware]:
        return list(self._cameras)

    def get(self, index: int) -> CameraHardware | None:
        return next((c for c in self._cameras if c.index == index), None)

    def update(self, cam: CameraHardware):
        for i, c in enumerate(self._cameras):
            if c.index == cam.index:
                self._cameras[i] = cam
                self.save()
                return
        self._cameras.append(cam)
        self.save()

    def add(self) -> CameraHardware:
        idx = max((c.index for c in self._cameras), default=-1) + 1
        cam = CameraHardware(index=idx, label=f"CAM{idx + 1}")
        self._cameras.append(cam)
        self.save()
        return cam

    def remove(self, index: int):
        self._cameras = [c for c in self._cameras if c.index != index]
        self.save()

    def load(self):
        if not _CAMERAS_FILE.exists():
            self._cameras = []
            return
        try:
            raw = json.loads(_CAMERAS_FILE.read_text(encoding="utf-8"))
            known = {f.name for f in CameraHardware.__dataclass_fields__.values()}
            self._cameras = [
                CameraHardware(**{k: v for k, v in d.items() if k in known})
                for d in raw
            ]
        except Exception as e:
            logger.warning(f"cameras.json 로드 실패: {e}")
            self._cameras = []

    def save(self):
        _CAMERAS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _CAMERAS_FILE.write_text(
            json.dumps([asdict(c) for c in self._cameras], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def migrate_from_camera_dicts(self, camera_dicts: list[dict]) -> bool:
        """
        VehicleType.cameras (구형 전체 dict) 에서 하드웨어 필드만 추출해
        cameras.json 을 최초 생성한다. 파일이 이미 있으면 무시.
        """
        if _CAMERAS_FILE.exists() or not camera_dicts:
            return False
        hw_keys = {f.name for f in CameraHardware.__dataclass_fields__.values()} - {"index"}
        cams = []
        for i, d in enumerate(camera_dicts):
            hw = {k: v for k, v in d.items() if k in hw_keys}
            cams.append(CameraHardware(index=i, **hw))
        self._cameras = cams
        self.save()
        logger.info(f"cameras.json 최초 생성: {len(cams)}대")
        return True


# ─────────────────────────────────────────────
# 카메라 관리자
# ─────────────────────────────────────────────

try:
    from pypylon import pylon, genicam
    PYPYLON_AVAILABLE = True
except ImportError:
    PYPYLON_AVAILABLE = False
    logger.warning("pypylon 미설치 — 더미 카메라로 동작")

# Bayer → BGR 변환에 사용할 픽셀 포맷 목록
_BAYER_FORMATS = {
    "BayerRG8", "BayerGB8", "BayerGR8", "BayerBG8",
    "BayerRG12", "BayerGB12", "BayerGR12", "BayerBG12",
}
_COLOR_FORMATS = {"RGB8", "BGR8", "YCbCr422_8"}


class CameraManager:
    def __init__(self, configs: list[CameraConfig]):
        self.configs = configs
        self._cameras: list[Optional[object]] = []
        self._lock = threading.Lock()

    # ──────────────────────────────────────────
    # 공개 API
    # ──────────────────────────────────────────

    def open_all(self) -> bool:
        if not PYPYLON_AVAILABLE:
            logger.warning("pypylon 없음. 더미 이미지 사용")
            self._cameras = [None] * len(self.configs)
            return True
        try:
            factory = pylon.TlFactory.GetInstance()
            devices = factory.EnumerateDevices()
            for i, cfg in enumerate(self.configs):
                if not cfg.enabled:
                    self._cameras.append(None)
                    continue
                cam = self._open_camera(factory, devices, cfg, i)
                self._cameras.append(cam)
            return True
        except Exception as e:
            logger.error(f"카메라 오픈 실패: {e}")
            return False

    def grab_all(self) -> list[Optional[np.ndarray]]:
        images = []
        with self._lock:
            for i, cam in enumerate(self._cameras):
                if cam is None:
                    images.append(self._dummy_image(i))
                    continue
                img = self._grab_one(cam, i)
                images.append(img)
        return images

    def software_trigger(self, index: int):
        """소프트웨어 트리거 실행 (trigger_mode="software" 일 때)"""
        if not PYPYLON_AVAILABLE:
            return
        with self._lock:
            if index >= len(self._cameras):
                return
            cam = self._cameras[index]
            if cam is None:
                return
            try:
                cam.TriggerSoftware.Execute()
            except Exception as e:
                logger.error(f"소프트웨어 트리거 오류 CAM{index}: {e}")

    def connection_status(self) -> list[bool]:
        """각 카메라 슬롯의 연결 상태 반환. True=실 카메라, False=더미."""
        return [cam is not None for cam in self._cameras]

    def close_all(self):
        for cam in self._cameras:
            if cam is not None:
                try:
                    cam.StopGrabbing()
                    cam.Close()
                except Exception:
                    pass
        self._cameras = []

    # ──────────────────────────────────────────
    # 내부 구현
    # ──────────────────────────────────────────

    def _open_camera(self, factory, devices, cfg: CameraConfig, idx: int):
        cam = None
        if cfg.serial:
            for dev in devices:
                if dev.GetSerialNumber() == cfg.serial:
                    cam = pylon.InstantCamera(factory.CreateDevice(dev))
                    break
        elif idx < len(devices):
            cam = pylon.InstantCamera(factory.CreateDevice(devices[idx]))

        if cam is None:
            raise RuntimeError(f"카메라 {idx} 없음 (serial={cfg.serial})")

        cam.Open()
        self._apply_settings(cam, cfg)
        cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        logger.info(f"카메라 {idx} ({cfg.label}) 연결 완료 "
                    f"[trigger={cfg.trigger_mode}]")
        return cam

    def _apply_settings(self, cam, cfg: CameraConfig):
        """카메라 파라미터 설정 — 지원 여부를 확인 후 적용"""

        def _try_set(node_name: str, value):
            try:
                node = getattr(cam, node_name, None)
                if node is not None:
                    node.SetValue(value)
            except genicam.LogicalErrorException:
                logger.debug(f"{node_name} 설정 불가 (카메라 미지원)")
            except Exception as e:
                logger.warning(f"{node_name} 설정 오류: {e}")

        _try_set("ExposureTime", cfg.exposure_us)
        _try_set("Gain",         cfg.gain_db)
        _try_set("Width",        cfg.width)
        _try_set("Height",       cfg.height)
        _try_set("OffsetX",      cfg.offset_x)
        _try_set("OffsetY",      cfg.offset_y)

        # 트리거 모드 설정
        if cfg.trigger_mode == "hardware":
            try:
                cam.TriggerSelector.SetValue("FrameStart")
                cam.TriggerMode.SetValue("On")
                cam.TriggerSource.SetValue("Line1")
                cam.TriggerActivation.SetValue("RisingEdge")
                logger.info(f"하드웨어 트리거 설정 완료 ({cfg.label})")
            except Exception as e:
                logger.warning(f"하드웨어 트리거 설정 실패: {e}")
        else:
            # 소프트웨어 트리거
            try:
                cam.TriggerSelector.SetValue("FrameStart")
                cam.TriggerMode.SetValue("On")
                cam.TriggerSource.SetValue("Software")
            except Exception as e:
                logger.debug(f"소프트웨어 트리거 설정 실패(자유 실행 유지): {e}")

        # FPS 제한 (software 트리거이고 fps > 0 일 때)
        fps = getattr(cfg, "fps", 0)
        if cfg.trigger_mode == "software" and fps > 0:
            try:
                cam.AcquisitionFrameRateEnable.SetValue(True)
                cam.AcquisitionFrameRate.SetValue(float(fps))
            except Exception:
                pass

    def _grab_one(self, cam, idx: int) -> Optional[np.ndarray]:
        try:
            result = cam.RetrieveResult(
                2000, pylon.TimeoutHandling_ThrowException
            )
            if not result.GrabSucceeded():
                result.Release()
                logger.warning(f"Grab 실패 CAM{idx}")
                return None

            img = result.Array.copy()
            pixel_format = result.PixelType
            result.Release()
            return self._to_bgr(img, pixel_format, idx)

        except pylon.TimeoutException:
            logger.warning(f"이미지 취득 타임아웃 CAM{idx} — 재연결 시도")
            self._reconnect(idx)
            return None
        except Exception as e:
            logger.error(f"이미지 취득 오류 CAM{idx}: {e}")
            self._reconnect(idx)
            return None

    def _to_bgr(self, img: np.ndarray, pixel_type, idx: int) -> np.ndarray:
        """픽셀 포맷에 따라 BGR로 변환"""
        import cv2
        try:
            fmt_name = pylon.PixelType_to_str(pixel_type)
        except Exception:
            fmt_name = ""

        if len(img.shape) == 2:
            if fmt_name in _BAYER_FORMATS:
                # Bayer 디모자이킹
                bayer_map = {
                    "BayerRG8":  cv2.COLOR_BAYER_RG2BGR,
                    "BayerGB8":  cv2.COLOR_BAYER_GB2BGR,
                    "BayerGR8":  cv2.COLOR_BAYER_GR2BGR,
                    "BayerBG8":  cv2.COLOR_BAYER_BG2BGR,
                    "BayerRG12": cv2.COLOR_BAYER_RG2BGR,
                    "BayerGB12": cv2.COLOR_BAYER_GB2BGR,
                    "BayerGR12": cv2.COLOR_BAYER_GR2BGR,
                    "BayerBG12": cv2.COLOR_BAYER_BG2BGR,
                }
                code = bayer_map.get(fmt_name, cv2.COLOR_BAYER_RG2BGR)
                if img.dtype != np.uint8:
                    img = (img >> 4).astype(np.uint8)
                return cv2.cvtColor(img, code)
            else:
                # 모노
                return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif len(img.shape) == 3:
            if fmt_name == "RGB8":
                return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            return img  # BGR / 이미 3채널
        else:
            logger.warning(f"CAM{idx}: 알 수 없는 이미지 형상 {img.shape}")
            return img

    def _reconnect(self, idx: int):
        """카메라 연결 끊김 시 재연결 시도"""
        if not PYPYLON_AVAILABLE:
            return
        cfg = self.configs[idx]
        logger.info(f"CAM{idx} ({cfg.label}) 재연결 시도...")
        try:
            old_cam = self._cameras[idx]
            if old_cam is not None:
                try:
                    old_cam.StopGrabbing()
                    old_cam.Close()
                except Exception:
                    pass
            time.sleep(1.0)
            factory = pylon.TlFactory.GetInstance()
            devices = factory.EnumerateDevices()
            cam = self._open_camera(factory, devices, cfg, idx)
            self._cameras[idx] = cam
            logger.info(f"CAM{idx} 재연결 성공")
        except Exception as e:
            logger.error(f"CAM{idx} 재연결 실패: {e}")
            self._cameras[idx] = None

    @staticmethod
    def _dummy_image(idx: int) -> np.ndarray:
        """등록된 더미 이미지가 있으면 로드, 없으면 회색 기본 이미지 반환."""
        import cv2
        cam = CameraRepository.instance().get(idx)
        if cam and cam.dummy_image_path:
            loaded = cv2.imread(cam.dummy_image_path)
            if loaded is not None:
                return loaded
            logger.warning(f"더미 이미지 로드 실패: {cam.dummy_image_path}")

        img = np.ones((1080, 1920, 3), dtype=np.uint8) * 40
        cv2.putText(
            img, f"DUMMY CAM {idx}",
            (800, 540), cv2.FONT_HERSHEY_SIMPLEX,
            3, (80, 80, 80), 4,
        )
        return img
