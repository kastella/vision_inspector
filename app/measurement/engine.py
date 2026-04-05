"""
app/measurement/engine.py
OpenCV 기반 측정 엔진
캘리퍼, 원/홀, 각도 → SpcVariable 변환
"""
from __future__ import annotations
import logging
import time
import math
import numpy as np
import cv2

from app.core.inspection_result import CameraFrame, SpcVariable
from app.core.recipe import MeasurementItem

logger = logging.getLogger(__name__)


class MeasurementEngine:
    """
    레시피의 MeasurementItem 목록을 받아
    이미지에서 측정을 수행하고
    SpcVariable 리스트로 반환한다.
    """

    def __init__(
        self,
        items: list[MeasurementItem],
        px_per_mm: float = 1.0,
    ):
        self.items = items
        self.px_per_mm = px_per_mm   # 픽셀 → mm 변환 비율

    def measure(
        self,
        image: np.ndarray,
        camera_index: int,
        frame: CameraFrame,
    ) -> CameraFrame:
        """
        해당 카메라의 측정 항목만 처리 후
        frame.spc_variables 에 추가하여 반환
        """
        t0 = time.perf_counter()
        cam_items = [it for it in self.items
                     if it.camera_index == camera_index]

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) \
            if len(image.shape) == 3 else image.copy()

        for item in cam_items:
            try:
                var = self._dispatch(gray, item)
                if var is not None:
                    frame.spc_variables.append(var)
            except Exception as e:
                logger.error(f"측정 오류 [{item.id}]: {e}")

        frame.measurement_ms = (time.perf_counter() - t0) * 1000
        return frame

    # ─────────────────────────────────────────
    # 측정 유형 분기
    # ─────────────────────────────────────────
    def _dispatch(
        self, gray: np.ndarray, item: MeasurementItem
    ) -> SpcVariable | None:
        if item.type == "caliper":
            return self._measure_caliper(gray, item)
        elif item.type == "circle":
            return self._measure_circle(gray, item)
        elif item.type == "angle":
            return self._measure_angle(gray, item)
        else:
            logger.warning(f"알 수 없는 측정 유형: {item.type}")
            return None

    # ─────────────────────────────────────────
    # 캘리퍼 측정 (두 에지 간 거리)
    # ─────────────────────────────────────────
    def _measure_caliper(
        self, gray: np.ndarray, item: MeasurementItem
    ) -> SpcVariable | None:
        """
        p1 → p2 방향으로 1D 스캔하여 에지 두 개를 찾고
        서브픽셀 정밀도로 거리를 계산한다.
        """
        p1 = np.array(item.p1, dtype=float)
        p2 = np.array(item.p2, dtype=float)
        direction = p2 - p1
        length = np.linalg.norm(direction)
        if length < 1:
            return None

        unit = direction / length
        normal = np.array([-unit[1], unit[0]])

        # 스캔 라인 프로파일 추출
        num_samples = int(length)
        profile = np.zeros(num_samples, dtype=np.float32)
        scan_width = 5   # 법선 방향 평균 픽셀 수

        h, w = gray.shape
        for i in range(num_samples):
            t = i / max(num_samples - 1, 1)
            cx = p1[0] + t * direction[0]
            cy = p1[1] + t * direction[1]
            vals = []
            for k in range(-scan_width, scan_width + 1):
                px = int(round(cx + k * normal[0]))
                py = int(round(cy + k * normal[1]))
                if 0 <= px < w and 0 <= py < h:
                    vals.append(float(gray[py, px]))
            profile[i] = np.mean(vals) if vals else 0.0

        # 에지 검출 (그래디언트 피크)
        edge1_px, edge2_px = self._find_two_edges(profile, item)
        if edge1_px is None or edge2_px is None:
            logger.debug(f"[{item.id}] 에지 미검출")
            return None

        dist_px = abs(edge2_px - edge1_px)
        dist_mm = dist_px / self.px_per_mm

        return SpcVariable(
            id=item.id,
            name=item.name,
            value_mm=dist_mm,
            nominal_mm=item.nominal_mm,
            upper_tol=item.upper_tol,
            lower_tol=item.lower_tol,
            source="opencv",
            edge_px=[float(edge1_px), float(edge2_px)],
        )

    def _find_two_edges(
        self, profile: np.ndarray, item: MeasurementItem
    ) -> tuple:
        """프로파일에서 첫 번째·마지막 에지 픽셀 위치 반환 (서브픽셀)"""
        if len(profile) < 5:
            return None, None

        kernel = np.array([-1, 0, 1], dtype=np.float32)
        gradient = np.convolve(profile, kernel, mode="same")
        gradient[:2] = 0
        gradient[-2:] = 0

        thr = float(np.max(np.abs(gradient))) * 0.3
        peaks = np.where(np.abs(gradient) > thr)[0]
        if len(peaks) < 2:
            return None, None

        if item.subpixel:
            e1 = self._subpixel_peak(gradient, int(peaks[0]))
            e2 = self._subpixel_peak(gradient, int(peaks[-1]))
        else:
            e1, e2 = float(peaks[0]), float(peaks[-1])
        return e1, e2

    @staticmethod
    def _subpixel_peak(gradient: np.ndarray, idx: int) -> float:
        """포물선 피팅으로 서브픽셀 에지 위치 계산"""
        if idx <= 0 or idx >= len(gradient) - 1:
            return float(idx)
        y0, y1, y2 = (abs(gradient[idx - 1]),
                       abs(gradient[idx]),
                       abs(gradient[idx + 1]))
        denom = y0 - 2 * y1 + y2
        if abs(denom) < 1e-6:
            return float(idx)
        offset = (y0 - y2) / (2 * denom)
        return float(idx) + offset

    # ─────────────────────────────────────────
    # 원/홀 측정 (직경)
    # ─────────────────────────────────────────
    def _measure_circle(
        self, gray: np.ndarray, item: MeasurementItem
    ) -> SpcVariable | None:
        cx, cy = item.center
        r_approx = item.radius_px
        margin = int(r_approx * 0.4)

        # ROI 크롭
        x1 = max(0, int(cx - r_approx - margin))
        y1 = max(0, int(cy - r_approx - margin))
        x2 = min(gray.shape[1], int(cx + r_approx + margin))
        y2 = min(gray.shape[0], int(cy + r_approx + margin))
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        # 에지 검출 후 원 피팅
        edges = cv2.Canny(
            roi,
            item.edge_threshold1,
            item.edge_threshold2,
        )
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not contours:
            return None

        pts = np.vstack([c.reshape(-1, 2) for c in contours])
        if len(pts) < 5:
            return None

        (fx, fy), fr = cv2.minEnclosingCircle(pts)
        diameter_px = fr * 2
        diameter_mm = diameter_px / self.px_per_mm

        return SpcVariable(
            id=item.id,
            name=item.name,
            value_mm=diameter_mm,
            nominal_mm=item.nominal_mm,
            upper_tol=item.upper_tol,
            lower_tol=item.lower_tol,
            source="opencv",
        )

    # ─────────────────────────────────────────
    # 각도 측정 (세 점)
    # ─────────────────────────────────────────
    def _measure_angle(
        self, gray: np.ndarray, item: MeasurementItem
    ) -> SpcVariable | None:
        v = np.array(item.p_vertex, dtype=float)
        a1 = np.array(item.p_arm1, dtype=float)
        a2 = np.array(item.p_arm2, dtype=float)

        vec1 = a1 - v
        vec2 = a2 - v
        len1 = np.linalg.norm(vec1)
        len2 = np.linalg.norm(vec2)
        if len1 < 1 or len2 < 1:
            return None

        cos_a = np.dot(vec1, vec2) / (len1 * len2)
        cos_a = np.clip(cos_a, -1.0, 1.0)
        angle_deg = math.degrees(math.acos(cos_a))

        return SpcVariable(
            id=item.id,
            name=item.name,
            value_mm=angle_deg,   # 각도도 SpcVariable로 통일 (단위는 °)
            nominal_mm=item.nominal_mm,
            upper_tol=item.upper_tol,
            lower_tol=item.lower_tol,
            source="opencv",
        )


# ─────────────────────────────────────────────
# 캘리브레이션 유틸
# ─────────────────────────────────────────────
class CalibrationHelper:
    """
    체커보드 캘리브레이션으로 px_per_mm 계산
    또는 기준물 촬영으로 간이 캘리브레이션
    """

    @staticmethod
    def calc_px_per_mm_from_reference(
        image: np.ndarray,
        p1_px: tuple,
        p2_px: tuple,
        known_mm: float,
    ) -> float:
        """두 점 픽셀 거리와 실제 거리(mm)로 비율 계산"""
        dist_px = math.dist(p1_px, p2_px)
        if dist_px < 1 or known_mm <= 0:
            return 1.0
        return dist_px / known_mm

    @staticmethod
    def calibrate_checkerboard(
        images: list[np.ndarray],
        board_size: tuple = (9, 6),
        square_mm: float = 25.0,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """
        체커보드 이미지로 카메라 캘리브레이션.
        Returns: (px_per_mm, camera_matrix, dist_coeffs)
        """
        objp = np.zeros(
            (board_size[0] * board_size[1], 3), np.float32
        )
        objp[:, :2] = np.mgrid[
            0:board_size[0], 0:board_size[1]
        ].T.reshape(-1, 2) * square_mm

        obj_pts, img_pts = [], []
        for img in images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) \
                if len(img.shape) == 3 else img
            ret, corners = cv2.findChessboardCorners(gray, board_size)
            if ret:
                criteria = (
                    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    30, 0.001,
                )
                corners = cv2.cornerSubPix(
                    gray, corners, (11, 11), (-1, -1), criteria
                )
                obj_pts.append(objp)
                img_pts.append(corners)

        if not img_pts:
            return 1.0, np.eye(3), np.zeros(5)

        h, w = images[0].shape[:2]
        ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
            obj_pts, img_pts, (w, h), None, None
        )
        fx = K[0, 0]
        px_per_mm = fx / square_mm
        return px_per_mm, K, D


# ─────────────────────────────────────────────
# SPC 통계 계산 유틸리티 (구 app/measurement/spc.py)
# - X̄-R 관리도 데이터 생성
# - Cp / Cpk 계산
# - 관리 이탈 감지 (Western Electric Rules)
# ─────────────────────────────────────────────
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class SpcResult:
    measurement_id: str
    measurement_name: str
    nominal_mm: float
    usl: float          # 상한 규격
    lsl: float          # 하한 규격
    values: list[float]

    # X̄-R 관리도
    xbar: list[float] = None        # 서브그룹 평균
    r_values: list[float] = None    # 서브그룹 범위
    xbar_cl: float = 0.0            # X̄ 관리 중심선
    xbar_ucl: float = 0.0           # X̄ 상한관리선
    xbar_lcl: float = 0.0           # X̄ 하한관리선
    r_cl: float = 0.0               # R 관리 중심선
    r_ucl: float = 0.0              # R 상한관리선

    # 공정 능력
    mean: float = 0.0
    std: float = 0.0
    cp: float = 0.0
    cpk: float = 0.0

    # 이상 포인트 인덱스
    out_of_control: list[int] = None

    def to_dict(self) -> dict:
        return {
            "measurement_id": self.measurement_id,
            "nominal_mm": self.nominal_mm,
            "usl": self.usl,
            "lsl": self.lsl,
            "mean": round(self.mean, 4),
            "std": round(self.std, 4),
            "cp": round(self.cp, 3),
            "cpk": round(self.cpk, 3),
            "xbar_ucl": round(self.xbar_ucl, 4),
            "xbar_cl": round(self.xbar_cl, 4),
            "xbar_lcl": round(self.xbar_lcl, 4),
        }


# X̄-R 관리도 상수 (서브그룹 크기별)
_A2 = {2: 1.880, 3: 1.023, 4: 0.729, 5: 0.577,
       6: 0.483, 7: 0.419, 8: 0.373, 9: 0.337, 10: 0.308}
_D3 = {2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0.076,
       8: 0.136, 9: 0.184, 10: 0.223}
_D4 = {2: 3.267, 3: 2.574, 4: 2.282, 5: 2.114,
       6: 2.004, 7: 1.924, 8: 1.864, 9: 1.816, 10: 1.777}


def calculate_spc(
    values: list[float],
    nominal_mm: float,
    upper_tol: float,
    lower_tol: float,
    subgroup_size: int = 5,
    measurement_id: str = "",
    measurement_name: str = "",
) -> SpcResult:
    """
    측정값 리스트로 SPC 결과 계산.
    최소 subgroup_size * 2 개 이상의 데이터 필요.
    """
    usl = nominal_mm + upper_tol
    lsl = nominal_mm - lower_tol
    result = SpcResult(
        measurement_id=measurement_id,
        measurement_name=measurement_name,
        nominal_mm=nominal_mm,
        usl=usl,
        lsl=lsl,
        values=list(values),
        out_of_control=[],
    )

    if len(values) < subgroup_size:
        return result

    arr = np.array(values, dtype=float)
    result.mean = float(np.mean(arr))
    result.std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

    # Cp / Cpk
    if result.std > 0:
        result.cp = (usl - lsl) / (6 * result.std)
        cpu = (usl - result.mean) / (3 * result.std)
        cpl = (result.mean - lsl) / (3 * result.std)
        result.cpk = min(cpu, cpl)
    else:
        result.cp = 999.0
        result.cpk = 999.0

    # X̄-R 서브그룹 분할
    n = min(subgroup_size, 10)
    n = max(n, 2)
    groups = [arr[i:i+n] for i in range(0, len(arr) - n + 1, n)]
    if not groups:
        return result

    xbars = [float(np.mean(g)) for g in groups]
    ranges = [float(np.max(g) - np.min(g)) for g in groups]
    result.xbar = xbars
    result.r_values = ranges

    xbar_bar = float(np.mean(xbars))
    r_bar = float(np.mean(ranges))
    result.xbar_cl = xbar_bar
    result.r_cl = r_bar

    a2 = _A2.get(n, 0.577)
    d3 = _D3.get(n, 0.0)
    d4 = _D4.get(n, 2.114)

    result.xbar_ucl = xbar_bar + a2 * r_bar
    result.xbar_lcl = xbar_bar - a2 * r_bar
    result.r_ucl = d4 * r_bar

    # 관리 이탈 포인트 감지 (단순: UCL/LCL 초과)
    result.out_of_control = [
        i for i, v in enumerate(xbars)
        if v > result.xbar_ucl or v < result.xbar_lcl
    ]

    return result
