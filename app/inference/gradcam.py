"""
app/inference/gradcam.py

Grad-CAM 시각화 — PyTorch 체크포인트 또는 ONNX + 체크포인트 조합으로
분류 모델이 이미지의 어디를 보고 판단했는지 히트맵을 생성한다.

사용 흐름:
  result = run_gradcam(
      pt_path   = "runs/train/exp/weights/best.pt",
      img_path  = "sample.jpg",
      roi       = [1115, 884, 950, 589],  # optional (없으면 전체)
      target_class = None,                # None=top-1, int=특정 클래스
  )
  # result.heatmap:  (H,W) float32 0~1
  # result.overlay:  (H,W,3) BGR  (원본 + 히트맵 합성)
  # result.pred_cls: str
  # result.pred_conf: float
  # result.class_names: list[str]
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class GradCAMResult:
    heatmap: np.ndarray        # (H,W) float32 0~1
    overlay: np.ndarray        # (H,W,3) BGR
    pred_cls: str
    pred_conf: float
    class_names: list[str]
    pred_idx: int
    probs: np.ndarray          # 전체 클래스 확률


def _find_last_conv(model) -> str | None:
    """모델에서 마지막 Conv2d 계층의 이름을 찾는다."""
    import torch.nn as nn
    last_name = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            last_name = name
    return last_name


def _get_module_by_name(model, name: str):
    parts = name.split(".")
    mod = model
    for p in parts:
        mod = getattr(mod, p)
    return mod


def run_gradcam(
    pt_path: str,
    img_path: str,
    roi: list[int] | None = None,
    target_class: int | None = None,
    imgsz: int | None = None,
) -> GradCAMResult:
    """
    Grad-CAM 실행.

    Parameters
    ----------
    pt_path : 체크포인트 (.pt) 경로 — tv_trainer가 저장한 형식
    img_path : 이미지 파일 경로
    roi : [x, y, w, h] — ROI 크롭. None이면 전체
    target_class : 히트맵을 뽑을 클래스 인덱스. None이면 top-1
    imgsz : 입력 크기 (None이면 체크포인트에서 자동)
    """
    import torch
    import torch.nn.functional as F

    # ── 1) 체크포인트 로드 ──
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    num_classes = ckpt["num_classes"]
    classes = ckpt["classes"]
    _imgsz = imgsz or ckpt.get("imgsz", 224)
    ckpt_roi = ckpt.get("roi")

    # roi 우선순위: 인자 > 체크포인트
    if roi is None and ckpt_roi:
        roi = ckpt_roi

    # tv_trainer 와 동일한 모델 빌드
    from app.training.tv_trainer import TvTrainWorker
    model = TvTrainWorker._build_model(arch, num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # ── 2) 이미지 전처리 ──
    raw = np.frombuffer(Path(img_path).read_bytes(), dtype=np.uint8)
    img_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {img_path}")

    full_h, full_w = img_bgr.shape[:2]
    roi_box: tuple[int, int, int, int] | None = None  # (x1, y1, x2, y2)

    # ROI 크롭
    if roi and len(roi) == 4:
        rx, ry, rw, rh = roi
        x1, y1 = max(0, int(rx)), max(0, int(ry))
        x2, y2 = min(full_w, int(rx + rw)), min(full_h, int(ry + rh))
        if x2 > x1 and y2 > y1:
            img_bgr = img_bgr[y1:y2, x1:x2]
            roi_box = (x1, y1, x2, y2)

    orig_h, orig_w = img_bgr.shape[:2]

    # 리사이즈 + 정규화 (학습 파이프라인과 동일)
    resized = cv2.resize(img_bgr, (_imgsz, _imgsz), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = (rgb - mean) / std

    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)  # (1,3,H,W)

    # ── 3) 마지막 Conv 레이어에 훅 등록 ──
    target_layer_name = _find_last_conv(model)
    if target_layer_name is None:
        raise RuntimeError("Conv2d 레이어를 찾을 수 없습니다.")
    target_layer = _get_module_by_name(model, target_layer_name)

    activations = {}
    gradients = {}

    def fwd_hook(module, inp, out):
        activations["value"] = out.detach()

    def bwd_hook(module, grad_in, grad_out):
        gradients["value"] = grad_out[0].detach()

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    # ── 4) Forward + Backward ──
    tensor.requires_grad_(True)
    logits = model(tensor)  # (1, num_classes)
    probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]

    if target_class is None:
        target_class = int(np.argmax(probs))

    model.zero_grad()
    logits[0, target_class].backward()

    h_fwd.remove()
    h_bwd.remove()

    # ── 5) Grad-CAM 계산 ──
    act = activations["value"]  # (1, C, h, w)
    grad = gradients["value"]   # (1, C, h, w)

    # Global average pooling of gradients → channel weights
    weights = grad.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)
    cam = (weights * act).sum(dim=1, keepdim=True)  # (1, 1, h, w)
    cam = F.relu(cam)
    cam = cam.squeeze().cpu().numpy()  # (h, w)

    # 정규화
    cam_min, cam_max = cam.min(), cam.max()
    if cam_max - cam_min > 1e-8:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    # 원본(또는 ROI) 크기로 업스케일
    heatmap_roi = cv2.resize(cam, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    # ── 6) 오버레이 합성 (ROI 내부만) ──
    heatmap_color = cv2.applyColorMap(
        (heatmap_roi * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    overlay_roi = cv2.addWeighted(img_bgr, 0.55, heatmap_color, 0.45, 0)

    # 예측 라벨 표시
    pred_cls = classes[target_class] if target_class < len(classes) else str(target_class)
    pred_conf = float(probs[target_class])
    label = f"{pred_cls}  {pred_conf*100:.1f}%"
    cv2.putText(
        overlay_roi, label, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
    )

    # ROI 바깥은 0 으로 채운 전체 이미지 크기 heatmap/overlay
    if roi_box is not None:
        x1, y1, x2, y2 = roi_box
        heatmap_full = np.zeros((full_h, full_w), dtype=np.float32)
        heatmap_full[y1:y2, x1:x2] = heatmap_roi
        full_raw = np.frombuffer(Path(img_path).read_bytes(), dtype=np.uint8)
        full_bgr = cv2.imdecode(full_raw, cv2.IMREAD_COLOR)
        overlay_full = full_bgr.copy()
        overlay_full[y1:y2, x1:x2] = overlay_roi
    else:
        heatmap_full = heatmap_roi
        overlay_full = overlay_roi

    return GradCAMResult(
        heatmap=heatmap_full,
        overlay=overlay_full,
        pred_cls=pred_cls,
        pred_conf=pred_conf,
        class_names=classes,
        pred_idx=target_class,
        probs=probs,
    )


def run_gradcam_yolo(
    pt_path: str,
    img_path: str,
    roi: list[int] | None = None,
    target_class: int | None = None,
    imgsz: int | None = None,
) -> GradCAMResult:
    """
    Ultralytics YOLO (.pt) 전용 Grad-CAM.
    task 자동 감지 — classify / detect 둘 다 지원.

    - classify: 타겟 점수 = 예측 클래스의 logit
    - detect:   타겟 점수 = 모든 detection 의 최고 클래스 신뢰도 합
                 (target_class 지정 시 해당 채널만)
    타겟 레이어: SPPF (없으면 마지막 Conv2d)
    """
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO

    yolo = YOLO(pt_path)
    task = getattr(yolo, "task", "detect") or "detect"
    # names: dict[int, str] 또는 list
    names_raw = getattr(yolo, "names", None) or {}
    if isinstance(names_raw, dict):
        classes = [names_raw[i] for i in sorted(names_raw.keys())]
    else:
        classes = list(names_raw)
    if not classes:
        classes = ["(unknown)"]

    model = yolo.model  # torch.nn.Module
    model.eval()

    # ── 이미지 로드 + ROI ──
    raw = np.frombuffer(Path(img_path).read_bytes(), dtype=np.uint8)
    img_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {img_path}")
    full_h, full_w = img_bgr.shape[:2]
    roi_box: tuple[int, int, int, int] | None = None
    if roi and len(roi) == 4:
        rx, ry, rw, rh = roi
        x1, y1 = max(0, int(rx)), max(0, int(ry))
        x2, y2 = min(full_w, int(rx + rw)), min(full_h, int(ry + rh))
        if x2 > x1 and y2 > y1:
            img_bgr = img_bgr[y1:y2, x1:x2]
            roi_box = (x1, y1, x2, y2)
    orig_h, orig_w = img_bgr.shape[:2]

    # 입력 크기: classify 는 224, detect 는 640 기본
    _imgsz = imgsz or (224 if task == "classify" else 640)
    resized = cv2.resize(img_bgr, (_imgsz, _imgsz), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
    tensor.requires_grad_(True)

    # ── 타겟 레이어 선택 ──
    # detect: Detect 헤드가 받는 3개 스케일(P3/P4/P5) 레이어 모두 사용
    #         (SPPF 단독은 20×20 해상도라 위치가 부정확함)
    # classify: SPPF → 없으면 마지막 Conv2d
    target_layers: list = []
    if task != "classify":
        try:
            seq = model.model  # ultralytics DetectionModel.model = nn.Sequential
            detect_mod = None
            for m in seq:
                cn = m.__class__.__name__
                if cn in ("Detect", "DetectionHead", "Segment", "Pose", "OBB"):
                    detect_mod = m
            if detect_mod is not None:
                f = getattr(detect_mod, "f", None)
                if isinstance(f, (list, tuple)):
                    for i in f:
                        if 0 <= i < len(seq):
                            target_layers.append(seq[i])
        except Exception as e:
            logger.warning("Detect 헤드 탐색 실패 → SPPF 폴백: %s", e)

    if not target_layers:
        # 폴백: SPPF
        for _name, mod in model.named_modules():
            if mod.__class__.__name__ == "SPPF":
                target_layers = [mod]
        if not target_layers:
            last_name = _find_last_conv(model)
            if last_name is None:
                raise RuntimeError("Grad-CAM 타겟 레이어를 찾을 수 없습니다.")
            target_layers = [_get_module_by_name(model, last_name)]

    acts_list: list = [{} for _ in target_layers]
    grads_list: list = [{} for _ in target_layers]
    hook_handles: list = []

    for i, layer in enumerate(target_layers):
        a, g = acts_list[i], grads_list[i]

        def make_fwd(d):
            def h(_m, _inp, o):
                d["v"] = o
            return h

        def make_bwd(d):
            def h(_m, _gi, go):
                d["v"] = go[0].detach()
            return h

        hook_handles.append(layer.register_forward_hook(make_fwd(a)))
        hook_handles.append(layer.register_full_backward_hook(make_bwd(g)))

    model.zero_grad()
    out = model(tensor)

    # ── 타겟 스칼라 계산 ──
    if task == "classify":
        logits = out if isinstance(out, torch.Tensor) else out[0]
        probs_t = F.softmax(logits, dim=1)[0]
        if target_class is None:
            target_class = int(probs_t.argmax().item())
        scalar = logits[0, target_class]
        probs = probs_t.detach().cpu().numpy()
    else:
        # detect output: (preds, …) — preds shape (1, 4+C, N)
        preds = out[0] if isinstance(out, (tuple, list)) else out
        # preds 포맷 방어 코드
        if preds.dim() != 3:
            raise RuntimeError(f"예상치 못한 detect 출력 형태: {tuple(preds.shape)}")
        n_cls = preds.shape[1] - 4
        cls_scores = preds[0, 4:4 + n_cls, :]       # (C, N)
        per_anchor_max, per_anchor_cls = cls_scores.max(dim=0)  # (N,), (N,)

        # 신뢰도 임계값 — 낮은 점수 앵커는 배경 노이즈로 취급해 제외
        # (ultralytics 기본 0.25 와 유사하되, 아무것도 안 잡히는 이미지 대비 하한 설정)
        conf_thr = 0.25
        if target_class is not None and 0 <= target_class < n_cls:
            # 지정 클래스: 그 클래스가 top-class 이면서 임계값 이상인 앵커만
            mask = (per_anchor_cls == target_class) & (per_anchor_max >= conf_thr)
            if mask.any():
                scalar = cls_scores[target_class][mask].sum()
            else:
                # 임계값 못 넘으면 해당 클래스 최댓값 1개만
                scalar = cls_scores[target_class].max()
        else:
            mask = per_anchor_max >= conf_thr
            if not mask.any():
                # 아무 앵커도 임계값을 못 넘으면 top-5 만 쓴다 — 전체 합은 배경에 묻혀 의미 없음
                top_k = min(5, per_anchor_max.numel())
                _, top_idx = per_anchor_max.topk(top_k)
                mask = torch.zeros_like(per_anchor_max, dtype=torch.bool)
                mask[top_idx] = True
            scalar = per_anchor_max[mask].sum()
            # 가장 높은 점수의 앵커가 지목하는 클래스
            best_idx = int(per_anchor_max.argmax().item())
            target_class = int(per_anchor_cls[best_idx].item())
        # 리포트용 확률: 클래스별 max confidence
        probs = cls_scores.detach().max(dim=1).values.cpu().numpy()

    scalar.backward()
    for h in hook_handles:
        h.remove()

    # ── 다중 스케일 CAM 합성 ──
    # 각 타겟에서 CAM 을 계산해 입력 크기로 리샘플 후 element-wise max
    # (max 는 가장 강한 응답을 보존해 위치 선명도가 좋음)
    per_scale: list = []
    for a, g in zip(acts_list, grads_list):
        if "v" not in a or "v" not in g:
            continue
        act = a["v"].detach()
        grad = g["v"]
        weights = grad.mean(dim=[2, 3], keepdim=True)
        c = (weights * act).sum(dim=1, keepdim=True)
        c = F.relu(c).squeeze().cpu().numpy()
        cmin, cmax = float(c.min()), float(c.max())
        if cmax - cmin > 1e-8:
            c = (c - cmin) / (cmax - cmin)
        else:
            c = np.zeros_like(c)
        # 입력 크기로 리샘플
        c = cv2.resize(c, (_imgsz, _imgsz), interpolation=cv2.INTER_LINEAR)
        per_scale.append(c)

    if not per_scale:
        raise RuntimeError("Grad-CAM 활성화/그래디언트를 수집하지 못했습니다.")

    cam = np.maximum.reduce(per_scale) if len(per_scale) > 1 else per_scale[0]
    cmin, cmax = float(cam.min()), float(cam.max())
    if cmax - cmin > 1e-8:
        cam = (cam - cmin) / (cmax - cmin)
    else:
        cam = np.zeros_like(cam)

    heatmap_roi = cv2.resize(cam, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    heatmap_color = cv2.applyColorMap(
        (heatmap_roi * 255).astype(np.uint8), cv2.COLORMAP_JET
    )
    overlay_roi = cv2.addWeighted(img_bgr, 0.55, heatmap_color, 0.45, 0)

    pred_cls = classes[target_class] if 0 <= target_class < len(classes) else str(target_class)
    pred_conf = float(probs[target_class]) if target_class < len(probs) else 0.0
    label = f"[{task}] {pred_cls}  {pred_conf*100:.1f}%"
    cv2.putText(overlay_roi, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    # ROI 바깥은 0 으로 채운 전체 이미지 크기 heatmap/overlay
    if roi_box is not None:
        x1, y1, x2, y2 = roi_box
        heatmap_full = np.zeros((full_h, full_w), dtype=np.float32)
        heatmap_full[y1:y2, x1:x2] = heatmap_roi
        full_raw = np.frombuffer(Path(img_path).read_bytes(), dtype=np.uint8)
        full_bgr = cv2.imdecode(full_raw, cv2.IMREAD_COLOR)
        overlay_full = full_bgr.copy()
        overlay_full[y1:y2, x1:x2] = overlay_roi
    else:
        heatmap_full = heatmap_roi
        overlay_full = overlay_roi

    return GradCAMResult(
        heatmap=heatmap_full,
        overlay=overlay_full,
        pred_cls=pred_cls,
        pred_conf=pred_conf,
        class_names=classes,
        pred_idx=target_class,
        probs=probs,
    )


def run_gradcam_auto(
    pt_path: str,
    img_path: str,
    roi: list[int] | None = None,
    target_class: int | None = None,
    imgsz: int | None = None,
) -> GradCAMResult:
    """체크포인트 형식을 자동 감지 — tv_trainer / ultralytics YOLO 모두 지원."""
    import torch
    try:
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    except Exception as e:
        raise RuntimeError(f"체크포인트 로드 실패: {e}") from e

    if isinstance(ckpt, dict) and "arch" in ckpt and "state_dict" in ckpt:
        # tv_trainer 형식
        return run_gradcam(pt_path, img_path, roi, target_class, imgsz)
    # ultralytics YOLO 형식 (dict 에 "model" 키 포함)
    return run_gradcam_yolo(pt_path, img_path, roi, target_class, imgsz)


def find_checkpoint_for_onnx(onnx_path: str) -> str | None:
    """ONNX 와 같은 폴더에 있는 .pt 체크포인트를 찾는다."""
    p = Path(onnx_path)
    candidates = [
        p.with_suffix(".pt"),
        p.parent / "best.pt",
        p.parent / "last.pt",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None
