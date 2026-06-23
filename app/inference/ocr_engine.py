"""
app/inference/ocr_engine.py
OCR 엔진 래퍼 — PaddleOCR / EasyOCR / Qwen3-VL

엔진 선택 (OcrConfig.engine):
    paddleocr  — 경량·빠름 (CPU 가능)
    easyocr    — 다국어 범용 (CPU 가능)
    qwen3vl    — 최고 정확도, 접힘·왜곡 강인 (GPU 권장)

Qwen3-VL 디바이스 자동 선택:
    Windows CUDA  →  cuda  (8-bit 양자화 옵션)
    Mac Silicon   →  mps   (float16)
    기타          →  cpu   (느림)
"""
from __future__ import annotations
import logging
import numpy as np
from app.core.inspection_result import CameraFrame, OcrItem
from app.core.recipe import OcrConfig
from app.inference import silence_fd as _silence_fd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# OCR 전처리 — 영문+숫자 코드 인식률 향상
# ─────────────────────────────────────────────

def _preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """
    소형 ROI(ALC 코드 등 짧은 영문+숫자)의 인식률을 높이는 전처리.
    1. 이미지가 너무 작으면 업스케일 (최소 64px 높이)
    2. 그레이스케일 → CLAHE 대비 향상 → 샤프닝
    3. BGR로 복원 (PaddleOCR/EasyOCR 모두 BGR 입력 허용)
    """
    import cv2
    h, w = image.shape[:2]

    # 1. 업스케일 (높이 기준 최소 80px)
    if h < 80:
        scale = max(2, 80 // h)
        image = cv2.resize(image, (w * scale, h * scale),
                           interpolation=cv2.INTER_CUBIC)

    # 2. 그레이스케일 변환
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 3. CLAHE 대비 향상
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    gray = clahe.apply(gray)

    # 4. 언샤프 마스킹 (샤프닝)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    gray = cv2.addWeighted(gray, 1.8, blur, -0.8, 0)

    # 5. BGR로 복원
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ─────────────────────────────────────────────
# 디바이스 감지
# ─────────────────────────────────────────────

def _detect_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            logger.info(f"CUDA 사용: {torch.cuda.get_device_name(0)}")
            return "cuda"
        if torch.backends.mps.is_available():
            logger.info("Apple Silicon MPS 사용")
            return "mps"
    except ImportError:
        pass
    logger.info("CPU 사용 (torch 미설치 또는 GPU 없음)")
    return "cpu"


# ─────────────────────────────────────────────
# Qwen3-VL 백엔드
# ─────────────────────────────────────────────

class _Qwen3VLBackend:
    """Qwen2-VL 비전-언어 모델 OCR 백엔드."""

    def __init__(self, model_id: str, quantize: bool = False):
        self._model_id  = model_id
        self._quantize  = quantize
        self._device    = _detect_device()
        self._model     = None
        self._processor = None

    def load(self):
        import torch
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

        logger.info(f"Qwen3-VL 로드: {self._model_id}  device={self._device}")

        kwargs: dict = {}

        if self._device == "cuda":
            if self._quantize:
                try:
                    from transformers import BitsAndBytesConfig
                    kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                    logger.info("8-bit 양자화 적용 (VRAM 절약)")
                except ImportError:
                    logger.warning("bitsandbytes 미설치 — 양자화 없이 로드")
            kwargs["torch_dtype"] = "auto"
            kwargs["device_map"]  = "auto"

        elif self._device == "mps":
            kwargs["torch_dtype"] = torch.float16

        else:  # cpu
            kwargs["torch_dtype"] = torch.float32
            kwargs["device_map"]  = "auto"

        import os as _os
        from pathlib import Path as _P
        src = self._model_id   # 로컬 경로 or HF 모델 ID

        _is_local = _os.path.isdir(src)

        if not _is_local:
            # 로컬 경로처럼 보이지만 폴더가 없는 경우 → 생성 후 다운로드
            _src_path = _P(src)
            if _src_path.is_absolute() or _src_path.parts[0] in (".", ".."):
                logger.info(f"지정 경로에 모델 없음. 다운로드 시작: {src}")
                try:
                    from huggingface_hub import snapshot_download
                    # HF 모델 ID를 폴더명에서 추론 (마지막 디렉터리명 기준)
                    _hf_id = f"Qwen/{_src_path.name}" if "/" not in str(src) else None
                    if _hf_id is None:
                        raise ValueError(f"HF 모델 ID를 추론할 수 없습니다: {src}")
                    snapshot_download(repo_id=_hf_id, local_dir=str(_src_path))
                    _is_local = True
                    src = str(_src_path)
                except Exception as dl_err:
                    raise RuntimeError(
                        f"모델 다운로드 실패: {dl_err}\n\n"
                        f"수동 다운로드:\n"
                        f"  huggingface-cli download Qwen/{_src_path.name} "
                        f"--local-dir {src}"
                    ) from dl_err
            else:
                # 순수 HF 모델 ID (Qwen/Qwen3-VL-8B-Instruct 등)
                logger.info(f"HF 모델 ID로 로드: {src}")

        _load_kw = dict(local_files_only=_is_local, **kwargs)
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(src, **_load_kw)
        if self._device == "mps":
            self._model = self._model.to("mps")

        self._processor = AutoProcessor.from_pretrained(src, local_files_only=_is_local)
        logger.info("Qwen3-VL 로드 완료")

    def run(self, image: np.ndarray) -> list[OcrItem]:
        import torch
        from PIL import Image as PILImage

        # BGR(OpenCV) → RGB(PIL)
        pil_img = PILImage.fromarray(image[..., ::-1])

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": (
                        "이미지에 있는 모든 텍스트를 정확히 추출해주세요. "
                        "텍스트만 줄 단위로 출력하고 다른 설명은 하지 마세요."
                    )},
                ],
            }
        ]

        text_prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # 이미지 입력 처리 (qwen_vl_utils 있으면 사용, 없으면 직접 처리)
        try:
            from qwen_vl_utils import process_vision_info
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self._processor(
                text=[text_prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
        except ImportError:
            inputs = self._processor(
                text=[text_prompt],
                images=[pil_img],
                padding=True,
                return_tensors="pt",
            )

        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
            )

        # 입력 토큰 제외 → 생성 부분만 디코딩
        prompt_len = inputs["input_ids"].shape[1]
        generated  = output_ids[:, prompt_len:]
        text_out   = self._processor.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()

        if not text_out:
            return []

        # 줄 단위로 OcrItem 생성 (VLM은 bounding box 없음)
        items = []
        for line in text_out.splitlines():
            line = line.strip()
            if line:
                items.append(OcrItem(
                    text=line,
                    confidence=1.0,
                    source="qwen3vl",
                ))
        logger.debug(f"Qwen3-VL 인식 결과: {[i.text for i in items]}")
        return items

    def unload(self):
        try:
            import torch
            del self._model
            del self._processor
            self._model     = None
            self._processor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


# ─────────────────────────────────────────────
# OcrEngine (공용 인터페이스)
# ─────────────────────────────────────────────

class OcrEngine:
    def __init__(self, config: OcrConfig):
        self.config   = config
        self._ocr     = None                    # paddleocr / easyocr 객체
        self._backend: _Qwen3VLBackend | None = None  # qwen3vl 백엔드

    def load(self):
        if not self.config.enabled:
            return
        try:
            if self.config.engine == "paddleocr":
                import logging as _logging
                # PaddleX / httpx Python logger 억제 (다운로드 progress, HTTP 로그)
                for _n in ("paddleocr", "paddlex", "ppocr", "httpx", "httpcore",
                           "_client", "hf_hub_download", "huggingface_hub"):
                    _lg = _logging.getLogger(_n)
                    _lg.setLevel(_logging.CRITICAL)
                    _lg.propagate = False

                from pathlib import Path as _Path
                _model_base = _Path.home() / ".paddlex" / "official_models"
                _det_dir = _model_base / "PP-OCRv5_server_det"
                _rec_dir = _model_base / "en_PP-OCRv5_mobile_rec"

                # import + 초기화 전체를 fd 억제 블록으로 감싼다.
                # PaddleX는 print()로 직접 stdout에 ANSI 컬러 경로를 출력하므로
                # Python logging 레벨 설정만으로는 부족하다.
                with _silence_fd():
                    from paddleocr import PaddleOCR
                    try:
                        # PaddleOCR 3.x — 캐시 모델 직접 지정, 다운로드 없음
                        _kwargs: dict = dict(
                            use_doc_orientation_classify=False,
                            use_doc_unwarping=False,
                            use_textline_orientation=False,
                            text_det_thresh=0.3,
                            text_det_box_thresh=0.4,
                            text_det_unclip_ratio=1.6,
                        )
                        if _det_dir.exists():
                            _kwargs["text_detection_model_name"] = "PP-OCRv5_server_det"
                            _kwargs["text_detection_model_dir"]  = str(_det_dir)
                        if _rec_dir.exists():
                            _kwargs["text_recognition_model_name"] = "en_PP-OCRv5_mobile_rec"
                            _kwargs["text_recognition_model_dir"]  = str(_rec_dir)
                        self._ocr = PaddleOCR(**_kwargs)
                    except TypeError:
                        # PaddleOCR 2.x 구버전 호환
                        lang = getattr(self.config, "lang", "en") or "en"
                        self._ocr = PaddleOCR(
                            use_angle_cls=True, lang=lang,
                            use_gpu=False, show_log=False,
                        )

            elif self.config.engine == "easyocr":
                with _silence_fd():
                    import easyocr
                    lang = getattr(self.config, "lang", "en") or "en"
                    # easyocr 언어 코드 매핑 — ko/korean: 캐시된 korean_g2 사용 (영문+숫자 포함)
                    lang_map = {"korean": ["ko", "en"], "en": ["ko", "en"], "ko": ["ko", "en"]}
                    readers = lang_map.get(lang, ["ko", "en"])
                    self._ocr = easyocr.Reader(
                        readers,
                        gpu=False,
                        download_enabled=False,   # 다운로드 금지 — 캐시 모델만 사용
                    )

            elif self.config.engine == "qwen3vl":
                self._backend = _Qwen3VLBackend(
                    model_id=getattr(self.config, "model_id", "Qwen/Qwen3-VL-8B-Instruct"),
                    quantize=getattr(self.config, "quantize", False),
                )
                self._backend.load()

            logger.info(f"OCR 엔진 로드 완료: {self.config.engine}")

        except Exception as e:
            logger.error(f"OCR 로드 실패 [{self.config.engine}]: {e}", exc_info=True)
            raise

    def run(self, image: np.ndarray, frame: CameraFrame) -> CameraFrame:
        if not self.config.enabled:
            return frame
        try:
            import cv2 as _cv2, tempfile as _tf, os as _os
            roi_cfg = self.config.roi
            logger.info(f"OCR run — 원본: {image.shape}, ROI: {roi_cfg}")
            roi = self._crop_roi(image)
            logger.info(f"OCR run — 크롭 후: {roi.shape}")
            # 크롭된 원본 저장 (디버그)
            _dbg = _os.path.join(_tf.gettempdir(), "ocr_debug_raw.png")
            _cv2.imwrite(_dbg, roi)
            logger.info(f"OCR 디버그 이미지 → {_dbg}")
            roi = _preprocess_for_ocr(roi)
            _dbg2 = _os.path.join(_tf.gettempdir(), "ocr_debug_pre.png")
            _cv2.imwrite(_dbg2, roi)
            logger.info(f"OCR 전처리 이미지 → {_dbg2}")

            if self.config.engine == "paddleocr" and self._ocr:
                try:
                    results = self._ocr.ocr(roi, cls=True)
                except TypeError:
                    results = self._ocr.ocr(roi)
                for res in (results or []):
                    # PaddleOCR 3.x: OCRResult 객체 (rec_texts/rec_scores/dt_polys)
                    if hasattr(res, 'get'):
                        texts  = res.get('rec_texts', []) or []
                        scores = res.get('rec_scores', []) or []
                        polys  = res.get('dt_polys', []) or []
                        for i, (text, conf) in enumerate(zip(texts, scores)):
                            text = text.strip()
                            if not text:
                                continue
                            bbox_px = []
                            if i < len(polys):
                                p = polys[i]
                                bbox_px = [int(p[0][0]), int(p[0][1]),
                                           int(p[2][0]), int(p[2][1])]
                            frame.ocr_items.append(OcrItem(
                                text=text, confidence=float(conf),
                                bbox_px=bbox_px, source="paddleocr",
                            ))
                            logger.info(f"PaddleOCR: '{text}'  conf={conf:.3f}")
                    else:
                        # PaddleOCR 2.x 구형식: [bbox, (text, conf)]
                        for line in (res or []):
                            try:
                                bbox, (text, conf) = line
                            except (ValueError, TypeError):
                                continue
                            text = text.strip()
                            if not text:
                                continue
                            frame.ocr_items.append(OcrItem(
                                text=text, confidence=float(conf),
                                bbox_px=[int(bbox[0][0]), int(bbox[0][1]),
                                         int(bbox[2][0]), int(bbox[2][1])],
                                source="paddleocr",
                            ))
                            logger.info(f"PaddleOCR: '{text}'  conf={conf:.3f}")

            elif self.config.engine == "easyocr" and self._ocr:
                results = self._ocr.readtext(
                    roi,
                    detail=1,
                    paragraph=False,
                    min_size=10,
                    text_threshold=0.5,
                    low_text=0.3,
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.",
                )
                logger.debug(f"EasyOCR 원시 결과 ({len(results)}건): {[(t, f'{c:.2f}') for _, t, c in results]}")
                for bbox, text, conf in results:
                    text = text.strip()
                    if not text:
                        continue
                    frame.ocr_items.append(OcrItem(
                        text=text, confidence=float(conf),
                        source="easyocr",
                    ))
                    logger.info(f"EasyOCR: '{text}'  conf={conf:.3f}")

            elif self.config.engine == "qwen3vl" and self._backend:
                frame.ocr_items.extend(self._backend.run(roi))

            # confidence 기준 내림차순 정렬
            frame.ocr_items.sort(key=lambda x: x.confidence, reverse=True)

            # 패턴 필터 적용
            pattern = getattr(self.config, "pattern", "") or ""
            if pattern and frame.ocr_items:
                import re as _re
                try:
                    _pat = _re.compile(pattern, _re.IGNORECASE)
                    filtered = [i for i in frame.ocr_items if _pat.search(i.text)]
                    if filtered:          # 매칭 결과가 있을 때만 교체
                        frame.ocr_items = filtered
                    logger.debug(f"패턴 필터 '{pattern}' 적용 후: {[i.text for i in frame.ocr_items]}")
                except _re.error as pe:
                    logger.warning(f"OCR 패턴 오류 (무시): {pe}")

        except Exception as e:
            logger.error(f"OCR 실행 오류: {e}", exc_info=True)
        return frame

    def _crop_roi(self, image: np.ndarray) -> np.ndarray:
        roi = self.config.roi
        if len(roi) == 4:
            x, y, w, h = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
            if w > 0 and h > 0:
                return image[y:y + h, x:x + w]
        return image

    def unload(self):
        self._ocr = None
        if self._backend:
            self._backend.unload()
            self._backend = None
