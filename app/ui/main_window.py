"""
app/ui/main_window.py
PySide6 메인 윈도우 — 차종 선택 + 파이프라인 제어
"""
from __future__ import annotations
import logging
import threading
from pathlib import Path
from PySide6.QtWidgets import (
    QMainWindow, QWidget,
    QTabWidget, QStatusBar, QLabel,
    QMessageBox,
)
from PySide6.QtCore import QThread, Signal

from app.ui._ui_loader import load_ui

_UI_PATH = Path(__file__).parent / "main_window.ui"

from app.core.config import AppConfig
from app.core.vehicle_type import VehicleType, VehicleTypeRepository
from app.core.adapter_registry import AdapterRegistry
from app.core.pipeline import InspectionPipeline
from app.core.inspection_result import InspectionFrame
from app.database.repository import InspectionRepository
from app.socket.sender import SocketSender
from app.ui.pages.inspection_page import InspectionPage
from app.ui.pages.setup_page import SetupPage
from app.ui.pages.history_page import HistoryPage
from app.ui.pages.manual_inspect_page import ManualInspectPage

logger = logging.getLogger(__name__)


class PipelineThread(QThread):
    dio_state_changed = Signal(str, dict)   # DIO 실시간 접점 상태
    trigger_received  = Signal(str)         # 트리거 수신 → "검사 중" 표시용
    inspection_done   = Signal()            # inspect_once 완료 (결과 무관) → 대기 복귀

    def __init__(self, pipeline: InspectionPipeline, parent=None):
        super().__init__(parent)
        self.pipeline = pipeline
        self._running = False
        self._trigger_mgr = None

    def run(self):
        from app.core.trigger_manager import TriggerManager
        from app.core.trigger_manager import TriggerRepository
        from app.core.recipe import TriggerItem
        self._running = True

        # 트리거는 TriggerRepository에서 로드 (차종과 무관한 전역 설정)
        trigger_dicts = TriggerRepository.instance().all
        known = set(TriggerItem.__dataclass_fields__.keys())
        triggers = []
        for d in trigger_dicts:
            kw = {k: v for k, v in d.items() if k in known}
            if "dio_channel" in d and "dio_trigger_channels" not in d:
                kw["dio_trigger_channels"] = [d["dio_channel"]]
            try:
                triggers.append(TriggerItem(**kw))
            except Exception as e:
                logger.warning(f"트리거 로드 오류: {e}")
        self._trigger_mgr = TriggerManager(triggers)
        self._trigger_mgr.start()   # HW 워커가 있으면 시작, 없으면 no-op

        # 항상 트리거 대기 루프 — HW/SW 모두 이벤트가 들어올 때만 검사
        while self._running:
            ev = self._trigger_mgr.poll(timeout=0.1)
            # DIO 상태 업데이트 드레인 (non-blocking)
            while True:
                su = self._trigger_mgr.poll_state()
                if su is None:
                    break
                self.dio_state_changed.emit(su[0], su[1])
            if ev is None or ev.trigger_type == "__stop__":
                continue
            cam_filter = ev.camera_indices if ev.camera_indices else None
            logger.info(
                f"▶ 트리거 수신: [{ev.trigger_id}]  type={ev.trigger_type}"
                f"  카메라={cam_filter or '전체'}"
            )
            self.trigger_received.emit(ev.trigger_type)
            try:
                self.pipeline.inspect_once(camera_filter=cam_filter, meta=ev.meta)
            except Exception as e:
                logger.error(f"inspect_once 예외: {e}", exc_info=True)
            finally:
                self.inspection_done.emit()

        self._trigger_mgr.stop()

    def software_trigger(self):
        """메인 윈도우에서 '단일 검사' 버튼 클릭 시 호출."""
        if self._trigger_mgr:
            self._trigger_mgr.software_trigger()

    def stop(self):
        self._running = False
        if self._trigger_mgr:
            self._trigger_mgr.stop()
        self.wait(3000)


class MainWindow(QMainWindow):
    def __init__(self, config: AppConfig, mes_launcher=None, parent=None):
        super().__init__(parent)
        self.config = config
        self.mes_launcher = mes_launcher

        # 차종 저장소
        self._vt_repo = VehicleTypeRepository()

        # 활성 차종 결정
        self._active_vt: VehicleType = self._resolve_active_vt()

        # 파이프라인 (Recipe는 VehicleType에서 생성)
        self.repository = InspectionRepository(config.database)
        self.sender     = SocketSender(config.socket)
        recipe          = self._active_vt.to_recipe()
        # 저장소에 판정(저장 경로/파일명) 설정 주입
        self.repository.configure_save(recipe.judgement)
        self.pipeline   = InspectionPipeline(
            recipe, self.repository, self.sender,
            active_vt_id=self._active_vt.id,
            id_camera_index=config.pipeline.id_camera_index,
            id_method=config.pipeline.id_method,
        )

        self._thread: PipelineThread | None = None
        self._emulator_dlg = None

        # 서열 매니저와 주고받기 위한 현재 차량 커밋 캐시
        # _mes_lock: on_mes_message(비UI 스레드) ↔ _on_frame_ready(UI 스레드) 보호
        self._mes_lock = threading.Lock()
        self._current_commit: str = ""
        self._current_specs: dict = {}

        self._build_ui()
        self._connect_signals()

        # 어댑터 백그라운드 로드 시작
        self._start_adapter_loading()

    # ─────────────────────────────────────────
    # 초기화 헬퍼
    # ─────────────────────────────────────────
    def _resolve_active_vt(self) -> VehicleType:
        """config.active_recipe(이전 레시피명) 또는 첫 번째 차종 반환."""
        vts = self._vt_repo.all
        if not vts:
            return VehicleType(id="default", name="기본 차종")
        # config.active_recipe 가 차종 ID와 일치하면 사용
        candidate = self._vt_repo.get(self.config.active_recipe)
        return candidate if candidate else vts[0]

    def _start_adapter_loading(self):
        reg = AdapterRegistry.instance()
        reg.load_progress.connect(self._on_adapter_progress)
        reg.load_complete.connect(self._on_adapter_ready)

        # 시작 다이얼로그에서 이미 활성 차종을 로드했으면 바로 준비 상태로
        if reg.is_loaded(self._active_vt.id):
            self._lbl_status.setText("대기 중")
            self._on_adapter_ready()
            return

        # 검사 시작 버튼 비활성 (로드 완료 전)
        self.btn_start.setEnabled(False)
        self.btn_trigger.setEnabled(False)
        self._lbl_status.setText("모델 로딩 중…")
        reg.load_all_async(self._vt_repo.all)

    # ─────────────────────────────────────────
    # UI 구성
    # ─────────────────────────────────────────
    def _build_ui(self):
        self.setWindowTitle("Vision Inspector")
        self.setMinimumSize(1400, 900)

        central = QWidget()
        self.setCentralWidget(central)
        load_ui(central, _UI_PATH, attr_target=self)

        # 카메라 인디케이터 도트 (동적)
        self._cam_indicators: list[QLabel] = []
        from app.camera.manager import CameraRepository
        for hw in CameraRepository.instance().all:
            dot = QLabel("●")
            dot.setToolTip(f"{hw.label} (CAM{hw.index})")
            dot.setStyleSheet("color: #888888; font-size: 18px;")
            self._cam_container.layout().addWidget(dot)
            self._cam_indicators.append(dot)

        # 페이지 생성 및 탭 추가
        self.inspection_page = InspectionPage(self.pipeline)
        self.setup_page      = SetupPage(self._active_vt)
        self.history_page    = HistoryPage(self.repository)
        _initial_recipe = self._active_vt.to_recipe()
        self.history_page.set_judgement(_initial_recipe.judgement)
        self.manual_inspect_page = ManualInspectPage()
        self.manual_inspect_page.load_recipe(_initial_recipe)
        self.setup_page.attach_manual_panel(self.manual_inspect_page)

        self.tabs.addTab(self.inspection_page,      "  검사  ")
        self.tabs.addTab(self.setup_page,           "  설정  ")
        self.tabs.addTab(self.history_page,         "  이력 조회  ")

        # 상태바 (Python 유지)
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self._lbl_status = QLabel("대기 중")
        self._lbl_fps    = QLabel("")
        self._lbl_socket = QLabel("● 소켓 미연결")
        self.status_bar.addWidget(self._lbl_status)
        self.status_bar.addPermanentWidget(self._lbl_fps)
        self.status_bar.addPermanentWidget(self._lbl_socket)
        self._update_socket_status()

    # ─────────────────────────────────────────
    # 시그널 연결
    # ─────────────────────────────────────────
    def _connect_signals(self):
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_trigger.clicked.connect(self._on_trigger)
        self.btn_emulator.clicked.connect(self._on_open_emulator)
        self.btn_mes_monitor.clicked.connect(self._on_show_mes_window)
        self.btn_auto_test.clicked.connect(self._on_open_auto_test)
        self.btn_collect.toggled.connect(self._on_toggle_collect)

        self.pipeline.frame_ready.connect(self._on_frame_ready)
        self.pipeline.error.connect(self._on_error)
        self.pipeline.status_changed.connect(self._lbl_status.setText)

        # SetupPage 저장 → 파이프라인 반영
        self.setup_page.vehicle_type_saved.connect(self._on_vt_saved)

        # 설정 탭 > 차종 패널에서 차종 전환 요청
        self.setup_page.vehicle_type_switch_requested.connect(
            self._on_vt_switch_requested
        )

        from app.core.vehicle_type import VehicleContext
        VehicleContext.instance().vin_detected.connect(self._on_vin_detected)
        VehicleContext.instance().specs_ready.connect(self._on_specs_ready)

    # ─────────────────────────────────────────
    # AdapterRegistry 콜백
    # ─────────────────────────────────────────
    def _on_adapter_progress(self, cur: int, total: int, msg: str):
        self._lbl_status.setText(f"[{cur}/{total}] {msg}")

    def _on_adapter_ready(self):
        self._lbl_status.setText("준비 완료")
        self.btn_start.setEnabled(True)
        self.btn_trigger.setEnabled(True)

    # ─────────────────────────────────────────
    # 검사 제어
    # ─────────────────────────────────────────
    def _on_start(self):
        if not self.pipeline.initialize():
            return
        self._update_cam_indicators()
        self._thread = PipelineThread(self.pipeline)
        self._thread.dio_state_changed.connect(self._on_dio_state_changed)
        self._thread.trigger_received.connect(self._on_trigger_received)
        self._thread.inspection_done.connect(self._on_inspection_done)
        self._thread.start()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_trigger.setEnabled(True)   # 트리거 대기 중에도 수동 발사 가능
        self.btn_emulator.setEnabled(True)
        self._lbl_status.setText("⏳ 트리거 대기 중")

    def _on_stop(self):
        if self._thread:
            self._thread.stop()
            self._thread = None
        self.pipeline.shutdown()
        # 검사중지 — 서열 매니저 메모리 상태 초기화
        if self.mes_launcher:
            try:
                self.mes_launcher.reset_sequence_state()
            except Exception as e:
                logger.warning(f"서열 상태 초기화 실패: {e}")
        with self._mes_lock:
            self._current_commit = ""
            self._current_specs = {}
        from app.core.vehicle_type import VehicleContext
        VehicleContext.instance().set_fallback_commit("")
        self._reset_cam_indicators()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_trigger.setEnabled(True)
        self.btn_emulator.setEnabled(False)
        self._lbl_status.setText("정지")
        # DIO 라이브 상태 초기화
        if hasattr(self.setup_page, "_trigger_page"):
            self.setup_page._trigger_page.clear_live_states()

    def _on_toggle_collect(self, checked: bool):
        """크롭 수집 모드 ON/OFF — 파이프라인 플래그만 변경."""
        self.pipeline.collect_crops = bool(checked)
        self._lbl_status.setText(
            "📦 크롭 수집 ON" if checked else "크롭 수집 OFF"
        )

    def _on_open_auto_test(self):
        """자동검사 테스트 팝업 열기 (비모달)."""
        from app.ui.dialogs.auto_test_dialog import AutoTestDialog
        if getattr(self, "_auto_test_dlg", None) is None:
            self._auto_test_dlg = AutoTestDialog(self, parent=self)
            self._auto_test_dlg.finished.connect(
                lambda: setattr(self, "_auto_test_dlg", None)
            )
        self._auto_test_dlg.show()
        self._auto_test_dlg.raise_()
        self._auto_test_dlg.activateWindow()

    def _on_show_mes_window(self):
        if self.mes_launcher:
            self.mes_launcher.show_window()

    def _on_open_emulator(self):
        """DIO 접점 에뮬레이터 다이얼로그 열기."""
        if not self._thread or not self._thread._trigger_mgr:
            return
        from app.ui.dialogs.dio_emulator_dialog import DioEmulatorDialog
        trigger_page = getattr(self.setup_page, "_trigger_page", None)
        self._emulator_dlg = DioEmulatorDialog(
            self._thread._trigger_mgr,
            trigger_page=trigger_page,
            parent=self,
        )
        self._emulator_dlg.finished.connect(lambda: setattr(self, "_emulator_dlg", None))
        self._emulator_dlg.show()

    def _on_trigger_received(self, trigger_type: str):
        self._lbl_status.setText("🔴 검사 중...")

    def _on_inspection_done(self):
        """inspect_once 완료 — frame_ready 유무와 무관하게 항상 대기 상태로 복귀."""
        if self._thread and self._thread.isRunning():
            self._lbl_status.setText("⏳ 트리거 대기 중")

    def _on_dio_state_changed(self, trigger_id: str, states: dict):
        """PipelineThread가 DIO 채널 상태를 보고할 때 TriggerPage와 에뮬레이터에 전달."""
        if hasattr(self.setup_page, "_trigger_page"):
            self.setup_page._trigger_page.update_live_states(trigger_id, states)
        if self._emulator_dlg is not None:
            self._emulator_dlg.sync_hardware_states(trigger_id, states)

    def _on_trigger(self):
        if self._thread and self._thread.isRunning():
            # 검사 스레드가 살아 있으면 소프트웨어 트리거 큐에 삽입
            self._thread.software_trigger()
        else:
            # 스레드 미실행 시: 카메라 초기화 후 단발 검사
            if not hasattr(self.pipeline, '_cam_manager') \
                    or self.pipeline._cam_manager is None:
                self.pipeline.initialize()
                self._update_cam_indicators()
            self.pipeline.inspect_once()

    # ─────────────────────────────────────────
    # 차종 변경
    # ─────────────────────────────────────────
    def _on_vt_switch_requested(self, vt_id: str):
        """SetupPage > 차종 탭에서 '이 차종으로 검사' 버튼 클릭 시."""
        vt = self._vt_repo.get(vt_id)
        if vt:
            self._switch_vehicle_type(vt)

    def _switch_vehicle_type(self, vt: VehicleType):
        if vt.id == self._active_vt.id:
            return
        self._active_vt = vt
        self.config.active_recipe = vt.id   # id로 저장 (호환)
        self.config.save()

        recipe = vt.to_recipe()
        self.setup_page.load_vehicle_type(vt)
        self.manual_inspect_page.load_recipe(recipe)
        self.history_page.set_judgement(recipe.judgement)
        self.inspection_page.reload_cameras(recipe.cameras)

        if self._thread and self._thread.isRunning():
            self._on_stop()
            self.pipeline.reload_recipe(recipe, vt_id=vt.id)
            self._on_start()
        else:
            self.pipeline.recipe = recipe
            self.pipeline.active_vt_id = vt.id

    def _on_vt_saved(self, vt: VehicleType):
        """SetupPage 저장 후 호출 — 파이프라인·레지스트리 갱신."""
        self._vt_repo.update(vt)
        self._active_vt = vt
        recipe = vt.to_recipe()
        self.pipeline.recipe = recipe
        self.pipeline.active_vt_id = vt.id
        self.inspection_page.reload_cameras(recipe.cameras)
        self.manual_inspect_page.load_recipe(recipe)
        self.history_page.set_judgement(recipe.judgement)
        # 실행 중 파이프라인이라면 저장소에도 반영
        try:
            self.repository.configure_save(recipe.judgement)
        except Exception:
            pass
        # 어댑터 재로드 (설정이 바뀌었으므로)
        AdapterRegistry.instance().reload_vehicle_type(vt)

    # ─────────────────────────────────────────
    # VIN / 사양
    # ─────────────────────────────────────────
    def _on_vin_detected(self, vin: str):
        self._lbl_status.setText(f"VIN: {vin}")
        logger.info(f"차대번호 감지: {vin}")
        self.setup_page.select_by_vin(vin)
        if not self.mes_launcher:
            return
        # 4자리 숫자면 커밋으로 조회 (OCR 실패 시 fallback_commit 포함),
        # 아니면 차대번호로 조회. CSV 미히트 시 window.py 가 MES에 VS09 요청.
        try:
            if vin.isdigit() and len(vin) == 4:
                self.mes_launcher.lookup_sequence(commit=vin)
            else:
                self.mes_launcher.lookup_sequence(body_number=vin)
        except Exception as e:
            logger.warning(f"서열 조회 실패: {e}")

    def _on_specs_ready(self, specs: dict):
        pass

    # ─────────────────────────────────────────
    # 프레임 / 오류
    # ─────────────────────────────────────────
    def _on_frame_ready(self, frame: InspectionFrame):
        self.inspection_page.update_frame(frame)
        self._lbl_fps.setText(
            f"{frame.total_ms:.0f}ms/장  |  {frame.final_result.value}"
        )
        # 결과 표출 + 전송
        status = "OK" if frame.final_result.value == "OK" else "NG"
        with self._mes_lock:
            current_commit = self._current_commit
            current_specs  = dict(self._current_specs)
        body_number = str(current_specs.get("body_number", "")) if current_specs else ""
        vision_code = getattr(self.config.mes, "vision_code", "V01") if self.mes_launcher else "V01"

        if self.mes_launcher:
            # VS03 판정결과 전송
            try:
                from datetime import datetime as _dt
                ts = _dt.now().strftime("%Y%m%d%H%M%S")
                self.mes_launcher.send_vs03(
                    body_number=body_number,
                    judgement=status,
                    vision_code=vision_code,
                    timestamp=ts,
                )
                logger.info(f"판정 전송: {body_number}  {status}")
            except Exception as e:
                logger.warning(f"VS03 전송 실패: {e}")

            # VS15 검사 이미지 전송 (첫 카메라 결과 이미지)
            try:
                import cv2 as _cv2
                img_bytes = b""
                if frame.camera_frames:
                    ri = frame.camera_frames[0].result_image
                    if ri is not None:
                        ok, buf = _cv2.imencode(".jpg", ri)
                        if ok:
                            img_bytes = bytes(buf)
                if img_bytes:
                    fname = f"{body_number or 'UNKNOWN'}_{status}.jpg"
                    self.mes_launcher.send_vs15(
                        filename=fname,
                        vision_code=vision_code,
                        item_code="01",
                        ok_ng=status,
                        body_number=body_number,
                        image_data=img_bytes,
                    )
            except Exception as e:
                logger.warning(f"VS15 전송 실패: {e}")

            # 검사 완료 반영 (서열 CSV에 상태/타임스탬프 갱신)
            if current_commit:
                try:
                    self.mes_launcher.mark_inspected(current_commit, status)
                except Exception as e:
                    logger.warning(f"검사완료 반영 실패: {e}")
                try:
                    nc = f"{int(current_commit) + 1:04d}"
                    from app.core.vehicle_type import VehicleContext
                    VehicleContext.instance().set_fallback_commit(nc)
                except (ValueError, TypeError):
                    pass

    # ─────────────────────────────────────────
    # MES 프로세스 ↔ 메인 IPC 수신
    # ─────────────────────────────────────────
    def on_mes_message(self, data: dict):
        """MesLauncher → MainWindow: 별도 스레드에서 호출될 수 있으므로
        상태만 변경하고 UI 직접 조작은 하지 않는다."""
        t = data.get("type", "")
        if t == "VS08":
            # 새 차량 정보 수신 → 커밋 캐시 및 차종 사양 주입
            row = data.get("row") or data
            commit = str(row.get("commit", "")).strip()
            specs = {
                "body_number": row.get("body_number", ""),
                "commit":      commit,
                "options":     row.get("options", ""),
                "int_color":   row.get("int_color", ""),
                "ext_color":   row.get("ext_color", ""),
                "p_codes":     row.get("p_codes", []),
                "q_codes":     row.get("q_codes", []),
            }
            with self._mes_lock:
                if commit:
                    self._current_commit = commit
                self._current_specs = specs
            from app.core.vehicle_type import VehicleContext
            VehicleContext.instance().set_specs(specs)

        elif t == "SEQ_LOOKUP_RESULT":
            if data.get("found"):
                row = data.get("row", {})
                commit = str(row.get("commit", "")).strip()
                with self._mes_lock:
                    if commit:
                        self._current_commit = commit
                    self._current_specs = row
                from app.core.vehicle_type import VehicleContext
                VehicleContext.instance().set_specs(row)
            else:
                # CSV에 없으면 MES에 현재차 요청 (body→commit 모르면 스킵)
                q = data.get("query", {})
                commit = q.get("commit", "")
                if commit and self.mes_launcher:
                    self.mes_launcher.request_vs09(commit, "0")

        elif t == "CLEAR":
            pass

    def _on_error(self, msg: str):
        self._lbl_status.setText(f"오류: {msg}")
        logger.error(f"파이프라인 오류: {msg}")

    # ─────────────────────────────────────────
    # 카메라 인디케이터 헬퍼
    # ─────────────────────────────────────────
    def _update_cam_indicators(self):
        """파이프라인 초기화 후 카메라 연결 상태를 인디케이터에 반영."""
        cam_mgr = getattr(self.pipeline, "_cam_manager", None)
        if cam_mgr is None:
            return
        states = cam_mgr.connection_status()
        for i, dot in enumerate(self._cam_indicators):
            if i >= len(states):
                dot.setStyleSheet("color: #888888; font-size: 18px;")
            elif states[i]:
                # 실 카메라 연결됨 — 초록
                dot.setStyleSheet("color: #00cc44; font-size: 18px;")
                dot.setToolTip(dot.toolTip().split(" —")[0] + " — 연결됨")
            else:
                # 더미 이미지 — 노랑
                dot.setStyleSheet("color: #ddaa00; font-size: 18px;")
                dot.setToolTip(dot.toolTip().split(" —")[0] + " — 더미")

    def _reset_cam_indicators(self):
        for dot in self._cam_indicators:
            dot.setStyleSheet("color: #888888; font-size: 18px;")

    def _update_socket_status(self):
        if self.config.socket.enabled:
            addr = f"{self.config.socket.host}:{self.config.socket.port}"
            self._lbl_socket.setText(f"● {addr}")
        else:
            self._lbl_socket.setText("소켓 비활성")

    def closeEvent(self, event):
        self._on_stop()
        self.sender.close()
        AdapterRegistry.instance().unload_all()
        event.accept()
