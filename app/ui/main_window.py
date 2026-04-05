"""
app/ui/main_window.py
PySide6 메인 윈도우 — 차종 선택 + 파이프라인 제어
"""
from __future__ import annotations
import logging
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QStatusBar, QLabel,
    QPushButton, QMessageBox,
)
from PySide6.QtCore import QThread, Signal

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
from app.ui.pages.dl_page import DLPage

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
    def __init__(self, config: AppConfig, parent=None):
        super().__init__(parent)
        self.config = config

        # 차종 저장소
        self._vt_repo = VehicleTypeRepository()

        # 활성 차종 결정
        self._active_vt: VehicleType = self._resolve_active_vt()

        # 파이프라인 (Recipe는 VehicleType에서 생성)
        self.repository = InspectionRepository(config.database)
        self.sender     = SocketSender(config.socket)
        recipe          = self._active_vt.to_recipe()
        self.pipeline   = InspectionPipeline(
            recipe, self.repository, self.sender,
            active_vt_id=self._active_vt.id,
            id_camera_index=config.pipeline.id_camera_index,
            id_method=config.pipeline.id_method,
        )

        self._thread: PipelineThread | None = None
        self._emulator_dlg = None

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
        root = QVBoxLayout(central)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        root.addWidget(self._build_toolbar())

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)

        self.inspection_page = InspectionPage(self.pipeline)
        self.setup_page      = SetupPage(self._active_vt)
        self.history_page    = HistoryPage(self.repository)
        self.dl_page         = DLPage()
        self.dl_page.load_recipe(self._active_vt.to_recipe())

        self.tabs.addTab(self.inspection_page, "  검사  ")
        self.tabs.addTab(self.setup_page,      "  설정  ")
        self.tabs.addTab(self.history_page,    "  이력 조회  ")
        self.tabs.addTab(self.dl_page,         "  딥러닝  ")

        root.addWidget(self.tabs)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self._lbl_status = QLabel("대기 중")
        self._lbl_fps    = QLabel("")
        self._lbl_socket = QLabel("● 소켓 미연결")
        self.status_bar.addWidget(self._lbl_status)
        self.status_bar.addPermanentWidget(self._lbl_fps)
        self.status_bar.addPermanentWidget(self._lbl_socket)
        self._update_socket_status()

    def _build_toolbar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(48)
        bar.setObjectName("toolbar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 0, 12, 0)

        self.btn_start   = QPushButton("▶  검사 시작")
        self.btn_start.setFixedWidth(120)
        self.btn_stop    = QPushButton("■  정지")
        self.btn_stop.setFixedWidth(100)
        self.btn_stop.setEnabled(False)
        self.btn_trigger = QPushButton("▷  단일 검사")
        self.btn_trigger.setFixedWidth(110)

        self.btn_emulator = QPushButton("⚙  DIO 에뮬")
        self.btn_emulator.setFixedWidth(100)
        self.btn_emulator.setToolTip("DIO 접점 에뮬레이터 — 하드웨어 없이 채널 ON/OFF 시뮬레이션")
        self.btn_emulator.setEnabled(False)

        lay.addWidget(self.btn_start)
        lay.addWidget(self.btn_stop)
        lay.addWidget(self.btn_trigger)
        lay.addWidget(self.btn_emulator)
        lay.addSpacing(24)

        # 카메라 접속 상태 인디케이터
        lay.addWidget(QLabel("카메라:"))
        self._cam_indicators: list[QLabel] = []
        from app.camera.manager import CameraRepository
        for hw in CameraRepository.instance().all:
            dot = QLabel("●")
            dot.setToolTip(f"{hw.label} (CAM{hw.index})")
            dot.setStyleSheet("color: #888888; font-size: 18px;")
            lay.addWidget(dot)
            self._cam_indicators.append(dot)

        lay.addStretch()
        return bar

    # ─────────────────────────────────────────
    # 시그널 연결
    # ─────────────────────────────────────────
    def _connect_signals(self):
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_trigger.clicked.connect(self._on_trigger)
        self.btn_emulator.clicked.connect(self._on_open_emulator)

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
        self._reset_cam_indicators()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_trigger.setEnabled(True)
        self.btn_emulator.setEnabled(False)
        self._lbl_status.setText("정지")
        # DIO 라이브 상태 초기화
        if hasattr(self.setup_page, "_trigger_page"):
            self.setup_page._trigger_page.clear_live_states()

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
        self.dl_page.load_recipe(recipe)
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
        self.dl_page.load_recipe(recipe)
        # 어댑터 재로드 (설정이 바뀌었으므로)
        AdapterRegistry.instance().reload_vehicle_type(vt)

    # ─────────────────────────────────────────
    # VIN / 사양
    # ─────────────────────────────────────────
    def _on_vin_detected(self, vin: str):
        self._lbl_status.setText(f"VIN: {vin}")
        logger.info(f"차대번호 감지: {vin}")
        self.setup_page.select_by_vin(vin)

    def _on_specs_ready(self, specs: dict):
        logger.info(f"사양 로드: {specs}")

    # ─────────────────────────────────────────
    # 프레임 / 오류
    # ─────────────────────────────────────────
    def _on_frame_ready(self, frame: InspectionFrame):
        self.inspection_page.update_frame(frame)
        self._lbl_fps.setText(
            f"{frame.total_ms:.0f}ms/장  |  {frame.final_result.value}"
        )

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
