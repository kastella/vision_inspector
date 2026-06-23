"""Qt Designer .ui 파일을 런타임에 로드하는 헬퍼 (PySide6)."""
from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QDir, QIODevice, QObject
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QVBoxLayout, QWidget

# Qt5 .ui 파일의 <item stretch="N"> 속성을 Qt6 파서가 거부 → 로드 전 제거
_STRETCH_ATTR = re.compile(rb'\s+stretch="\d+"')


def load_ui(
    owner: QWidget,
    ui_path: Path | str,
    custom_widgets: list | None = None,
    attr_target: object | None = None,
) -> QWidget:
    """ui_path 파일을 로드해 owner에 임베드한다.

    이름이 있는 자식 위젯은 모두 attr_target(기본값: owner)의 속성으로 바인딩되므로
    ``self._some_widget`` 형태의 기존 접근 코드를 수정 없이 그대로 사용할 수 있다.

    Args:
        owner: 폼을 담을 부모 위젯 (레이아웃이 설정됨).
        ui_path: .ui 파일의 절대 경로.
        custom_widgets: QUiLoader에 등록할 커스텀 QWidget 서브클래스 목록.
            promoted 위젯이 올바르게 인스턴스화되도록 필요 시 전달한다.
        attr_target: 위젯 속성을 바인딩할 대상 객체.
            owner가 임시 컨테이너(예: QMainWindow 중앙 위젯)일 때
            self를 전달하면 호출자 자신에 바인딩된다.

    Returns:
        QUiLoader가 생성한 최상위 폼 위젯.
    """
    ui_path = Path(ui_path)
    if not ui_path.exists():
        raise FileNotFoundError(f"Cannot open UI file: {ui_path}")

    loader = QUiLoader()
    loader.setWorkingDirectory(QDir(str(ui_path.parent)))
    if custom_widgets:
        for cls in custom_widgets:
            loader.registerCustomWidget(cls)

    # stretch 속성 제거 후 raw를 별도 변수에 보관 (GC 수거 방지)
    raw = QByteArray(_STRETCH_ATTR.sub(b'', ui_path.read_bytes()))
    buf = QBuffer(raw)
    buf.open(QIODevice.OpenModeFlag.ReadOnly)
    # PySide6 버그: 커스텀 서브클래스를 parent로 넘기면 load 실패 → parent 없이 로드
    form = loader.load(buf)
    buf.close()

    if form is None:
        raise RuntimeError(
            f"QUiLoader failed for: {ui_path}\n{loader.errorString()}"
        )

    # 여백 없이 owner에 폼 임베드
    layout = QVBoxLayout(owner)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    layout.addWidget(form)

    # 이름 있는 자식 위젯을 대상 객체에 속성으로 바인딩
    target = attr_target if attr_target is not None else owner
    for child in form.findChildren(QObject):
        name = child.objectName()
        if name and not name.startswith("qt_"):
            setattr(target, name, child)

    return form
