#!/usr/bin/env python3
"""
scripts/build.py
Nuitka 빌드 스크립트
  Mac  → python scripts/build.py --platform mac
  Win  → python scripts/build.py --platform win
  또는 GitHub Actions 에서 자동 실행
"""
import sys
import subprocess
import platform
import argparse
from pathlib import Path

APP_NAME = "VisionInspector"
ENTRY   = "main.py"
ICON_MAC = "resources/icon.icns"
ICON_WIN = "resources/icon.ico"


def build(target: str):
    is_win = (target == "win") or (platform.system() == "Windows" and target == "auto")
    icon = ICON_WIN if is_win else ICON_MAC

    cmd = [
        sys.executable, "-m", "nuitka",
        "--standalone",
        "--onefile",
        f"--output-filename={APP_NAME}",
        "--enable-plugin=pyside6",
        "--include-data-dir=configs=configs",
        "--include-data-dir=models=models",
        "--include-data-dir=vehicle_db=vehicle_db",
        "--include-package=paddleocr",
        "--include-package=onnxruntime",
        "--follow-imports",
        f"--output-dir=dist/{target}",
    ]

    if Path(icon).exists():
        cmd.append(f"--windows-icon-from-ico={icon}" if is_win
                   else f"--macos-app-icon={icon}")

    if is_win:
        cmd += [
            "--windows-disable-console",   # GUI 앱: 콘솔 창 숨김
        ]
    else:
        cmd += [
            "--macos-create-app-bundle",
            f"--macos-app-name={APP_NAME}",
        ]

    cmd.append(ENTRY)

    print(f"빌드 시작 → dist/{target}/")
    print(" ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode == 0:
        print(f"\n✓ 빌드 완료: dist/{target}/{APP_NAME}")
    else:
        print("\n✗ 빌드 실패")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--platform", choices=["win", "mac", "auto"], default="auto"
    )
    args = parser.parse_args()
    build(args.platform)
