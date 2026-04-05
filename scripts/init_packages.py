#!/usr/bin/env python3
"""scripts/init_packages.py — __init__.py 자동 생성"""
from pathlib import Path

dirs = [
    "app",
    "app/core",
    "app/camera",
    "app/inference",
    "app/measurement",
    "app/judgement",
    "app/socket",
    "app/database",
    "app/ui",
    "app/ui/pages",
    "app/ui/widgets",
    "app/ui/dialogs",
]

for d in dirs:
    init = Path(d) / "__init__.py"
    init.parent.mkdir(parents=True, exist_ok=True)
    if not init.exists():
        init.write_text("")
        print(f"생성: {init}")
    else:
        print(f"존재: {init}")

print("완료")
