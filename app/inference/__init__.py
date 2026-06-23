"""app/inference — 추론 엔진 패키지"""
from __future__ import annotations
import contextlib
import os


@contextlib.contextmanager
def silence_fd():
    """C++ 확장이 fd에 직접 쓰는 verbose 출력을 억제한다.

    PaddlePaddle · ONNX Runtime 등은 Python sys.stdout 우회해 fd 1·2에 직접
    write()하므로 os.dup2로 리다이렉트해야 완전히 막을 수 있다.
    """
    null_fd = os.open(os.devnull, os.O_WRONLY)
    saved_out, saved_err = os.dup(1), os.dup(2)
    try:
        os.dup2(null_fd, 1)
        os.dup2(null_fd, 2)
        yield
    finally:
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        for fd in (null_fd, saved_out, saved_err):
            os.close(fd)
