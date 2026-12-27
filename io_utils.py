"""
通用 IO 工具：原子写入（先写同目录临时文件，再 os.replace 原子替换），
避免定时任务运行中断时留下半截的状态 / 缓存文件。
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Union

import pandas as pd

PathLike = Union[str, Path]


def _tmp_path(path: Path) -> str:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    # mkstemp 默认 0600；沿用已有文件权限，新文件按常规 0644，保证其他进程/看板可读
    try:
        mode = os.stat(path).st_mode & 0o777
    except OSError:
        um = os.umask(0)
        os.umask(um)
        mode = 0o666 & ~um
    os.chmod(tmp, mode)
    return tmp


def atomic_write_text(path: PathLike, text: str, encoding: str = "utf-8") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        with open(tmp, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: PathLike, obj: Any, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent))


def atomic_write_csv(path: PathLike, df: pd.DataFrame, **kwargs: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs.setdefault("index", False)
    tmp = _tmp_path(path)
    try:
        df.to_csv(tmp, **kwargs)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
