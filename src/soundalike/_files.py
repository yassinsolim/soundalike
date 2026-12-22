"""Crash-safe file writes shared by the token, feature and spectrogram caches."""

from __future__ import annotations

import os
import secrets
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator, Union


@contextmanager
def atomic_write(path: Union[str, Path], mode: int = 0o666) -> Iterator[BinaryIO]:
    """Write ``path`` through a sibling temp file that replaces it on success.

    An interrupted or failed write leaves any existing file untouched and no temp
    file behind. ``mode`` is subject to the umask; pass 0o600 for secrets.
    """
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    descriptor = os.open(temporary, flags, mode)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            yield handle
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
