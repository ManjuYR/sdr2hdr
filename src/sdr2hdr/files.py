"""Write complete local samples, checkpoints and exports before publishing them."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

FileState = tuple[int, int, int, int, int]


def file_state(path: Path, *, follow_symlinks: bool = False) -> FileState | None:
    try:
        stat = path.stat() if follow_symlinks else path.lstat()
    except FileNotFoundError:
        return None
    # Opening the result in a player can change its access time.
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def paths_overlap(first: Path, second: Path) -> bool:
    if first.resolve() == second.resolve():
        return True
    return first.exists() and second.exists() and first.samefile(second)


def publish_new(staged: Path, destination: Path) -> None:
    # On POSIX rename can silently overwrite a new arrival. The temporary
    # file lives on the same volume and its owner cleans up the extra link.
    if os.name == "nt":
        staged.rename(destination)
    else:
        os.link(staged, destination)


def publish_file(staged: Path, destination: Path, original: FileState | None) -> None:
    if file_state(destination) != original:
        raise RuntimeError(f"Output changed during conversion, refusing to overwrite it: {destination}")
    if original is None:
        publish_new(staged, destination)
    else:
        staged.replace(destination)


@contextmanager
def staged_file(destination: Path) -> Iterator[Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    original = file_state(destination)
    if destination.is_symlink() or (original and not destination.is_file()):
        raise ValueError(f"Expected a regular output file: {destination}")
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".sdr2hdr-", suffix=destination.suffix,
                                     delete=False) as handle:
        staged = Path(handle.name)
    try:
        yield staged
        if not staged.stat().st_size:
            raise RuntimeError(f"Empty output for {destination}")
        publish_file(staged, destination, original)
    finally:
        staged.unlink(missing_ok=True)
