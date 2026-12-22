"""Finding files for the app. A browser page can't see where a file lives on disk, so the app lists
folders itself, and looks up a dropped file by its name and size."""

from __future__ import annotations

import os
import string
import subprocess
import sys
from pathlib import Path

VIDEO_EXT = {".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm", ".ts", ".m2ts", ".wmv", ".mpg"}


def places() -> list[dict]:
    """Shortcuts: the folders films usually live in, then drives."""
    home = Path.home()
    out = [{"name": "Home", "path": str(home)}]
    for name in ("Movies", "Videos", "Downloads", "Desktop", "Documents"):
        if (home / name).is_dir():
            out.append({"name": name, "path": str(home / name)})
    if os.name == "nt":
        drives = [Path(f"{c}:\\") for c in string.ascii_uppercase]
        out += [{"name": str(d), "path": str(d)} for d in drives if d.exists()]
    else:
        for root in (Path("/Volumes"), Path("/media") / home.name, Path("/run/media") / home.name,
                     Path("/mnt")):
            try:
                out += [{"name": d.name, "path": str(d)} for d in sorted(root.iterdir())
                        if d.is_dir()]
            except OSError:
                continue
    return out


def listing(path: str | None, exts: set[str]) -> dict:
    """Folders, and files with one of `exts`, in a folder."""
    if path:
        folder = Path(path).expanduser()
    else:
        folder = next((Path.home() / n for n in ("Movies", "Videos", "Downloads")
                       if (Path.home() / n).is_dir()), Path.home())
    folder = folder.resolve()
    if folder.is_file():
        folder = folder.parent
    if not folder.is_dir():
        raise FileNotFoundError(f"There is no folder {folder}")
    dirs, files = [], []
    for e in os.scandir(folder):
        if e.name.startswith((".", "$")):
            continue
        try:
            if e.is_dir():
                dirs.append({"name": e.name, "path": e.path})
            elif Path(e.name).suffix.lower() in exts:
                files.append({"name": e.name, "path": e.path, "size": e.stat().st_size})
        except OSError:
            continue
    key = lambda d: d["name"].casefold()  # noqa: E731
    parent = str(folder.parent) if folder.parent != folder else None
    return {"path": str(folder), "parent": parent, "dirs": sorted(dirs, key=key),
            "files": sorted(files, key=key), "places": places()}


def locate(name: str, size: int, extra: list[Path], limit: int = 20_000) -> Path | None:
    """Where a dropped file lives: same name and size in one of the usual folders."""
    name = Path(name.replace("\\", "/")).name
    home = Path.home()
    roots = [*extra, *(home / n for n in ("Movies", "Videos", "Downloads", "Desktop"))]
    seen: set[Path] = set()
    checked = 0
    for root in roots:
        if root in seen or not root.is_dir():
            continue
        seen.add(root)
        for folder, dirs, names in os.walk(root):
            depth = len(Path(folder).relative_to(root).parts)
            dirs[:] = [] if depth >= 3 else [d for d in dirs if not d.startswith(".")]
            checked += len(names) + 1
            if name in names:
                p = Path(folder) / name
                try:
                    if p.stat().st_size == size:
                        return p
                except OSError:
                    pass
            if checked > limit:
                return None
    return None


def reveal(path: Path) -> None:
    """Show a file in Explorer, Finder or the Linux file manager."""
    if sys.platform == "win32":
        # explorer needs /select, and the quoted path as one argument, which list form breaks.
        subprocess.Popen(f'explorer /select,"{path}"')
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
