"""Clear kernels compiled against old Warp headers before applying a header patch."""

import shutil
from importlib.util import find_spec
from pathlib import Path


def clear_warp_cache() -> None:
    """Clear the active Warp cache and fabrics-sim's immediate subcaches.

    Warp does not include native headers in its kernel cache keys. Refuse live
    users of this installation and cache links; deletion errors propagate so the
    caller leaves the headers unpatched and retries the clear on the next run.
    """
    package = Path(find_spec("warp").origin).resolve().parent
    library = str(package / "bin/warp.so")
    running = []
    for maps in Path("/proc").glob("[0-9]*/maps"):
        try:
            if library in maps.read_text():
                running.append(maps.parent.name)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue  # A process exited, or belongs to another user.
    if running:
        raise RuntimeError(f"Stop processes using Warp at {package} and retry: {running}")

    import warp

    warp.config.quiet = True
    warp.init()
    root = Path(warp.config.kernel_cache_dir)
    if root.is_symlink():
        raise RuntimeError(f"Warp cache root is a link: {root} -> {root.resolve()}")
    links = [entry for entry in root.iterdir() if entry.is_symlink() and entry.is_dir()]
    if links:
        raise RuntimeError(f"Warp cache holds links; clear their targets and remove them: {links}")
    subdirectories = [
        entry for entry in root.iterdir() if entry.is_dir() and not entry.name.startswith("wp_")
    ]
    for cache in [root, *sorted(subdirectories)]:
        for entry in cache.iterdir():
            if entry.name.startswith("wp_") and entry.is_dir():
                shutil.rmtree(entry)
        print(f"Cleared the Warp kernel cache {cache}.")


if __name__ == "__main__":
    clear_warp_cache()
