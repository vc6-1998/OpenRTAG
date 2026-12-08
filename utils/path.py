import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = REPO_ROOT / "datasets"
DEFAULT_LOG_ROOT = REPO_ROOT / "log"
DEFAULT_CONFIG_ROOT = REPO_ROOT / "config"
DEFAULT_PDF_ROOT = REPO_ROOT / "pdf"


def resolve_repo_path(path, base=None):
    if path is None:
        return None
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    anchor = REPO_ROOT if base is None else Path(base).expanduser()
    return (anchor / candidate).resolve()


def resolve_data_root(data_root=None):
    if data_root is None:
        return DEFAULT_DATA_ROOT
    return resolve_repo_path(data_root)


def resolve_log_path(path=None):
    if path is None:
        return DEFAULT_LOG_ROOT
    return resolve_repo_path(path)


@contextmanager
def atomic_output(path, mode, *, encoding=None):
    """Publish an output file after its complete contents have been written."""
    path = Path(path)
    output = NamedTemporaryFile(
        mode=mode, encoding=encoding, dir=path.parent, suffix=".tmp", delete=False
    )
    temp_path = Path(output.name)
    try:
        with output:
            yield output
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
