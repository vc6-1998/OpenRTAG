"""Offline pre-release credential/path scan. Prints locations, never matched values."""
import re
from pathlib import Path


def scan(root):
    patterns = [re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
                re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b"),
                re.compile(r"\b(?:ghp_|github_pat_)[A-Za-z0-9_]{15,}\b"),
                re.compile(r"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"),
                re.compile(r"/root/autodl-tmp/[A-Za-z0-9_.-]+/")]
    findings = []
    for path in root.rglob("*"):
        if not path.is_file() or any(p in {".git", "__pycache__"} for p in path.parts):
            continue
        if path.suffix == ".pyc":
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (UnicodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if any(pattern.search(line) for pattern in patterns):
                findings.append((str(path.relative_to(root)), number))
    return findings


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    findings = scan(root)
    for filename, number in findings:
        print(f"Potential credential or personal server path: {filename}:{number}")
    if findings:
        raise SystemExit(1)
    print("No credential-pattern or personal-server-path matches found.")
