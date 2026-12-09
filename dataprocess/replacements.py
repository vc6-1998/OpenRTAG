"""Read and write replacement dictionaries as data."""

import ast
from pathlib import Path

from utils.path import atomic_output


def load_replacements(path):
    path = Path(path)
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    for statement in reversed(tree.body):
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "domain_specific_replacements"
            for target in statement.targets
        ):
            replacements = ast.literal_eval(statement.value)
            if isinstance(replacements, dict) and all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in replacements.items()
            ):
                return replacements
            break
    raise ValueError(f"{path}: expected a literal domain_specific_replacements dictionary")


def save_replacements(path, replacements):
    path = Path(path)
    with atomic_output(path, "w", encoding="utf-8") as stream:
        stream.write("domain_specific_replacements = {\n")
        for key, value in replacements.items():
            stream.write(f"    {key!r}: {value!r},\n")
        stream.write("}\n")
