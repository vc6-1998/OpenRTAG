"""Prepare node texts for optional hosted replacement-dictionary generation."""

import argparse

from dataprocess.raw_text import load_raw_texts
from utils.path import DEFAULT_DATA_ROOT, atomic_output


def split_dataset(dataset, encoding, token_budget=50_000):
    raw_dir = DEFAULT_DATA_ROOT / dataset / "raw"
    texts = load_raw_texts(raw_dir, allow_pickle=True)
    if len(texts) == 0:
        raise ValueError(f"{raw_dir}: expected at least one node text")

    output_dir = raw_dir / "split_text"
    if any(output_dir.glob("text_*.txt")):
        raise FileExistsError(f"{output_dir}: move the existing batches before preparing a new set")
    output_dir.mkdir(parents=True, exist_ok=True)

    batch = []
    tokens = 0
    index = 0

    for text in texts:
        count = len(encoding.encode(text, disallowed_special=()))
        if batch and tokens + count > token_budget:
            with atomic_output(output_dir / f"text_{index}.txt", "w", encoding="utf-8") as stream:
                stream.write("\n".join(batch) + "\n")
            index += 1
            batch = []
            tokens = 0
        batch.append(text)
        tokens += count

    with atomic_output(output_dir / f"text_{index}.txt", "w", encoding="utf-8") as stream:
        stream.write("\n".join(batch) + "\n")
    print(f"{dataset}: wrote {index + 1} text batches to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True, help="Dataset IDs to prepare")
    args = parser.parse_args()

    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    for dataset in args.datasets:
        split_dataset(dataset, encoding)


if __name__ == "__main__":
    main()
