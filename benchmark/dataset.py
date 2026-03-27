from __future__ import annotations

from typing import List

from datasets import load_dataset


def load_pg19_text(
    dataset_name: str = "emozilla/pg19-test",
    split: str = "test",
    text_column: str = "text",
    min_chars: int = 20000,
) -> str:
    """
    Load one sufficiently long document from PG-19-style dataset.
    Uses streaming so it does not download the entire dataset into memory.
    """
    ds = load_dataset(dataset_name, split=split, streaming=True)

    for sample in ds:
        text = sample[text_column]
        if text and len(text) >= min_chars:
            return text

    raise RuntimeError("Could not find a sufficiently long text sample in dataset.")


def chunk_list(xs: List[int], chunk_size: int) -> List[List[int]]:
    return [xs[i : i + chunk_size] for i in range(0, len(xs), chunk_size)]