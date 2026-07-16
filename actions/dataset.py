from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from actions.tokenizer import TokenizedAction


TOKEN_FIELDS = ("type_id", "x0", "x1", "y0", "y1", "z0", "z1", "material", "orientation_id")


@dataclass(frozen=True)
class TokenTrajectory:
    sample_id: str
    shape: tuple[int, int, int]
    tokens: np.ndarray
    source_action_path: str


def token_to_vector(token: TokenizedAction) -> list[int]:
    payload = token.to_json()
    return [int(payload[field]) for field in TOKEN_FIELDS]


def vector_to_token(vector: np.ndarray) -> TokenizedAction:
    return TokenizedAction.from_json({field: int(vector[idx]) for idx, field in enumerate(TOKEN_FIELDS)})


def load_token_jsonl(path: Path, limit: int = 0) -> list[TokenTrajectory]:
    rows: list[TokenTrajectory] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            payload = json.loads(line)
            tokens = [TokenizedAction.from_json(item) for item in payload["tokens"]]
            rows.append(
                TokenTrajectory(
                    sample_id=str(payload["sample_id"]),
                    shape=tuple(int(v) for v in payload["shape"]),
                    tokens=np.asarray([token_to_vector(token) for token in tokens], dtype=np.int32),
                    source_action_path=str(payload["source_action_path"]),
                )
            )
            if int(limit) > 0 and len(rows) >= int(limit):
                break
    return rows


def iter_batches(rows: list[TokenTrajectory], batch_size: int, max_length: int = 0) -> Iterator[dict[str, np.ndarray]]:
    for start in range(0, len(rows), int(batch_size)):
        batch = rows[start : start + int(batch_size)]
        lengths = [len(row.tokens) for row in batch]
        seq_len = max(lengths) if max_length <= 0 else min(max(lengths), int(max_length))
        tokens = np.zeros((len(batch), seq_len, len(TOKEN_FIELDS)), dtype=np.int32)
        targets = np.zeros((len(batch), seq_len, len(TOKEN_FIELDS)), dtype=np.int32)
        attention_mask = np.zeros((len(batch), seq_len), dtype=np.bool_)
        for idx, row in enumerate(batch):
            clipped = row.tokens[:seq_len]
            n = len(clipped)
            if n:
                tokens[idx, :n] = clipped
                attention_mask[idx, :n] = True
                if n > 1:
                    targets[idx, : n - 1] = clipped[1:]
                targets[idx, n - 1] = clipped[-1]
        yield {
            "tokens": tokens,
            "targets": targets,
            "attention_mask": attention_mask,
            "lengths": np.asarray([min(length, seq_len) for length in lengths], dtype=np.int32),
        }
