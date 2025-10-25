from __future__ import annotations

from typing import List, Tuple, Optional, Iterable, Dict, Any

import json
import os

import torch
from torch.utils.data import Dataset, DataLoader


class JsonlInputTargetPacker(Dataset):
    """Packs JSONL input/target pairs into fixed-length LM training blocks.

    Each JSON line should contain keys for the prompt (input) and the completion (target).
    Produces token blocks of length `seq_len` with next-token labels where only
    target tokens contribute to loss; non-target positions are filled with 0 (ignore_index).
    """

    def __init__(
        self,
        path: str,
        tokenizer: Any,
        seq_len: int,
        input_key: str = "input",
        target_key: str = "target",
        add_eos: bool = True,
        lowercase_keys: bool = True,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.tokenizer = tokenizer
        self.input_key = input_key
        self.target_key = target_key
        self.add_eos = add_eos
        self.lowercase_keys = lowercase_keys

        # Read and tokenize entire dataset, then pack into fixed-length blocks
        token_stream: List[int] = []
        label_stream: List[int] = []

        eos_id = getattr(tokenizer, "eos_token_id", None)
        # Fall back: some tokenizers lack EOS; treat as None

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if not isinstance(obj, dict):
                    continue
                if self.lowercase_keys:
                    obj = {str(k).lower(): v for k, v in obj.items()}
                prompt_text = str(obj.get(self.input_key, ""))
                target_text = str(obj.get(self.target_key, obj.get("output", "")))
                if not prompt_text and not target_text:
                    continue

                # Tokenize without adding special tokens; we assemble manually
                p_ids = self._encode(prompt_text)
                t_ids = self._encode(target_text)

                # Build combined sequence and labels with masked prompt
                seq_ids: List[int] = []
                labels: List[int] = []

                # Append prompt tokens
                seq_ids.extend(p_ids)
                labels.extend([0] * len(p_ids))  # ignore loss over prompt positions

                # Append target tokens
                seq_ids.extend(t_ids)
                # Labels for positions predicting target tokens: at position i, label is seq[i+1].
                # We cannot finalize next-token labels yet; compute after optional EOS append.
                labels.extend([1] * len(t_ids))  # mark with sentinel 1 to compute later

                # Optional EOS at end of sample
                if self.add_eos and eos_id is not None:
                    seq_ids.append(int(eos_id))
                    labels.append(1)  # treat EOS as part of target region

                # Now convert sentinel marks into actual next-token labels
                # Build provisional next-token targets by shifting left within this sample
                sample_targets: List[int] = [0] * len(seq_ids)
                for i in range(len(seq_ids) - 1):
                    # Only allow loss on steps whose NEXT token belongs to target region (labels[i+1] == 1)
                    if labels[i + 1] == 1:
                        sample_targets[i] = int(seq_ids[i + 1])
                    else:
                        sample_targets[i] = 0
                # Last position has no next token -> ignore
                sample_targets[-1] = 0

                token_stream.extend(seq_ids)
                label_stream.extend(sample_targets)

        # Pack into fixed-length blocks; drop remainder if shorter than 2 tokens
        self.blocks_tokens: List[torch.Tensor] = []
        self.blocks_labels: List[torch.Tensor] = []
        total = min(len(token_stream), len(label_stream))
        # Ensure equal length
        token_stream = token_stream[:total]
        label_stream = label_stream[:total]

        for start in range(0, total - self.seq_len + 1, self.seq_len):
            t = torch.tensor(token_stream[start : start + self.seq_len], dtype=torch.long)
            y = torch.tensor(label_stream[start : start + self.seq_len], dtype=torch.long)
            self.blocks_tokens.append(t)
            self.blocks_labels.append(y)

    def _encode(self, text: str) -> List[int]:
        # Prefer fast encode returning input_ids without adding special tokens
        tok = self.tokenizer
        try:
            out = tok(text, add_special_tokens=False)
            ids = out["input_ids"]
            if isinstance(ids, list):
                return [int(x) for x in ids]
        except Exception:
            pass
        try:
            ids = tok.encode(text, add_special_tokens=False)
            return [int(x) for x in ids]
        except Exception:
            return []

    def __len__(self) -> int:
        return len(self.blocks_tokens)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.blocks_tokens[idx], self.blocks_labels[idx]


def build_jsonl_io_loader(
    path: str,
    tokenizer: Any,
    seq_len: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    input_key: str = "input",
    target_key: str = "target",
    add_eos: bool = True,
) -> DataLoader:
    ds = JsonlInputTargetPacker(
        path=path,
        tokenizer=tokenizer,
        seq_len=seq_len,
        input_key=input_key,
        target_key=target_key,
        add_eos=add_eos,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=True)


