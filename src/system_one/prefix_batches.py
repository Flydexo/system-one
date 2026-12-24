"""In-memory UCI token cache and length-grouped batches of virtual game prefixes."""

from functools import lru_cache

import numpy as np
import torch


class GameCache:
    def __init__(self, games, encode):
        # The chess vocabulary fits in uint8. Store each game once, without padding.
        @lru_cache(maxsize=None)
        def pair(move):
            tokens = encode(move)
            if len(tokens) != 2:
                raise ValueError(f"Expected two tokens per UCI move: {move!r}")
            return bytes(tokens)

        packed = bytearray()
        self.offsets = np.zeros(len(games) + 1, dtype=np.int64)
        self.targets = np.empty(len(games), dtype=np.int64)
        i = 0
        for chunk in games.iter(batch_size=4096):
            for moves, result in zip(chunk["moves"], chunk["result"]):
                packed.extend(b"".join(map(pair, moves.split())))
                self.targets[i] = result != "1-0"
                i += 1
                self.offsets[i] = len(packed)
        self.tokens = np.frombuffer(packed, dtype=np.uint8)
        self.plies = np.diff(self.offsets) // 2


class PrefixBatches:
    def __init__(self, cache, percentages, vocab, question, context_len, batch_size, *, shuffle):
        self.cache = cache
        self.percentages = np.asarray(percentages)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.start = vocab["<START>"]
        self.pad = vocab["<PAD>"]
        self.suffix = np.array([vocab["<END>"], *question])
        self.capacity = (context_len - 1 - len(self.suffix)) // 2
        self.causal = np.tri(context_len, dtype=bool)
        self.size = len(cache.plies) * len(percentages)

    def __len__(self):
        return (self.size + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rng = np.random.default_rng(0)
        order = np.arange(self.size, dtype=np.int32)
        if self.shuffle:
            rng.shuffle(order)
        # Sort only within random pools, then mix the batches to avoid a length curriculum.
        pool = self.batch_size * 64 if self.shuffle else self.size
        for start in range(0, self.size, pool):
            games, pct = np.divmod(order[start:start + pool], len(self.percentages))
            stops = self.cache.plies[games] * self.percentages[pct] // 100
            indices = np.argsort(stops, kind="stable")
            starts = np.arange(0, len(indices), self.batch_size)
            if self.shuffle:
                rng.shuffle(starts)
            for i in starts:
                rows = indices[i:i + self.batch_size]
                yield self._batch(games[rows], stops[rows])

    def _batch(self, games, stops):
        lengths = 2 * np.minimum(stops, self.capacity)
        offsets = self.cache.offsets[games] + 2 * stops - lengths
        state_len = lengths + 2
        # Bound the number of distinct shapes compiled by Metal.
        width = int(lengths.max()) + 1 + len(self.suffix)
        width = min(len(self.causal), (width + 31) // 32 * 32)
        b = len(games)
        ids = np.full((b, 1, width), self.pad, dtype=np.int64)
        ids[:, 0, 0] = self.start
        mask = np.broadcast_to(self.causal[:width, :width], (b, 1, width, width)).copy()
        for row, (offset, length) in enumerate(zip(offsets, lengths)):
            ids[row, 0, 1:1 + length] = self.cache.tokens[offset:offset + length]
            ids[row, 0, 1 + length:1 + length + len(self.suffix)] = self.suffix
            # Hide each option (including its delimiters) from all subsequent queries.
            for left in (state_len[row] + 1, state_len[row] + 4):
                mask[row, 0, left + 3:, left:left + 3] = False
        return {
            "input_ids": torch.from_numpy(ids),
            "options_idx": torch.tensor([[[3, 6]]]).expand(b, 1, 2).contiguous(),
            "target": torch.from_numpy(self.cache.targets[games]),
            "state_len": torch.from_numpy(state_len),
            "attn_mask": torch.from_numpy(mask),
        }
