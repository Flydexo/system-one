"""Train the System One chess outcome model locally or inside a Hugging Face Job."""

import argparse
import json
import math
import shutil
import tempfile
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
import trackio
from datasets import load_dataset
from torch import nn

from prefix_batches import GameCache, PrefixBatches
from transformer import Transformer


PREFIXES = tuple(range(10, 101, 10))
TOKENS = [
    "<UNK>", "<PAD>", "<START>", "<END>", "<opt>", "</opt>", "<WHITE_WON>",
    "<True>", "<False>", "<BEST_MOVE>", "<AVERAGE_ELO>",
    *map(str, range(400, 3000, 400)),
    *(f"{file}{rank}" for rank in range(1, 9) for file in "abcdefgh"),
]
VOCAB = {token: i for i, token in enumerate(TOKENS)}


def encode(move):
    # Match the notebook's UCI encoding, including unknown promotion suffixes.
    return [VOCAB.get(square, VOCAB["<UNK>"]) for square in (move[:2], move[2:])]


QUESTION = [VOCAB[t] for t in "<WHITE_WON> <opt> <True> </opt> <opt> <False> </opt>".split()]


class DecisionHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.scale = width ** -0.5

    def forward(self, hidden, state_len, options_idx):
        rows = torch.arange(len(hidden), device=hidden.device)
        q = self.q(hidden[rows, state_len])
        positions = state_len[:, None] + options_idx[:, 0]
        k = self.k(hidden[rows[:, None], positions])
        return torch.einsum("bd,bod->bo", q, k) * self.scale


class SystemOneModel(nn.Module):
    def __init__(self, width, layers, heads, context_len):
        super().__init__()
        self.transformer = Transformer(len(VOCAB), width, layers, heads, context_len,
                                       window_size=context_len)
        self.head = DecisionHead(width)

    def forward(self, input_ids, options_idx, attn_mask, state_len):
        hidden = self.transformer.compute_hidden_layer(input_ids[:, 0], attn_mask=attn_mask)
        return self.head(hidden, state_len, options_idx)


def wsd(step, steps):
    update = step + 1
    warmup, decay = round(0.1 * steps), round(0.2 * steps)
    if update <= warmup:
        return update / warmup
    if update <= steps - decay:
        return 1.0
    if update >= steps:
        return 0.0
    return 1.0 - math.sqrt((update - (steps - decay)) / decay)


def load_games(split, limit):
    games = load_dataset("dlouapre/smolchess", name="1M", split=split)
    if limit:
        games = games.select(range(min(limit, len(games))))
    return GameCache(games.select_columns(["moves", "result"]), encode)


def forward(model, batch, args):
    inputs = {k: v.to(args.device, non_blocking=True) for k, v in batch.items()}
    target = inputs.pop("target")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
        logits = model(**inputs)
    return logits.float(), target


@torch.inference_mode()
def evaluate(model, loaders, args):
    model.eval()
    metrics = {}
    for pct, loader in loaders.items():
        correct = confidence = count = 0
        for batch in loader:
            logits, target = forward(model, batch, args)
            correct += (logits.argmax(-1) == target).sum()
            confidence += (2 * logits.softmax(-1)[:, 0] - 1).abs().sum()
            count += target.numel()
        metrics[f"val/accuracy_{pct}pct"] = correct.item() / count
        metrics[f"val/confidence_{pct}pct"] = confidence.item() / count
    for key in ("accuracy", "confidence"):
        metrics[f"val/{key}"] = metrics[f"val/{key}_100pct"]
    model.train()
    return metrics


def train(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu only for a local test.")
    torch.manual_seed(args.seed)
    train_cache = load_games("train", args.train_games)
    val_cache = load_games("validation", args.val_games)
    train_loader = PrefixBatches(train_cache, PREFIXES, VOCAB, QUESTION, args.context_len,
                                 args.batch_size, shuffle=True)
    val_loaders = {
        pct: PrefixBatches(val_cache, (pct,), VOCAB, QUESTION, args.context_len,
                           args.val_batch_size, shuffle=False)
        for pct in PREFIXES
    }
    steps = min(len(train_loader), args.max_steps or len(train_loader))
    eval_steps = {math.ceil(steps * i / 10) for i in range(1, 11)}
    raw = SystemOneModel(args.width, args.layers, args.heads, args.context_len).to(args.device)
    model = torch.compile(raw, dynamic=True) if args.compile else raw
    optimizer = torch.optim.AdamW(raw.parameters(), lr=args.lr, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: wsd(i, steps))
    config = dict(vars(args), steps=steps, prefix_percentages=list(PREFIXES),
                  parameters=sum(p.numel() for p in raw.parameters()))
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    print(json.dumps(config), flush=True)
    trackio.init(project="system-one", name=args.run_name, config=config)
    try:
        losses = []
        examples = 0
        started = perf_counter()
        for step, batch in enumerate(islice(train_loader, steps), 1):
            logits, target = forward(model, batch, args)
            loss = nn.functional.cross_entropy(logits, target)
            loss.backward()
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.detach())
            examples += target.numel()
            if step % args.log_every and step not in eval_steps:
                continue
            metrics = {"train/cross_entropy": torch.stack(losses).mean().item(),
                       "train/lr": lr, "train/examples_per_second": examples / (perf_counter() - started)}
            losses.clear()
            examples = 0
            if step in eval_steps:
                # Finish the checkpoint locally before copying to the bucket mount.
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / f"step-{step:07d}.pt"
                    torch.save({"step": step, "config": config, "vocab": VOCAB,
                                "model": raw.state_dict(), "optimizer": optimizer.state_dict(),
                                "scheduler": scheduler.state_dict()}, path)
                    shutil.copyfile(path, output / path.name)
                metrics.update(evaluate(model, val_loaders, args))
            trackio.log(metrics, step=step)
            if step in eval_steps or step % (10 * args.log_every) == 0:
                print(json.dumps({"step": step, **metrics}), flush=True)
            started = perf_counter()
    finally:
        trackio.finish()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 autocast")
    parser.add_argument("--run-name", default="game-prefixes-mid")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0, help="Model initialization seed")
    for flag, default in [("batch-size", 16), ("val-batch-size", 64), ("width", 256),
                          ("layers", 5), ("heads", 4), ("context-len", 1024),
                          ("train-games", None), ("val-games", None), ("max-steps", None),
                          ("log-every", 10)]:
        parser.add_argument("--" + flag, type=int, default=default)
    args = parser.parse_args()
    if args.compile is None:
        args.compile = args.device == "cuda"
    if any(type(x) in (float, int) and x <= 0 for k, x in vars(args).items() if k != "seed"):
        parser.error("Sizes, step counts and learning rate must be positive")
    if args.width % (2 * args.heads) or args.context_len < len(QUESTION) + 2:
        parser.error("Expected even head width and enough context for the question")
    if args.bf16 and args.device != "cuda":
        parser.error("--bf16 requires CUDA")
    return args


if __name__ == "__main__":
    train(parse_args())
