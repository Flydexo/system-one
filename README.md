# System One chess training

Run from the repository root with a recent Hugging Face CLI and an account with Jobs access.
The dry run checks the committed source bundle and launch configuration locally.

```bash
hf auth login
scripts/train_hf_job.sh --dry-run flydexo/system-one
scripts/train_hf_job.sh flydexo/system-one
```

The second launcher command submits a paid, detached A10G job. It uses an existing
writable bucket or creates a private one. Choose a bucket whose visibility is
appropriate for your source, model and logs. The launcher uploads only the three
committed Python files. It excludes local changes and the notebook.

Set `HF_JOB_TIMEOUT` to change the six-hour limit. Completion time is unverified.
The job writes checkpoints with optimizer and scheduler state at each 10% milestone,
before validation. Trackio logs are copied from local storage to the run folder
on normal exit. A hard timeout may lose unsynced logs. For live logging, export a
remote `TRACKIO_SERVER_URL` reachable from the job. The launcher forwards it as
a secret. A localhost URL on your Mac will not work from the job.

For a short paid GPU test, run

```bash
HF_JOB_TIMEOUT=20m scripts/train_hf_job.sh flydexo/system-one \
  --max-steps 100 --train-games 1024 --val-games 64 --no-compile
```

Use `hf jobs logs JOB_ID` for progress and `hf buckets ls flydexo/system-one -R`
to find saved runs. For a local CPU check with the project environment, run

```bash
.venv/bin/python src/system_one/train.py --device cpu --train-games 40 \
  --val-games 7 --max-steps 10 --output-dir /tmp/system-one-check
```

The trainer defaults to 256 hidden units, five layers, four heads, batch size 16,
and one pass over ten prefixes per game. CUDA uses torch.compile and float32
by default. Use `--no-compile` or `--bf16` to change these settings.
The WSD schedule scales with the actual step count. Validation uses the same
ten prefix lengths at every checkpoint. See `python src/system_one/train.py --help`
for all options.
