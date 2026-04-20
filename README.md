# P2P LLM Inference Research

Private-swarm Petals experiments for baseline, churn, and demo validation.

## What Was Fixed

- Removed the invalid `--num_blocks` + `--block_indices` combination when launching peers.
- Fixed bootstrap peer extraction and stored both `initial_peer` and `initial_peers` in the generated runtime config.
- Switched swarm launch to explicit `--host_maddrs` and `--announce_maddrs`, with separate bind and announce hosts.
- Waited for each server to print `Started` before considering it ready.
- Added conservative single-GPU server defaults for quick demos.
- Added profile-based launch options for `single`, `compact`, and `full`.
- Captured exact server PIDs and block ownership in `swarm_config.json` so small fault demos can target the intended peer.

## Recommended Demo Path

The most reproducible path in this repo is:

- Python `3.11`
- current Petals installed from GitHub
- model preset `bloom-7b1` (`bigscience/bloom-7b1`)
- launch profile `single` for the fastest validation path
- launch profile `compact` for a small two-peer demo

The original `huggyllama/llama-7b` path is still available via `--preset llama-7b-legacy`, but it is no longer the default.

## Setup

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip "setuptools<81" wheel
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install cython pybind11 grpcio-tools protobuf pyyaml
pip install --no-build-isolation git+https://github.com/bigscience-workshop/petals
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_XET=1
```

If you are launching on a remote Linux host, pass a public address via `--announce-host` and keep `--bind-host` on the interface you want the servers to listen on.

## Quick Smoke Test

Single-peer:

```bash
python launch_swarm.py --profile single --bind-host 0.0.0.0 --announce-host <server-ip>
```

In another terminal:

```bash
python test_client.py --max-new-tokens 16 --traceback-timeout 120
python run_baseline.py --num_runs 5 --max_tokens 12
```

Two-peer compact demo:

```bash
python launch_swarm.py --profile compact --bind-host 0.0.0.0 --announce-host <server-ip>
```

Then:

```bash
python test_client.py --max-new-tokens 16 --traceback-timeout 120
python run_baseline.py --num_runs 5 --max_tokens 12
```

## Small Fault Test

With a `compact` or `full` swarm running:

```bash
python run_fault_smoke.py --max-new-tokens 8 --timeout 90 --fault-method SIGTERM
```

This runs one request before a peer kill, kills the last non-bootstrap peer recorded in `swarm_config.json`, then runs one more request and writes a compact JSON report under `results/`.

## Full Experiment Matrix

The original experiment scripts are still present for the larger 4-server and 6-server studies:

```bash
python run_experiments.py
python run_fault_experiments.py
python analyze_results.py
```

These scripts preserve the original LLaMA-oriented experiment structure, but the README now recommends the validated BLOOM demo path first because it is easier to reproduce on a single GPU machine.

## Project Structure

- `launch_swarm.py` launches a private Petals swarm and writes `swarm_config.json`
- `swarm_manager.py` manages Petals servers and fault injection helpers
- `model_presets.py` defines demo-friendly model presets and block layouts
- `runtime_env.py` sets conservative runtime defaults for cache and temp directories
- `test_client.py` runs a smoke test with optional faulthandler traces
- `run_baseline.py` measures small baseline runs against the active swarm
- `run_fault_smoke.py` runs a small targeted peer-failure smoke test
- `run_experiments.py` runs the original experiment matrix
- `run_fault_experiments.py` runs the longer scripted fault experiments
- `results/` stores JSON output files
- `plots/` stores generated analysis plots
