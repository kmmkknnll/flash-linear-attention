#!/usr/bin/env python3
"""End-to-end KDA forward benchmark for the BK/BV arguments added to 8c0fea8.

Calls the low-level chunk_kda_fwd path, which accepts wu_BK/wu_BV after the
user's edits to chunk_fwd.py and chunk_intra.py. Saves/loads a 64/64 reference
for output and final_state, then times each requested BK/BV pair.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from fla.ops.kda.chunk_fwd import chunk_kda_fwd


WORKLOADS = {
    # Full project workload suite from the KDA prefill proposal.
    "W1": {"B": 1, "T": 256, "H": 8, "HV": 8, "K": 128, "V": 128},
    "W2": {"B": 1, "T": 1024, "H": 8, "HV": 8, "K": 128, "V": 128},
    "W3": {"B": 4, "T": 1024, "H": 8, "HV": 8, "K": 128, "V": 128},
    "W4": {"B": 4, "T": 4096, "H": 8, "HV": 8, "K": 128, "V": 128},
    "W5": {"B": 4, "T": 4096, "H": 8, "HV": 8, "K": 256, "V": 128},
    "W6": {"B": 4, "T": 4096, "H": 8, "HV": 8, "K": 128, "V": 256},
    "W7": {"B": 4, "T": 4096, "H": 16, "HV": 16, "K": 128, "V": 128},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=["W4"])
    parser.add_argument("--bk-values", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--bv-values", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument("--chunk-size", type=int, default=64, choices=[32, 64])
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--csv", type=Path, default=Path("results/kda_full_sweep.csv"))
    parser.add_argument("--reference-dir", type=Path, default=Path("results/kda_references"))
    parser.add_argument("--reference-mode", choices=["create", "load"], default="create")
    return parser.parse_args()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def git_diff_sha256() -> str:
    """Fingerprint tracked working-tree edits, since the experiment is run uncommitted."""
    try:
        diff = subprocess.check_output(["git", "diff", "HEAD", "--binary"], stderr=subprocess.DEVNULL)
        return hashlib.sha256(diff).hexdigest() if diff else "clean"
    except Exception:
        return "unknown"


def git_status_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "status", "--short"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def dtype_from_name(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def make_inputs(spec: dict, dtype: torch.dtype, device: torch.device, seed: int) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    B, T, H, HV, K, V = (spec[x] for x in ("B", "T", "H", "HV", "K", "V"))

    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    v = torch.randn(B, T, HV, V, device=device, dtype=torch.float32).to(dtype)
    g = F.logsigmoid(torch.randn(B, T, HV, K, device=device, dtype=torch.float32))
    beta = torch.sigmoid(torch.randn(B, T, HV, device=device, dtype=torch.float32)).to(dtype)
    initial_state = torch.zeros(B, HV, K, V, device=device, dtype=torch.float32)

    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "initial_state": initial_state,
        "scale": 1.0 / math.sqrt(K),
    }


def reference_metadata(name: str, spec: dict, dtype_name: str, seed: int, chunk_size: int) -> dict:
    return {
        "workload": name,
        "shape": spec,
        "dtype": dtype_name,
        "seed": seed,
        "chunk_size": chunk_size,
        "gate_input": "logsigmoid(randn), float32; use_gate_in_kernel=False",
        "qk": "L2-normalized before chunk_kda_fwd",
        "initial_state": "zeros, float32",
        "reference_tile": {"BK": 64, "BV": 64},
    }


def load_reference(path: Path, expected_meta: dict, device: torch.device) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Reference file not found: {path}; run with --reference-mode create first")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("metadata") != expected_meta:
        raise ValueError(
            f"Reference metadata mismatch in {path}.\n"
            f"Stored: {payload.get('metadata')}\nExpected: {expected_meta}"
        )
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in payload.items() if k != "metadata"} | {"metadata": expected_meta}


def save_reference(path: Path, metadata: dict, tensors: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"metadata": metadata, **{k: v.detach().cpu().contiguous() for k, v in tensors.items()}},
        path,
    )


def max_errors(actual: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    diff = (actual.float() - reference.float()).abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    max_rel = (diff / reference.float().abs().clamp_min(1e-6)).max().item() if diff.numel() else 0.0
    return max_abs, max_rel


def check_tensor(name: str, actual: torch.Tensor, reference: torch.Tensor, rtol: float, atol: float) -> tuple[bool, float, float, str]:
    max_abs, max_rel = max_errors(actual, reference)
    try:
        torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol, msg=lambda msg: f"{name}: {msg}")
        return True, max_abs, max_rel, ""
    except AssertionError as exc:
        return False, max_abs, max_rel, str(exc).splitlines()[0]


def measure_ms(fn: Callable, warmup: int, repeats: int, iters: int) -> tuple[float, float, float]:
    result = None
    for _ in range(warmup):
        result = fn()
    torch.cuda.synchronize()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            result = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iters)
    torch.cuda.synchronize()
    return statistics.median(samples), statistics.mean(samples), min(samples)


def forward_once(inputs: dict, bk: int, bv: int, chunk_size: int):
    with torch.inference_mode():
        result = chunk_kda_fwd(
            q=inputs["q"],
            k=inputs["k"],
            v=inputs["v"],
            g=inputs["g"],
            beta=inputs["beta"],
            scale=inputs["scale"],
            initial_state=inputs["initial_state"],
            output_final_state=True,
            state_v_first=False,
            cu_seqlens=None,
            cu_seqlens_cpu=None,
            chunk_indices=None,
            chunk_size=chunk_size,
            safe_gate=False,
            lower_bound=None,
            use_gate_in_kernel=False,
            A_log=None,
            dt_bias=None,
            disable_recompute=False,
            return_intermediate_states=False,
            cp_context=None,
            use_graph=False,
            chunk_offsets=None,
            wu_BK=bk,
            wu_BV=bv,
        )
    output, final_state = result[0], result[1]
    if output is None or final_state is None:
        raise RuntimeError("chunk_kda_fwd did not return output and final_state; check output_final_state=True")
    return output, final_state


def write_metadata(csv_path: Path, args: argparse.Namespace, device: torch.device) -> None:
    metadata = {
        "script": "bench_kda.py",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "git_diff_sha256": git_diff_sha256(),
        "git_status_short": git_status_short(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "wu_kernel_autotune_candidates": {
            "num_warps": [2, 4, 8],
            "num_stages": [2, 3, 4],
        },
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "workloads": WORKLOADS,
    }
    csv_path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Run this benchmark on the SFSU A100 node.")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("This benchmark requires a CUDA device.")
    dtype = dtype_from_name(args.dtype)
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not report BF16 support; use --dtype fp32 for a smoke test.")
    if any(x not in (32, 64, 128) for x in args.bk_values + args.bv_values):
        raise ValueError("BK/BV candidates must be selected from 32, 64, 128.")
    if min(args.warmup, args.repeats, args.iters) < 1:
        raise ValueError("warmup, repeats, and iters must all be >= 1.")

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    write_metadata(args.csv, args, device)
    fields = [
        "workload", "B", "T", "H", "HV", "K", "V", "chunk_size", "dtype",
        "BK", "BV", "num_warps", "num_stages", "median_ms", "mean_ms", "min_ms", "warmup", "repeats", "iters",
        "correctness", "max_abs_output", "max_rel_output", "max_abs_final_state", "max_rel_final_state", "error",
    ]

    with args.csv.open("w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fields)
        writer.writeheader()
        for workload in args.workloads:
            spec = WORKLOADS[workload]
            inputs = make_inputs(spec, dtype, device, args.seed)
            ref_meta = reference_metadata(workload, spec, args.dtype, args.seed, args.chunk_size)
            ref_path = args.reference_dir / f"{workload}_kda_reference.pt"

            if args.reference_mode == "create":
                print(f"[{workload}] creating 64/64 full-KDA reference...")
                ref_output, ref_final_state = forward_once(inputs, 64, 64, args.chunk_size)
                torch.cuda.synchronize()
                save_reference(ref_path, ref_meta, {"output": ref_output, "final_state": ref_final_state})
            else:
                ref_payload = load_reference(ref_path, ref_meta, device)
                ref_output = ref_payload["output"]
                ref_final_state = ref_payload["final_state"]

            print(f"[{workload}] sweeping {len(args.bk_values) * len(args.bv_values)} BK/BV pairs")
            for bk in args.bk_values:
                for bv in args.bv_values:
                    fn = lambda: forward_once(inputs, bk, bv, args.chunk_size)
                    actual_output, actual_final_state = fn()
                    checks = [
                        check_tensor("output", actual_output, ref_output, args.rtol, args.atol),
                        check_tensor("final_state", actual_final_state, ref_final_state, args.rtol, args.atol),
                    ]
                    correctness = "PASS" if all(x[0] for x in checks) else "FAIL"
                    error = "; ".join(x[3] for x in checks if x[3])
                    median_ms, mean_ms, min_ms = measure_ms(fn, args.warmup, args.repeats, args.iters)

                    row = {
                        "workload": workload, **spec, "chunk_size": args.chunk_size, "dtype": args.dtype,
                        "BK": bk, "BV": bv, "num_warps": "", "num_stages": "", "median_ms": f"{median_ms:.6f}",
                        "mean_ms": f"{mean_ms:.6f}", "min_ms": f"{min_ms:.6f}",
                        "warmup": args.warmup, "repeats": args.repeats, "iters": args.iters,
                        "correctness": correctness,
                        "max_abs_output": f"{checks[0][1]:.8g}", "max_rel_output": f"{checks[0][2]:.8g}",
                        "max_abs_final_state": f"{checks[1][1]:.8g}", "max_rel_final_state": f"{checks[1][2]:.8g}",
                        "error": error,
                    }
                    writer.writerow(row)
                    fcsv.flush()
                    print(f"  BK={bk:3d} BV={bv:3d}: {median_ms:8.4f} ms  {correctness}")

            del inputs, ref_output, ref_final_state
            torch.cuda.synchronize()

    print(f"\nFull-KDA results: {args.csv}")
    print(f"Metadata:         {args.csv.with_suffix('.metadata.json')}")


if __name__ == "__main__":
    main()
