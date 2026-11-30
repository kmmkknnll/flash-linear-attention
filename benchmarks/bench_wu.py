#!/usr/bin/env python3
"""Benchmark the KDA forward W/U recompute kernel on fixed inputs.

This script targets the user's 8c0fea8 checkout plus the small BK/BV
argument-threading edits in wy_fast.py and chunk_intra.py.

It computes the KDA intra matrix Akk once (outside the timed region), then
benchmarks only recompute_w_u_fwd for each BK/BV pair.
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

from fla.ops.kda.chunk_intra import chunk_kda_fwd_intra
from fla.ops.kda.wy_fast import recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2


WORKLOADS = {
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
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--csv", type=Path, default=Path("results/kda_wu_sweep.csv"))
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
    # Reset per-workload RNG so each workload has reproducible, independent inputs.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    B, T, H, HV, K, V = (spec[x] for x in ("B", "T", "H", "HV", "K", "V"))

    q = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, K, device=device, dtype=torch.float32), dim=-1).to(dtype)
    v = torch.randn(B, T, HV, V, device=device, dtype=torch.float32).to(dtype)
    # chunk_kda_fwd expects pre-activation log gates when use_gate_in_kernel=False.
    g = F.logsigmoid(torch.randn(B, T, HV, K, device=device, dtype=torch.float32))
    beta = torch.sigmoid(torch.randn(B, T, HV, device=device, dtype=torch.float32)).to(dtype)
    # Accumulated recurrent state is kept in FP32, as in the KDA reference tests.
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


def save_reference(path: Path, metadata: dict, tensors: dict[str, torch.Tensor | None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_tensors = {k: (v.detach().cpu().contiguous() if v is not None else None) for k, v in tensors.items()}
    torch.save({"metadata": metadata, **cpu_tensors}, path)


def max_errors(actual: torch.Tensor, reference: torch.Tensor) -> tuple[float, float]:
    diff = (actual.float() - reference.float()).abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    denom = reference.float().abs().clamp_min(1e-6)
    max_rel = (diff / denom).max().item() if diff.numel() else 0.0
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
    # Keep the final result alive until all queued GPU work has completed.
    torch.cuda.synchronize()
    return statistics.median(samples), statistics.mean(samples), min(samples)


def write_metadata(csv_path: Path, args: argparse.Namespace, device: torch.device) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "script": "bench_wu.py",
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
        "correctness", "max_abs_w", "max_rel_w", "max_abs_u", "max_rel_u",
        "max_abs_kg", "max_rel_kg", "error",
    ]

    with args.csv.open("w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fields)
        writer.writeheader()
        for workload in args.workloads:
            spec = WORKLOADS[workload]
            inputs = make_inputs(spec, dtype, device, args.seed)
            q, k, v = inputs["q"], inputs["k"], inputs["v"]
            beta, g = inputs["beta"], inputs["g"]
            scale = inputs["scale"]

            # Produce exactly the same cumulative gate used by chunk_kda_fwd.
            gk = chunk_local_cumsum(
                g=g,
                scale=RCP_LN2,
                chunk_size=args.chunk_size,
                cu_seqlens=None,
                chunk_indices=None,
                use_graph=False,
            )

            # Compute Akk once. This setup call is deliberately outside W/U timing.
            # It also produces the 64/64 W/U reference when reference-mode=create.
            with torch.inference_mode():
                setup = chunk_kda_fwd_intra(
                    q=q,
                    k=k,
                    v=v,
                    gk=gk,
                    beta=beta,
                    scale=scale,
                    cu_seqlens=None,
                    chunk_size=args.chunk_size,
                    chunk_indices=None,
                    safe_gate=False,
                    lower_bound=None,
                    disable_recompute=False,
                    use_graph=False,
                    wu_BK=64,
                    wu_BV=64,
                )
            ref_w_setup, ref_u_setup, _ref_qg_setup, ref_kg_setup, _aqk, Akk = setup
            del setup, _aqk
            torch.cuda.synchronize()

            ref_meta = reference_metadata(workload, spec, args.dtype, args.seed, args.chunk_size)
            ref_path = args.reference_dir / f"{workload}_wu_reference.pt"
            if args.reference_mode == "create":
                reference = {"w": ref_w_setup, "u": ref_u_setup, "kg": ref_kg_setup}
                save_reference(ref_path, ref_meta, reference)
            else:
                reference = load_reference(ref_path, ref_meta, device)
            ref_w, ref_u, ref_kg = reference["w"], reference["u"], reference["kg"]

            print(f"[{workload}] Akk ready: {tuple(Akk.shape)}; sweeping {len(args.bk_values) * len(args.bv_values)} BK/BV pairs")
            for bk in args.bk_values:
                for bv in args.bv_values:
                    def run_wu():
                        with torch.inference_mode():
                            return recompute_w_u_fwd(
                                k=k,
                                v=v,
                                beta=beta,
                                A=Akk,
                                gk=gk,
                                q=None,
                                cu_seqlens=None,
                                chunk_indices=None,
                                use_graph=False,
                                BK=bk,
                                BV=bv,
                            )

                    with torch.inference_mode():
                        actual = run_wu()
                    w_out, u_out, _qg_out, kg_out = actual
                    checks = [
                        check_tensor("W", w_out, ref_w, args.rtol, args.atol),
                        check_tensor("U", u_out, ref_u, args.rtol, args.atol),
                        check_tensor("KG", kg_out, ref_kg, args.rtol, args.atol),
                    ]
                    correctness = "PASS" if all(x[0] for x in checks) else "FAIL"
                    error = "; ".join(x[3] for x in checks if x[3])

                    median_ms, mean_ms, min_ms = measure_ms(run_wu, args.warmup, args.repeats, args.iters)
                    row = {
                        "workload": workload, **spec, "chunk_size": args.chunk_size, "dtype": args.dtype,
                        "BK": bk, "BV": bv, "num_warps": "", "num_stages": "", "median_ms": f"{median_ms:.6f}",
                        "mean_ms": f"{mean_ms:.6f}", "min_ms": f"{min_ms:.6f}",
                        "warmup": args.warmup, "repeats": args.repeats, "iters": args.iters,
                        "correctness": correctness,
                        "max_abs_w": f"{checks[0][1]:.8g}", "max_rel_w": f"{checks[0][2]:.8g}",
                        "max_abs_u": f"{checks[1][1]:.8g}", "max_rel_u": f"{checks[1][2]:.8g}",
                        "max_abs_kg": f"{checks[2][1]:.8g}", "max_rel_kg": f"{checks[2][2]:.8g}",
                        "error": error,
                    }
                    writer.writerow(row)
                    fcsv.flush()
                    print(f"  BK={bk:3d} BV={bv:3d}: {median_ms:8.4f} ms  {correctness}")

            del inputs, q, k, v, beta, g, gk, Akk, ref_w_setup, ref_u_setup, ref_kg_setup, ref_w, ref_u, ref_kg
            torch.cuda.synchronize()

    print(f"\nW/U results: {args.csv}")
    print(f"Metadata:   {args.csv.with_suffix('.metadata.json')}")


if __name__ == "__main__":
    main()
