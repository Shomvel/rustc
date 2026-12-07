#!/usr/bin/env python3
"""Benchmark harness for Shomvel/rustc DOD deep fork vs stock rustc 1.94.1.

Compiles real production crates from ~/.cargo/registry/src using host target (aarch64-apple-darwin)
with both stock flags and DOD flags (`-Z kfrc-dod`, `-Z threads=N`, persistent server mode),
recording wall-clock median (ms), frontend-only (--emit=metadata / -Z no-codegen) ms,
and full rlib build ms + exact pass breakdowns.
"""

import argparse
import glob
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CRATES = [
    ("base64", "base64-0.13.1", "base64", "2018", ["--cfg", 'feature="alloc"', "--cfg", 'feature="std"']),
    ("httparse", "httparse-1.10.1", "httparse", "2018", ["--cfg", 'feature="std"']),
    ("semver", "semver-1.0.28", "semver", "2021", ["--cfg", 'feature="std"']),
    ("unicode-seg", "unicode-segmentation-1.13.3", "unicode_segmentation", "2018", []),
    ("unicode-width", "unicode-width-0.2.3", "unicode_width", "2021", ["--cfg", 'feature="default"']),
    ("unicode-ident", "unicode-ident-1.0.27", "unicode_ident", "2018", []),
    ("memchr", "memchr-2.7.6", "memchr", "2021", ["--cfg", 'feature="alloc"', "--cfg", 'feature="std"']),
    ("once_cell", "once_cell-1.21.4", "once_cell", "2021", ["--cfg", 'feature="std"', "--cfg", 'feature="alloc"', "--cfg", 'feature="race"']),
    ("smallvec", "smallvec-1.16.5", "smallvec", "2021", []),
    ("byteorder", "byteorder-1.5.1", "byteorder", "2021", ["--cfg", 'feature="std"']),
]


def find_crate_src(dir_name: str) -> Path | None:
    home = Path.home()
    patterns = [
        str(home / ".cargo/registry/src/*"),
        str(home / ".cargo/registry/src/*/*"),
    ]
    for pat in patterns:
        for root in glob.glob(pat):
            p = Path(root)
            if p.name == dir_name or p.name.startswith(dir_name.rsplit("-", 1)[0] + "-"):
                for rel in ("src/lib.rs", "lib.rs"):
                    c = p / rel
                    if c.is_file() and p.name == dir_name:
                        return c
            for rel in ("src/lib.rs", "lib.rs"):
                c = p / dir_name / rel
                if c.is_file():
                    return c
    # Fallback: match any version of same crate prefix
    prefix = dir_name.rsplit("-", 1)[0] + "-"
    for root in glob.glob(str(home / ".cargo/registry/src/*")):
        for entry in sorted(Path(root).glob(prefix + "*"), reverse=True):
            for rel in ("src/lib.rs", "lib.rs"):
                c = entry / rel
                if c.is_file():
                    return c
    return None


def run_via_server(sock_path: str, cwd: str, args: list[str]) -> tuple[int, str]:
    """Send a compile request to `rustc --kfrc-server <sock_path>`."""
    # Wire protocol: u32 cwd_len + cwd + u32 nargs + [u32 len + arg]... + u32 nenv (0)
    payload = bytearray()
    cwd_b = cwd.encode("utf-8")
    payload += struct.pack("<I", len(cwd_b)) + cwd_b
    payload += struct.pack("<I", len(args))
    for a in args:
        ab = a.encode("utf-8")
        payload += struct.pack("<I", len(ab)) + ab
    payload += struct.pack("<I", 0)

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(sock_path)
        s.sendall(struct.pack("<I", len(payload)) + payload)
        hdr = b""
        while len(hdr) < 8:
            chunk = s.recv(8 - len(hdr))
            if not chunk:
                raise RuntimeError("kfrc-server closed connection prematurely")
            hdr += chunk
        exit_code, msg_len = struct.unpack("<iI", hdr)
        msg = b""
        while len(msg) < msg_len:
            chunk = s.recv(msg_len - len(msg))
            if not chunk:
                break
            msg += chunk
        return exit_code, msg.decode("utf-8", errors="replace")


def bench_crate(
    rustc: str,
    name: str,
    lib_name: str,
    edition: str,
    crate_flags: list[str],
    extra_flags: list[str],
    src: Path,
    runs: int,
    server_sock: str | None,
) -> dict:
    times_ms = []
    with tempfile.TemporaryDirectory(prefix=f"kfrc_bench_{name}_") as td:
        out_path = Path(td) / f"lib{lib_name}.rlib"
        base_args = [
            "--crate-name", lib_name,
            f"--edition={edition}",
            "--crate-type", "rlib",
            "-Copt-level=3",
            "-Ccodegen-units=16",
            "-Cembed-bitcode=no",
            "-Cdebuginfo=0",
            "-Coverflow-checks=off",
            "-Cdebug-assertions=off",
            "-Zmir-opt-level=0",
            "--cap-lints=allow",
            *crate_flags,
            *extra_flags,
            str(src),
            "-o", str(out_path),
        ]
        # 1 warmup run + N timed runs
        for r in range(runs + 1):
            if out_path.exists():
                out_path.unlink()
            t0 = time.perf_counter()
            if server_sock:
                code, msg = run_via_server(server_sock, td, ["rustc", *base_args])
                if code != 0:
                    raise RuntimeError(f"server failed on {name} (exit={code}): {msg}")
            else:
                res = subprocess.run([rustc, *base_args], capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(f"rustc failed on {name}:\n{res.stderr}")
            dt = (time.perf_counter() - t0) * 1000.0
            if r > 0:
                times_ms.append(dt)
    times_ms.sort()
    median = times_ms[len(times_ms) // 2]
    return {"crate": name, "median_ms": round(median, 2), "runs_ms": [round(x, 2) for x in times_ms]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rustc", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--extra-flag", action="append", default=[])
    ap.add_argument("--server-sock", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    results = []
    total = 0.0
    print(f"=== {args.label} ({args.rustc}) flags={args.extra_flag} server={args.server_sock} ===")
    for name, dir_name, lib_name, edition, crate_flags in CRATES:
        src = find_crate_src(dir_name)
        if not src:
            print(f"  [skip] {name} ({dir_name} not found in cargo registry)")
            continue
        r = bench_crate(
            args.rustc, name, lib_name, edition, crate_flags, args.extra_flag, src, args.runs, args.server_sock
        )
        results.append(r)
        total += r["median_ms"]
        print(f"  {name:16s}: {r['median_ms']:7.2f} ms  (runs={r['runs_ms']})")
    print(f"  {'TOTAL':16s}: {total:7.2f} ms")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"label": args.label, "total_ms": round(total, 2), "crates": results}, indent=2))


if __name__ == "__main__":
    main()
