#!/usr/bin/env python3
"""Build `librustc_codegen_kfrc.dylib` (--features kfrc-dod-fork) against Shomvel/rustc stage1.

Uses stage0's rustc/cargo + stage0-sysroot + newest stage1-rustc deps so the produced dylib
matches stage1/lib/librustc_driver-*.dylib's exact SVH and Rust ABI with zero stage2 rebuild.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

RUSTC_REPO = Path("/Users/shom/.gemini/antigravity/scratch/rustc")
KFRC_CG = Path("/Users/shom/.gemini/antigravity/scratch/kfrc-cfg-backend/crates/rustc_codegen_kfrc")
KFRC_CG_CRANELIFT = Path(
    "/Users/shom/.gemini/antigravity/scratch/kfrc-cfg-backend/third_party/cranelift-codegen"
)
LLVM_LIB = Path("/opt/homebrew/opt/llvm@21/lib")


def stage_cranelift_193_patches() -> tuple[Path, Path]:
    """Provide temporary /tmp patches enabling `#![feature(array_windows)]` for stage0 (1.93.0)."""
    tmp_isle = Path("/tmp/cranelift-isle-193")
    if not tmp_isle.exists():
        isle_dirs = list((Path.home() / ".cargo/registry/src").glob("*/cranelift-isle-0.134.4"))
        if not isle_dirs:
            raise RuntimeError("cranelift-isle-0.134.4 not found in ~/.cargo/registry/src")
        shutil.copytree(isle_dirs[0], tmp_isle)
    isle_lib = tmp_isle / "src/lib.rs"
    txt = isle_lib.read_text()
    if "#![feature(array_windows)]" not in txt:
        isle_lib.write_text("#![feature(array_windows)]\n" + txt)

    tmp_cg = Path("/tmp/cranelift-codegen-193")
    if not tmp_cg.exists():
        shutil.copytree(KFRC_CG_CRANELIFT, tmp_cg)
    cg_lib = tmp_cg / "src/lib.rs"
    txt = cg_lib.read_text()
    if "#![feature(array_windows)]" not in txt:
        cg_lib.write_text("#![feature(array_windows)]\n" + txt)
    return tmp_isle, tmp_cg


def stage_newest_rustc_deps(stage1_deps: Path) -> Path:
    """Symlink the newest artifact per crate/ext into /tmp/kfrc_stage1_rustc_deps."""
    link_deps = Path("/tmp/kfrc_stage1_rustc_deps")
    if link_deps.exists():
        shutil.rmtree(link_deps)
    link_deps.mkdir(parents=True)

    by_stem_ext: dict[tuple[str, str], Path] = {}
    for p in stage1_deps.iterdir():
        if p.suffix not in (".rlib", ".rmeta", ".dylib"):
            continue
        stem = p.stem
        crate_prefix = stem.rsplit("-", 1)[0] if "-" in stem else stem
        key = (crate_prefix, p.suffix)
        if key not in by_stem_ext or p.stat().st_mtime > by_stem_ext[key].stat().st_mtime:
            by_stem_ext[key] = p

    for p in by_stem_ext.values():
        os.symlink(p, link_deps / p.name)
    return link_deps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", action="store_true", help="Build optimized release dylib")
    ap.add_argument("--target-dir", default="/tmp/kfrc_dod_cg_target")
    args = ap.parse_args()

    stage0_rustc = RUSTC_REPO / "build/host/stage0/bin/rustc"
    stage0_cargo = RUSTC_REPO / "build/host/stage0/bin/cargo"
    stage0_sysroot = RUSTC_REPO / "build/host/stage0-sysroot"
    stage1_lib = RUSTC_REPO / "build/host/stage1/lib"
    stage1_deps = RUSTC_REPO / "build/host/stage1-rustc/aarch64-apple-darwin/release/deps"

    drivers = sorted(stage1_lib.glob("librustc_driver-*.dylib"), key=lambda p: p.stat().st_mtime)
    if not drivers:
        raise RuntimeError(f"No librustc_driver-*.dylib found in {stage1_lib}")
    driver = drivers[-1]

    tmp_isle, tmp_cg = stage_cranelift_193_patches()
    link_deps = stage_newest_rustc_deps(stage1_deps)

    env = os.environ.copy()
    env["RUSTC"] = str(stage0_rustc)
    env["RUSTC_BOOTSTRAP"] = "1"
    env["CARGO_TARGET_DIR"] = args.target_dir
    env["RUSTFLAGS"] = f"--sysroot={stage0_sysroot}"

    cmd = [
        str(stage0_cargo),
        "rustc",
        "--ignore-rust-version",
        "--features",
        "kfrc-dod-fork",
        "--config",
        f'patch.crates-io.cranelift-isle.path="{tmp_isle}"',
        "--config",
        f'patch.crates-io.cranelift-codegen.path="{tmp_cg}"',
    ]
    if args.release:
        cmd.append("--release")
    cmd += [
        "--",
        "-L",
        f"all={link_deps}",
        "-L",
        f"native={stage1_lib}",
        "-L",
        f"native={LLVM_LIB}",
        "--extern",
        f"rustc_driver={driver}",
        "-C",
        "prefer-dynamic",
        "-C",
        f"link-arg=-Wl,-rpath,{stage1_lib}",
        "-C",
        f"link-arg=-Wl,-rpath,{LLVM_LIB}",
    ]
    print(f"[build_kfrc_backend] driver={driver.name} release={args.release}")
    res = subprocess.run(cmd, cwd=KFRC_CG, env=env)
    if res.returncode != 0:
        sys.exit(res.returncode)
    profile = "release" if args.release else "debug"
    out = Path(args.target_dir) / profile / "librustc_codegen_kfrc.dylib"
    print(f"[build_kfrc_backend] OK -> {out} ({out.stat().st_size / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
