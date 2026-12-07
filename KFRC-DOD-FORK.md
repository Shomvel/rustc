# `Shomvel/rustc` — DOD & `kfrc-cfg` Deep Co-Design Fork (`rustc 1.94.1`)

Deep Data-Oriented Design (DOD) and Frontend–Backend Co-Design fork of `rustc 1.94.1` (`e408947bf`), implementing Part II (DOD Frontend/Metadata Acceleration) and Part III Co-Design Pillars **2, 3, 6, 4, 1, 7, 13, and 5**.

All new DOD & Co-Design data structures are isolated in [`compiler/rustc_kfrc_dod/`](compiler/rustc_kfrc_dod/), with minimal `// KFRC-PATCH:` hooks in upstream `rustc` crates for clean quarterly rebases.

---

## Implemented Architecture

### Part II — DOD Core & Frontend/Metadata Pipeline (`compiler/rustc_kfrc_dod` + hooks)
- **32-bit `TyIdx(u32)` + SoA `CompactTypePool` (`compact_ty.rs`)**: Parallel contiguous arrays (`tag`, `flags`, `size_align`, `niche_range`, `payload`) fronted by a zero-lock, zero-atomic 1024-slot direct-mapped TLS L1 cache (`tls_cache.rs`).
- **Heat/Cold Split SoA MIR (`soa_mir.rs`)**: 16-byte `FlatInstRec` (aligned with `kfrc-cfg::ir::InstRec`) separated from cold `ColdSpanTable`.
- **Adaptive Chunked Parallelism & 64-Shard Maps**: Upgraded `rustc_data_structures::sharded` from 32 → 64 shards and `sync::parallel::par_slice` from `len / 128` to adaptive chunking (`len / (threads * 4)`).
- **Parallel `encode_metadata` + `codegen_crate` (`rustc_interface/src/passes.rs`)**: Overlaps `.rmeta` encoding on a worker thread with backend `codegen_crate`.
- **Lean `.rmeta` (`-Z kfrc-lean-rmeta`) & Flat Single-CGU Mono (`-Z kfrc-flat-mono`)**: Skips non-essential MIR in `.rmeta` and skips 16-CGU partitioning for single-unit backends like `kfrc-cfg`.
- **True `--cap-lints=allow` Short-Circuit & Zero-DebugInfo `VarDebugInfo` Skip**: Skips pure diagnostic early/late lint walks (`check_ast_node`, `check_mod_deathness`, `rustc_lint::check_crate`, `clashing_extern_declarations`, `check_expectations`, `check_unused_traits`) and `VarDebugInfo` emission on dependency crates while preserving all hard errors, feature gates, and privacy/soundness checks.
- **`LiteralTable` Fast Path (`rustc_hir_typeck/src/expr.rs`)**: Two-phase zero-mutation-on-fallback validator & batch `TypeckResults` writer for large (`>= 64`) pure-literal arrays/tuples (e.g., `unicode-segmentation` 10,749-entry tables).
- **Layered `MIR_borrowck` Fast Path (`rustc_borrowck/src/kfrc_fast.rs`)**:
  - **Layer-0A**: Allocation-free stack `SmallBitSet(u64)` definite-init check for region-free pure-primitive `Copy` functions.
  - **Layer-0B**: Single-block pure-literal `const`/`static` lookup table fast path (including promoted arrays).
  - **Zero-Borrow Dataflow Skip**: Skips `OutOfScopePrecomputer` & `Borrows` fixpoint when `borrow_set.len() == 0`.
- **Persistent Server (`rustc --kfrc-server <sock>`) + Shared `PersistentMetadataCache` + `InMemoryRmetaRegistry`**: Eliminates per-crate OS process startup, dyld linking, and repeated `libcore`/`liballoc`/`libstd` `.rlib` unpacking; accompanied by zero-dependency `RUSTC_WRAPPER` client [`tools/kfrc-rustc-client.rs`](tools/kfrc-rustc-client.rs).

### Part III — Deep Frontend–Backend Co-Design Pillars (`2, 3, 6, 4, 1, 7, 13, 5`)
- **Pillar 6 (`-C panic=abort` Zero-Cleanup MIR, `rustc_mir_build/src/builder/scope.rs`)**: Elides unwind cleanup drop trees, `UnwindAction::Cleanup` edges, and `UnwindResume` blocks at MIR birth under `-C panic=abort` (e.g., 1,679 unwind cleanups elided on `memchr`, 711 on `semver`, 679 on `unicode-segmentation`).
- **Pillar 2 (Rust-Internal ABI + IPRA, `internal_abi.rs` + `rustc_monomorphize`)**: Classifies crate-internal non-address-taken `extern "Rust"` functions for `WideMultiRegReturn` (24B–48B direct return in up to 6 GPRs eliminating `sret`) and `ColdPreserveMost` (`#[cold]` / `!`), plus bottom-up `IpraClobberMask` writeback table. Exported/FFI/`extern "C"` functions strictly preserve SysV ABI.
- **Pillar 3 (`Borrowck ↔ kfrc-cfg` Golden Semantic Facts, `borrowck_facts.rs` + `rustc_borrowck/src/kfrc_fast.rs`)**: Emits byte/bit-identical `AliasDomainTag` (with exact `ty.is_freeze` proof), `ValueFactCompact` (`NonNull`, `NonZero`, enum `InhabitedVariantMask`), `dead_after_bb`, `dead_after_stmt` Move-Kills, `owned_move_params`, `deref_arg_bytes`, and `FuncFlags` into `tcx.kfrc_dod.borrowck_facts`.
- **Pillar 4 (Pre-Mono `LayoutShapeKey` Erasure, `shape_erasure.rs` + `rustc_monomorphize`)**: Computes physical layout keys + callee graph hashes before codegen and records `ShapeAliasExport` (`needs_thunk` for exported, 0-byte alias for internal).
- **Pillar 1 (Backend-Driven Lazy Monomorphization, `lazy_mono.rs` + `rustc_monomorphize`)**: Partitions roots vs deferred `GenericCalleeId` handles and cold-only generic subtrees so `kfrc-cfg`'s Kahn CGSCC partial-evaluator demands only surviving generics.
- **Pillar 7 (Closed-World CHA Devirtualization, `closed_cha.rs` + `rustc_hir_analysis`)**: Populates `ClosedTraitResolution` (`SingleImpl` for 100% static devirtualization, `SmallImplSet` for speculative vtable inline guards) for crate-private and closed-bin traits directly from coherence.
- **Pillar 5 (`ProvenInBounds` & Structured Slice/Iterator Primitives, `semantic_ops.rs` + `rustc_borrowck`)**: Emits `ProvenInBoundsHint` witnesses and `CountedSliceLoop` / `ChunksExactLoop` / `WindowsLoop` / `SliceCopyFromSlice` records into `tcx.kfrc_dod.semantic_ops`.
- **Pillar 13 (Workspace Memory Graph & Signature-Level Early Pipelining, `workspace_graph.rs`)**: Signals `CrateSignatureReady` immediately after coherence (before body `typeck`/`borrowck`/`codegen`) and publishes cross-crate `CrossCrateFnSummary` snapshots into shared server RAM.

---

## Unstable `-Z` Flags

| Flag | Default | Purpose |
|---|---|---|
| `-Z kfrc-dod` | `yes` | Master toggle for safe DOD fast-paths (use `-Z kfrc-dod=no` for A/B ablation) |
| `-Z kfrc-codesign` | `no` | Enable all Part III Co-Design pillars (auto-enabled when `KFRC_BACKEND=cfg`) |
| `-Z kfrc-dod-stats` | `no` | Print per-crate atomic DOD + Co-Design telemetry summary to stderr |
| `-Z kfrc-borrowck-facts` | `no` | Emit Pillar 3 `BorrowckSemanticFacts` + Pillar 5 `SemanticOps` |
| `-Z kfrc-no-unwind-mir` | auto (`panic=abort` + `--cap-lints=allow`) | Force Pillar 6 zero-cleanup unwind MIR elision under `-C panic=abort` |
| `-Z kfrc-flat-mono` | `no` | Single flat CGU collection skipping 16-CGU partitioning |
| `-Z kfrc-lean-rmeta` | `no` | Slim `.rmeta` MIR encoding |
| `-Z kfrc-shape-erasure` | `no` | Pillar 4 Pre-Mono `LayoutShapeKey` analysis |
| `-Z kfrc-lazy-mono` | `no` | Pillar 1 Lazy Mono graph classification |

---

## Quick Build & Benchmark

```bash
cp bootstrap.kfrc.toml bootstrap.toml   # adjust llvm-config path if needed
./x.py build --stage 1 library/std

# Build standalone RUSTC_WRAPPER client
./build/host/stage1/bin/rustc -O tools/kfrc-rustc-client.rs -o kfrc-rustc-client

# Start persistent compilation server
./build/host/stage1/bin/rustc --kfrc-server /tmp/kfrc-rustc.sock &

# Run 10-crate benchmark harness
python3 scripts/kfrc_dod_bench.py \
  --rustc ./build/host/stage1/bin/rustc \
  --server-sock /tmp/kfrc-rustc.sock \
  --extra-flag="-Cpanic=abort" --extra-flag="-Zno-codegen" --extra-flag="-Zthreads=4"
```

## Measured Results (10 Real Production Crates, Apple M3 Pro, `rustc 1.94.1`, LLVM 21.1.8)

| Mode | 10-Crate Total Wall (Median of 3) | vs Stock 1T | vs Stock 4T |
|---|---:|---:|---:|
| Stock `1.94.1` 1T Frontend+Meta (`-Zno-codegen`) | `1341.54 ms` | `1.00×` | — |
| Stock `1.94.1` 4T Frontend+Meta (`-Zno-codegen -Zthreads=4`) | `993.26 ms` | `1.35×` | `1.00×` |
| **`Shomvel/rustc` DOD+P6+Server 4T Frontend+Meta** | **`740.16 ms`** | **`1.81× (-44.8%)`** | **`1.34× (-25.5%)`** |
| Stock `1.94.1` 1T Full `.rlib` (LLVM `-O3`) | `2029.46 ms` | `1.00×` | — |
| **`Shomvel/rustc` DOD+P6+Server 4T Full `.rlib` (LLVM `-O3`)** | **`1428.25 ms`** | **`1.42× (-29.6%)`** | — |
