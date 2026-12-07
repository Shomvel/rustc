# `Shomvel/rustc` — DOD & `kfrc-cfg` Deep Co-Design Fork (`rustc 1.94.1`)

Deep Data-Oriented Design (DOD) and Frontend–Backend Co-Design fork of `rustc 1.94.1` (`e408947bf`), implementing Part II (DOD Frontend/Metadata Acceleration) and Part III Co-Design Pillars **2, 3, 6, 4, 1, 7, 13, and 5**.

All new DOD & Co-Design data structures are isolated in [`compiler/rustc_kfrc_dod/`](compiler/rustc_kfrc_dod/), with minimal `// KFRC-PATCH:` hooks in upstream `rustc` crates for clean quarterly rebases.

---

## Implemented Architecture

### Part II — DOD Core & Frontend/Metadata Pipeline (`compiler/rustc_kfrc_dod` + hooks)
- **32-bit `TyIdx(u32)` + SoA `CompactTypePool` (`compact_ty.rs`)**: Parallel contiguous arrays (`tag`, `flags`, `size_align`, `niche_range`, `payload`) fronted by a zero-lock, zero-atomic 1024-slot direct-mapped TLS L1 cache (`tls_cache.rs`).
- **Heat/Cold Split SoA MIR (`soa_mir.rs`)**: 16-byte `FlatInstRec` (aligned with `kfrc-cfg::ir::InstRec`) separated from cold `ColdSpanTable`.
- **Adaptive Chunked Parallelism & Right-Sized 16-Shard Maps (`rustc_data_structures/src/sharded.rs`)**: Right-sized `SHARD_BITS` from 64 → 16 shards (4× lower `GlobalCtxt` alloc/drop cost across ~650 sharded maps while eliminating lock contention for `-Z threads=4..8`) and upgraded `sync::parallel::par_slice` to adaptive chunking (`len / (threads * 4)`).
- **Parallel `coherence_checking` (`rustc_hir_analysis/src/lib.rs`) + Sharded `def_key_cache` & Predecoded Std Tables (`rustc_metadata/src/rmeta/decoder.rs`)**: Runs independent `coherent_trait` queries and inherent impl checks concurrently, shards `CrateMetadata.def_key_cache` (eliminating 5× CPU lock-contention blowup under 4T), and shares immutable `Arc<PredecodedTables>` (`trait_impls`, `def_path_hash_map`, `interpret_alloc_offsets`) across `kfrc-server` sessions.
- **Pre-THIR HIR Literal-Table `trivial_const` Synthesizer (`rustc_mir_transform/src/trivial_const.rs`, `check_unsafety.rs`, `rustc_mir_transform/src/lib.rs`)**: Directly synthesizes target-exact `ConstValue::Slice` / `Scalar(Pointer)` / `Indirect` + `Allocation` for large (`>= 16`) pure-literal `const` arrays/slices (`&[(char, char, Enum)]`, `&[(char, char)]`, `&[u16]`, `[u8; N]`), completely bypassing THIR, `mir_built`, `promote_temps`, `mir_borrowck`, and the Miri interpreter (0/11 const tables build MIR on `unicode-segmentation`, cutting it from `187.5 ms` → `72.64 ms`).
- **Parallel `encode_metadata` + `codegen_crate` (`rustc_interface/src/passes.rs`) & 512 KB `FileEncoder` Buffer (`rustc_serialize/src/opaque.rs`)**: Overlaps `.rmeta` encoding on a worker thread with backend `codegen_crate` and reduces write syscalls 8×.
- **Lean `.rmeta` (`-Z kfrc-lean-rmeta`) & Flat Single-CGU Mono (`-Z kfrc-flat-mono`)**: Skips doc comments, doc-link tables, and rendered consts in `.rmeta`, and skips 16-CGU partitioning for single-unit backends like `kfrc-cfg`.
- **True `--cap-lints=allow` Short-Circuit (`pre_AST_expansion_lint_checks` + early/late lints) & Zero-DebugInfo `VarDebugInfo` Skip**: Skips pure diagnostic AST/early/late lint walks (`pre_expansion_lint`, `check_ast_node`, `check_mod_deathness`, `rustc_lint::check_crate`, `clashing_extern_declarations`, `check_expectations`, `check_unused_traits`) and `VarDebugInfo` emission on dependency crates while preserving all hard errors, feature gates, and privacy/soundness checks.
- **`LiteralTable` Fast Path (`rustc_hir_typeck/src/expr.rs`)**: Two-phase zero-mutation-on-fallback validator & batch `TypeckResults` writer for large (`>= 64`) pure-literal arrays/tuples (e.g., `unicode-segmentation` 10,749-entry tables).
- **Layered `MIR_borrowck` Fast Path (`rustc_borrowck/src/kfrc_fast.rs`)**:
  - **Layer-0A**: Allocation-free stack `SmallBitSet(u64)` definite-init check for region-free pure-primitive `Copy` functions.
  - **Layer-0B**: Single-block pure-literal `const`/`static` lookup table fast path (including promoted arrays & `FakeRead`/`AscribeUserType`).
  - **Layer-1**: Region-free `Copy` aggregates (structs/enums/tuples/arrays) + read-only non-escaping `&T` accessors (`<= 64` locals, zero `&mut`, region-free return, `Copy` projected reads preventing E0507, airtight callee region check, non-reassigned ref/borrowed locals preventing E0506/E0597/E0515/E0521) — lifts `memchr` fast-path coverage from 5 → **98 functions** (19.6×).
  - **Zero-Borrow Dataflow Skip**: Skips `OutOfScopePrecomputer` & `Borrows` fixpoint when `borrow_set.len() == 0`.
- **Persistent Server (`rustc --kfrc-server <sock>`) + Lock-Free Persistent Rayon `ThreadPool` + Shared `PersistentMetadataCache` + `InMemoryRmetaRegistry`**: Reuses worker threads + `sync::Registry` across requests via a single lock-free `AtomicPtr<SessionGlobals>` (0 `pthread_create`, 0 `broadcast` barriers per request), and caches `libcore`/`liballoc`/`libstd` `.rlib` blobs + predecoded metadata tables in RAM; accompanied by zero-dependency `RUSTC_WRAPPER` client [`tools/kfrc-rustc-client.rs`](tools/kfrc-rustc-client.rs).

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

Crates: `base64`, `httparse`, `semver`, `unicode-segmentation`, `unicode-width`, `unicode-ident`, `memchr`, `once_cell`, `smallvec`, `byteorder`.

| Mode | 10-Crate Total Wall (Median of 3) | vs Stock 1T | vs Stock 4T | vs Wave 1 |
|---|---:|---:|---:|---:|
| Stock `1.94.1` 1T Frontend+Mono+Meta (`-Zno-codegen`) | `1341.54 ms` | `1.00×` | — | — |
| Stock `1.94.1` 4T Frontend+Mono+Meta (`-Zno-codegen -Zthreads=4`) | `993.26 ms` | `1.35×` | `1.00×` | — |
| Wave 2 CLI 1T (`-Zno-codegen -Cpanic=abort`) | `1252.66 ms` | `1.07× (-6.6%)` | — | — |
| Wave 2 CLI 4T (`-Zno-codegen -Cpanic=abort -Zthreads=4`) | `889.84 ms` | `1.51× (-33.7%)` | `1.12× (-10.4%)` | — |
| Wave 1 `Shomvel/rustc` SRV 4T (`-Zno-codegen`) | `740.16 ms` | `1.81× (-44.8%)` | `1.34× (-25.5%)` | `1.00×` |
| **Wave 2 `Shomvel/rustc` SRV 4T (`-Zno-codegen`)** | **`612.69 ms`** | **`2.19× (-54.3%)`** | **`1.62× (-38.3%)`** | **`1.21× (-17.2%)`** |
| Official PGO+BOLT `1.94.1` 1T (`--emit=metadata`) | `869.48 ms` | `1.00×` | — | — |
| Official PGO+BOLT `1.94.1` 4T (`--emit=metadata -Zthreads=4`) | `653.41 ms` | `1.33×` | `1.00×` | — |
| **Wave 2 `Shomvel/rustc` SRV 4T (`--emit=metadata`, non-PGO stage1)** | **`515.93 ms`** | **`1.69× (-40.7%)`** | **`1.27× (-21.0%)`** | **`1.33× (-24.6%)`** |
| Stock `1.94.1` 1T Full `.rlib` (LLVM `-Copt-level=0`) | `2029.46 ms` | `1.00×` | — | — |
| Wave 1 `Shomvel/rustc` SRV 4T Full `.rlib` | `1428.25 ms` | `1.42× (-29.6%)` | — | `1.00×` |
| **Wave 2 `Shomvel/rustc` SRV 4T Full `.rlib`** | **`1181.44 ms`** | **`1.72× (-41.8%)`** | — | **`1.21× (-17.3%)`** |
