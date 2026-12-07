# `Shomvel/rustc` — DOD & `kfrc-cfg` Deep Co-Design Fork (`rustc 1.94.1`)

Deep Data-Oriented Design (DOD) and Frontend–Backend Co-Design fork of `rustc 1.94.1` (`e408947bf`), implementing Part II (DOD Frontend/Metadata Acceleration) and Part III Co-Design Pillars **2, 3, 6, 4, 1, 7, 13, and 5**.

All new DOD & Co-Design data structures are isolated in [`compiler/rustc_kfrc_dod/`](compiler/rustc_kfrc_dod/), with minimal `// KFRC-PATCH:` hooks in upstream `rustc` crates for clean quarterly rebases.

---

## Implemented Architecture

### Part II — DOD Core & Frontend/Metadata Pipeline (`compiler/rustc_kfrc_dod` + hooks)
- **32-bit `TyIdx(u32)` + SoA `CompactTypePool` (`compact_ty.rs`)**: Parallel contiguous arrays (`tag`, `flags`, `size_align`, `niche_range`, `payload`) fronted by a zero-lock, zero-atomic 1024-slot direct-mapped TLS L1 cache (`tls_cache.rs`).
- **Heat/Cold Split SoA MIR (`soa_mir.rs`)**: 16-byte `FlatInstRec` (aligned with `kfrc-cfg::ir::InstRec`) separated from cold `ColdSpanTable`.
- **Adaptive Chunked Parallelism & Right-Sized 16-Shard Maps (`rustc_data_structures/src/sharded.rs`)**: Right-sized `SHARD_BITS` from 64 → 16 shards (4× lower `GlobalCtxt` alloc/drop cost across ~650 sharded maps while eliminating lock contention for `-Z threads=4..8`) and upgraded `sync::parallel::par_slice` to adaptive chunking (`len / (threads * 4)`).
- **Parallel `coherence_checking` (`rustc_hir_analysis/src/lib.rs`) + Sharded `def_key_cache` + Full `std` `CrateMetadata` Snapshot & Lazy `AllocDecodingState` (`rustc_metadata/src/rmeta/decoder.rs`, `rustc_middle/src/mir/interpret/mod.rs`)**: Runs independent `coherent_trait` queries and inherent impl checks concurrently, shards `CrateMetadata.def_key_cache`, caches decoded `CrateRoot` templates (re-interning only 2 `Symbol`s), shares `trait_impls` / `def_path_hash_map` / `expn_hash_map` / `target_modifiers` / `Arc<[u64]>` `interpret_alloc_offsets` via `Arc`, and initializes `AllocDecodingState` lazily via `OnceLock` (0 mutex allocs on `CrateMetadata::new`).
- **Pre-THIR HIR Literal-Table `trivial_const` Synthesizer (`rustc_mir_transform/src/trivial_const.rs`, `check_unsafety.rs`, `rustc_mir_transform/src/lib.rs`)**: Directly synthesizes target-exact `ConstValue::Slice` / `Scalar(Pointer)` / `Indirect` + `Allocation` for large (`>= 16`) pure-literal `const` arrays/slices (`&[(char, char, Enum)]`, `&[(char, char)]`, `&[u16]`, `[u8; N]`), completely bypassing THIR, `mir_built`, `promote_temps`, `mir_borrowck`, and the Miri interpreter (0/11 const tables build MIR on `unicode-segmentation`, cutting it from `187.5 ms` → `67.74 ms`).
- **On-Demand MIR & `check_liveness` Short-Circuit (`rustc_interface/src/passes.rs`, `rustc_mir_transform/src/liveness.rs`, `rustc_mir_transform/src/lib.rs`)**: Short-circuits pure-lint `check_liveness` and `mir_built` lint passes under `--cap-lints=allow`, fixes `-Z no-codegen` eagerly running drop elaboration, and computes `mir_drops_elaborated_and_const_checked` on demand only for functions reached by mono/codegen.
- **Parallel External Module Pre-Parsing (`rustc_expand/src/module.rs`, `expand.rs`, `rustc_parse/src/lib.rs`)**: Resolves sibling `mod foo;` files and registers `SourceFile`s sequentially (preserving deterministic `BytePos` ordering), then runs lexing + `Parser::parse_mod` concurrently across worker threads.
- **Async FIFO Background `drop(GlobalCtxt)` Reaper (`rustc_interface/src/passes.rs`, `interface.rs`, `util.rs`, `rustc_span/src/lib.rs`)**: Heap-pins `OnceLock<GlobalCtxt>`, `WorkerLocal<Arena>`, `WorkerLocal<hir::Arena>`, `Box<Session>`, and `Box<SessionGlobals>` and offloads them in strict reverse-dependency order (`Gcx+Arenas → Session → SessionGlobals`) onto a single-consumer FIFO reaper thread (`kfrc-gc-reaper`), eliminating synchronous `drop(GlobalCtxt)` latency from the critical path.
- **Parallel `encode_metadata` + `codegen_crate` (`rustc_interface/src/passes.rs`) & 512 KB `FileEncoder` Buffer (`rustc_serialize/src/opaque.rs`)**: Overlaps `.rmeta` encoding on a worker thread with backend `codegen_crate` and reduces write syscalls 8×.
- **Lean `.rmeta` (`-Z kfrc-lean-rmeta`), Zero-Disk In-Memory `.rmeta` (`-Z kfrc-inmem-rmeta`), & Flat Single-CGU Mono (`-Z kfrc-flat-mono`)**: Skips doc comments/links or disk `.rmeta` flush inside `WorkspaceCtxt`, and skips 16-CGU partitioning for `kfrc-cfg`.
- **True `--cap-lints=allow` Short-Circuit (`pre_AST_expansion_lint_checks` + early/late lints) & Zero-DebugInfo `VarDebugInfo` Skip**: Skips pure diagnostic AST/early/late lint walks (`pre_expansion_lint`, `check_ast_node`, `check_mod_deathness`, `rustc_lint::check_crate`, `clashing_extern_declarations`, `check_expectations`, `check_unused_traits`) and `VarDebugInfo` emission on dependency crates while preserving all hard errors, feature gates, and privacy/soundness checks.
- **`LiteralTable` Fast Path (`rustc_hir_typeck/src/expr.rs`)**: Two-phase zero-mutation-on-fallback validator & batch `TypeckResults` writer for large (`>= 64`) pure-literal arrays/tuples (e.g., `unicode-segmentation` 10,749-entry tables).
- **Layered `MIR_borrowck` Fast Path (`rustc_borrowck/src/kfrc_fast.rs`)**:
  - **Layer-0A**: Allocation-free stack `SmallBitSet(u64)` definite-init check for region-free pure-primitive `Copy` functions.
  - **Layer-0B**: Single-block pure-literal `const`/`static` lookup table fast path (including promoted arrays & `FakeRead`/`AscribeUserType`).
  - **Layer-1 + Layer-2**: Stack `BitSet128` (`<= 128` locals), `Copy` aggregates + non-escaping `&mut T` entry args/field writes + local non-mutated shared borrows (`may_live_refs` `StorageDead` dominance check) + `&'static` constant returns + affine single-move non-`Copy` constructors/wrappers + non-region callee predicates & multi-ref covariant calls (`E0381`/`E0382`/`E0384`/`E0499`/`E0502`/`E0505`/`E0506`/`E0507`/`E0515`/`E0521`/`E0594`/`E0597` verified) — lifts `memchr` fast-path hits from 5 → **126** (`78.9%` fast + zb_skip) and `semver` from 15 → **47** (`70.9%` fast + zb_skip).
  - **Zero-Borrow Dataflow Skip**: Skips `OutOfScopePrecomputer` & `Borrows` fixpoint when `borrow_set.len() == 0`.
- **Single-Process Concurrent `WorkspaceCtxt` (`rustc --kfrc-server <sock>` + `__KFRC_WORKSPACE__`) + Lock-Free Persistent Rayon `ThreadPool` + `kfrc-cfg` Direct Backend (`scripts/build_kfrc_backend.py`)**: Compiles all workspace crates concurrently inside one address space via persistent warm 1T worker slots (`rustc-ws-slot`, isolated thread-local `SESSION_GLOBALS`) sharing read-only `std` `CrateMetadata` snapshots, `PersistentMetadataCache`, `InMemoryRmetaRegistry`, `WorkspaceMemoryGraph` (Pillar 13), and background `kfrc-gc-reaper`; plugs directly into `rustc_codegen_kfrc` (`--features kfrc-dod-fork`) to bypass LLVM IR & ISel completely.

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
| `-Z kfrc-inmem-rmeta` | `no` | Skip disk `.rmeta` serialization in single-process `WorkspaceCtxt` mode |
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

### Frontend & Single-Process `WorkspaceCtxt` (`aarch64-apple-darwin`)

| Mode | 10-Crate Total Wall (Median) | vs Stock 1T | vs Stock 4T |
|---|---:|---:|---:|
| Stock `1.94.1` 1T (`-Zno-codegen`) | `1341.54 ms` | `1.00×` | — |
| Stock `1.94.1` 4T (`-Zno-codegen -Zthreads=4`) | `993.26 ms` | `1.35×` | `1.00×` |
| Wave 1 `Shomvel/rustc` SRV 4T (`-Zno-codegen`) | `740.16 ms` | `1.81× (-44.8%)` | `1.34× (-25.5%)` |
| Wave 2 `Shomvel/rustc` SRV 4T (`-Zno-codegen`) | `612.69 ms` | `2.19× (-54.3%)` | `1.62× (-38.3%)` |
| **Wave 3 `Shomvel/rustc` SRV 4T (`-Zno-codegen`)** | **`604.23 ms`** | **`2.22× (-55.0%)`** | **`1.64× (-39.2%)`** |
| Official PGO+BOLT `1.94.1` 1T (`--emit=metadata`) | `869.48 ms` | `1.00×` | — |
| Official PGO+BOLT `1.94.1` 4T (`--emit=metadata -Zthreads=4`) | `653.41 ms` | `1.33×` | `1.00×` |
| **Wave 3 `Shomvel/rustc` SRV 4T (`--emit=metadata -Zkfrc-inmem-rmeta`, 0 disk `.rmeta`)** | **`477.30 ms`** | **`1.82× (-45.1%)`** | **`1.37× (-27.0%)`** |
| **Wave 3 Single-Process Concurrent `WorkspaceCtxt` (10 crates, real `.rmeta`)** | **`270.55 ms`** | **`3.21× (-68.9%)`** | **`2.42× (-58.6%)`** |
| **Wave 3 Single-Process Concurrent `WorkspaceCtxt` (10 crates, `-Zkfrc-inmem-rmeta`)** | **`263.39 ms`** | **`3.30× (-69.7%)`** | **`2.48× (-59.7%)`** |

### End-to-End Full `.rlib` Codegen: `Shomvel/rustc` Wave 3 + `kfrc-cfg` vs Stock LLVM (`x86_64-unknown-linux-gnu`)

All builds produce real ELF64 x86-64 `.rlib`s (`130,586 B` verified `.text` at `-O0`).

| Full `.rlib` Codegen Mode (`x86_64-unknown-linux-gnu`) | 10-Crate Wall (Median) | vs Stock LLVM `-O3` | vs Stock LLVM `-O0` |
|---|---:|---:|---:|
| Official PGO+BOLT `1.94.1` LLVM `-O3` 1T | `1712.17 ms` | `1.00×` | — |
| Official PGO+BOLT `1.94.1` LLVM `-O0` 1T | `1057.16 ms` | `1.62×` | `1.00×` |
| **Wave 3 `Shomvel/rustc` SRV 4T + `kfrc-cfg` (`-O0`, zero-copy `dod_bridge`)** | **`1008.77 ms`** | **`1.70× (-41.1%)`** | **`1.05× (-4.6%)`** |
| **Wave 3 `Shomvel/rustc` SRV 4T + `kfrc-cfg` (`-O3`, zero-copy `dod_bridge`)** | **`879.83 ms`** | **`1.95× (-48.6%)`** | **`1.20× (-16.8%)`** |
| **Wave 3 Single-Process `WorkspaceCtxt` + `kfrc-cfg` (`-O0`, 10 crates concurrent)** | **`434.35 ms`** | **`3.94× (-74.6%)`** | **`2.43× (-58.9%)`** |
| **Wave 3 Single-Process `WorkspaceCtxt` + `kfrc-cfg` (`-O3`, 10 crates concurrent)** | **`448.91 ms` (`367.61 ms` min)** | **`3.81× (-73.8%)`** | **`2.35× (-57.5%)`** |
