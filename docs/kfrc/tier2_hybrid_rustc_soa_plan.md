# Tier 2 详细规划：打破 `rustc` 前端骨架的混合 DOD 架构（目标 20×–35×）

> [!IMPORTANT]
> **定位**：基于当前已落地的 `Shomvel/rustc`（`kfrc-dod-1.94.1`）与 `kfrc-cfg-backend` 演进，采用**“忒修斯之船（Ship of Theseus）”渐进替换策略**：替换掉 `rustc` 最慢且最难并行化的前半段（词法/语法/宏/解析）与 Query Hash/元数据墙，保留 `rustc` 经过 10 年验证的 Trait Solver 与 NLL 语义核作为精确/回退基石，并由 `kfrc-cfg` + `kfrc-object` 接管后端与目标文件发射。

---

## 1. 量化目标与端到端耗时预算

基于 10 个真实生产 crate（`base64`、`httparse`、`semver`、`unicode-segmentation`、`unicode-width`、`unicode-ident`、`memchr`、`once_cell`、`smallvec`、`byteorder`，合计 **~50K 有效编译 LOC / ~1.6 MB 源码**，Apple M3 Pro）：

| 阶段 | Stock `rustc 1.94.1` (1T) | 当前 Wave 2 (`SRV 4T`) | **Tier 2 目标 (`SRV 4T–8T`)** | 核心砍耗时手段 |
| :--- | :---: | :---: | :---: | :--- |
| 进程启动 + `std` 元数据加载 | ~160 ms | ~45 ms | **< 2 ms** | 进程常驻不可变 `StdSnapshot`（0 重建 `CrateMetadata`） |
| `parse` + `expand_crate`（词法/语法/宏） | ~280 ms | ~200 ms | **~12–20 ms** | SIMD 文件级并行 Lex/Parse + Flat-AST + 内置 `derive`/字节码 `macro_rules!` |
| `resolve_crate`（名字解析） | ~110 ms | ~80 ms | **~8–14 ms** | 模块级并行扁平作用域表（替代串行 `Resolver`） |
| `coherence` + `typeck` + Trait | ~410 ms | ~155 ms | **~30–50 ms** | `DefIndex(u32)` 连续 Slab 替代高频 Query Hash + 关 `DepGraph` + 跨 crate 内存签名 |
| `thir` + `mir_built` + `borrowck` | ~220 ms | ~90 ms | **~12–22 ms** | 跳过 THIR（Typed-HIR 直降 SoA-MIR）+ Layer 0/1/2 Borrowck 覆盖 70%+ 函数 |
| `.rmeta` 编码与落盘 | ~160 ms | ~45 ms | **~0–3 ms** | Workspace 内部零 `.rmeta` 落盘，纯内存 `WorkspaceCtxt` 传递 |
| **前端总计 (FE)** | **1341.5 ms (1.0×)** | **~615 ms (2.2×)** | **~65–110 ms (12×–20×)** | — |
| 代码生成 + `.rlib` 链接 (`-O0`) | ~688 ms (LLVM) | ~566 ms (LLVM) | **~25–45 ms (`kfrc-cfg`)** | 零拷贝消费 `tcx.kfrc_dod` + `kfrc-cfg` 并行发射 + `kfrc-object` 内存直出 |
| **冷编译总计 (Full `-O0`)** | **2029.5 ms (1.0×)** | **1181.4 ms (1.72×)** | **~90–155 ms (13×–22×)**<br>**8T 跨 crate 调度：~60–95 ms (21×–34×)** | — |

> [!NOTE]
> 当目标场景包含 `-O2` 对比 Stock LLVM `-O2` 时，由于 `kfrc-cfg` 省去 LLVM 冗长优化管线，加速比会进一步放大；本文所有倍数均严格按最苛刻的 **Stock `-O0` 冷编译**口径计算。

---

## 2. 总体架构设计

```mermaid
flowchart TD
    SRC["Workspace 10 Crates (.rs 源码)"] --> DAEMON["kfrc-server 常驻进程 (StdSnapshot 常驻 RAM)"]

    subgraph FRONT_NEW ["自研并行 SoA 前半段 (完全替代 rustc_parse / expand / resolve)"]
        LEX["SIMD 并行 Lexer + Flat Token Slab"]
        PARSE["文件级并行 Flat-AST Parser (u32 索引, 无 Box)"]
        MACRO["两阶段宏引擎: 内置 Derive + macro_rules! VM + ProcMacro IPC"]
        RES["并行模块级 Resolver + 扁平 DefId 分配器"]
        LEX --> PARSE --> MACRO --> RES
    end

    DAEMON --> FRONT_NEW

    subgraph RUSTC_CORE ["裁剪版 Shomvel/rustc 语义核 (去 Query Hash / 去 THIR / 去 rmeta)"]
        SLAB["DefIndex(u32) 连续 Slab 表 (type_of / fn_sig / adt / layout)"]
        TYPECK["并行函数体 Typeck + 精简 Trait Solver (std impl 预索引)"]
        LOWER["Typed-HIR -> SoA-MIR 直降 (绕过 THIR)"]
        BCK["分层 Borrowck: Layer 0/1/2 位图快路径 (70%) + NLL 兜底 (30%)"]
        SLAB --> TYPECK --> LOWER --> BCK
    end

    RES -->|"零拷贝 Flat-HIR 视图"| RUSTC_CORE
    WS["WorkspaceCtxt 内存跨 Crate 签名/常量表 (Pillar 13)"] <--> RUSTC_CORE

    subgraph BACKEND ["Co-Design 后端 (零拷贝消费 tcx.kfrc_dod)"]
        BRIDGE["dod_bridge.rs (Pillar 1/2/3/4/5/6/7 事实直通)"]
        KFRC["kfrc-cfg 并行函数级代码生成"]
        OBJ["kfrc-object 内存直出 Mach-O / ELF (跳过 ar)"]
        BRIDGE --> KFRC --> OBJ
    end

    BCK -->|"SoA-MIR + BorrowckFacts"| BRIDGE
```

---

## 3. 五大核心子系统详细设计

### 子系统 A：文件级并行 SIMD Lexer 与无指针 Flat-AST/HIR

**现有瓶颈**：`rustc_parse` 在每个 crate 内单线程递归解析 `mod foo;`，分配海量 `P<ast::Expr>`、`ThinVec`、`TokenTree` 克隆，且 `rustc_ast_lowering` 需要完整复制整棵树生成 HIR，随后 `rustc_mir_build` 再复制一次生成 THIR。

**改造方案**：
1. **借鉴 `rust-analyzer` `ItemTree` + “借壳换芯”并行 Lex/Parse**：
   - **两级解析解耦（`ItemTree` 模式）**：主线程 0.5 ms 内只扫顶层 `mod`/`use`/`struct`/`fn` 骨架并**按括号深度直接跳过所有 `{ ... }` 函数体**生成 `ItemTree`（微秒级确定模块拓扑与跨文件声明；仅当遇到项级宏生成 `mod`/`item` 时局部补扫），随后将全 crate 的文件与函数体彻底打散投入 Rayon 线程池并行解析。
   - **语法解析器“借壳换芯”**：直接复用 `ra_ap_parser`（完整覆盖 Rust 2021/2024 语法边角料）的状态机与文法规则，但**彻底扔掉面向 IDE 的 `rowan` 红绿树后端**，将其事件流直连扁平 `Flat-HIR-SoA` Sink，省去从零手写全量 Rust 解析器的数月工期。
   - **Oxc 级 SIMD Lexer**：在仓库现有 `rustc_lexer` 基础上，引入 **Oxc 256 字节分发表（`[fn(&mut Lexer); 256]`）**消除大 `match` 分支预测失败，配合 NEON/AVX2 批量跳过空白、注释与字符串，输出紧凑 `Token { kind: u8, flags: u8, len: u16, offset: u32 }`（**8 字节/token**）。
2. **Zig `MultiArrayList` 热冷分离 + `oxc_allocator` 零 `Drop` Arena**：
   - 线程局部采用 **`oxc_allocator`（基于 `bumpalo`）单向 Bump Arena**，所有节点无 `Drop` 析构链，编译结束整块归零释放。
   - 借鉴 **Zig `MultiArrayList`** 做严格热冷分离与尺寸红线（编译期 `const { assert!(size_of::<FlatExprHot>() <= 16) }`）：
   ```rust
   // 热数组：连续存储，一条 64B cache line 装 4 个节点，绝不混入 Span/文档/属性
   #[repr(C)]
   pub struct FlatExprHot {
       pub kind: ExprTag,        // u8
       pub flags: u8,            // const / unsafe / has_attr
       pub extra_len: u16,       // 子节点数量
       pub data_a: u32,          // 左操作数 ExprId / 字面量池下标 / 路径 ID
       pub data_b: u32,          // 右操作数 ExprId / extra_pool 起始下标
       pub _pad_or_ty: u32,      // 可原地回填 CompactTyId(u32)
   } // 严格 16 字节

   // 冷数组：仅报错与 debuginfo 阶段按 ExprId 下标访问，正常热路径零缓存污染
   pub struct FlatExprCold {
       pub span_lo: u32,
       pub span_len: u32,
       pub attr_range: (u32, u16),
   }
   ```
   - 所有子节点切片存入单一 `Vec<u32>`（`extra_pool`），彻底消除 `Box` / `ThinVec` / Arena 碎片；通过薄适配器向 `rustc_hir_typeck` 提供 `ExprView`，逐步将内部从 `&hir::Expr` 切换为 `ExprId(u32)`。

---

### 子系统 B：两阶段高速宏展开与并行 Name Resolution

**现有瓶颈**：`expand_crate` 占当前前端 ~32% 时间；大量耗时来自 `#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]` 的 AST 拼装与 `macro_rules!` 的 `TokenStream` 深拷贝。

**改造方案**：
1. **内置零-AST Standard Derive 发射器**：
   - 对 `Copy / Clone / Debug / PartialEq / Eq / PartialOrd / Ord / Hash / Default` 直接从 `FlatItem` 的字段列表合成紧凑 `FlatHir` 节点（跳过 Token 生成 → 重解析 → Hygiene 标注全流程），速度提升 **15×–30×**。
2. **`macro_rules!` 预编译字节码匹配机**：
   - 将每个 `macro_rules!` 定义一次编译为扁平指令序列（`MatchLiteral` / `MatchIdent` / `RepeatStart` / `EmitToken`），直接在 `FlatToken` 切片上做零拷贝游标匹配，消除 `rustc_expand` 的树状 `TokenTree` 递归克隆。
   - 仅当遇到外部 `proc-macro`（`.dylib`）或非标准卫生边界时，走 `FlatToken <-> TokenStream` 边界适配器调用原生 proc-macro 进程（且常驻进程内缓存已加载 `.dylib`，避免重复 `dlopen`）。
3. **两阶段并行 Resolver**：
   - **Pass 1（Item 骨架收集，并行按文件）**：每文件提取 `pub`/`mod`/`use`/`struct`/`enum`/`trait`/`fn`/`impl` 顶层声明写入每文件局部分片，合并生成全局 `ModuleDefMap`（扁平开放定址哈希表）。
   - **Pass 2（函数体局部路径解析，并行按函数）**：每个函数体的局部变量栈与模块路径解析完全独立，无共享可变状态，直接输出 `ResTable[ExprId] -> ResolvedDef(u32)`。

---

### 子系统 C：瓦解 `rustc` Query Engine 税——`DefIndex(u32)` 连续 Slab

**现有瓶颈**：在 `rustc` 中，即使是 `tcx.type_of(def_id)`、`tcx.generics_of(def_id)`、`tcx.fn_sig(def_id)`、`tcx.adt_def(def_id)`、`tcx.visibility(def_id)` 这些热路径查询，每次调用都要经过：
`query dispatch → dep_graph check → sharded Lock/RwLock → FxHashMap<DefId, V> lookup`。

**改造方案**：
1. **冷编译零 `DepGraph` 模式（`-Z kfrc-no-dep-graph`）**：
   - 当未开启磁盘增量（`-C incremental`）时，编译期彻底绕过 `DepGraph` 节点记录、哈希聚合与任务栈压栈（`rustc_query_system` 中改用单分支 `if tcx.dep_graph.is_fully_enabled()` 外的零开销直通宏，彻底消掉 `DepNode` 构造）。
2. **高频只读查询切换为 `Vec<OnceCell<V>>` / 预填充 Slab**：
   - 在 `GlobalCtxt.kfrc_dod` 中按本地 `local_def_id_count` 一次性分配扁平数组：
     ```rust
     pub struct LocalDefSlabs<'tcx> {
         pub def_kind: Box<[DefKind]>,
         pub type_of: Box<[AtomicPtr<TyS<'tcx>>]>,        // 0 锁 1 次 load！
         pub generics_of: Box<[AtomicPtr<Generics>]>,
         pub fn_sig: Box<[AtomicPtr<PolyFnSig<'tcx>>]>,
         pub adt_def: Box<[AtomicPtr<AdtDefData>]>,
         pub predicates_of: Box<[AtomicPtr<GenericPredicates<'tcx>>]>,
         pub trivial_const: Box<[Option<(ConstValue, Ty<'tcx>)>]>,
     }
     ```
   - 写一次（`Release`）、读百万次（`Acquire` 直接数组下标 `local_def_id.index()`），**把 40–100 ns 的 sharded hashmap 查询降为 ~1.5 ns 的 L1 访存**，同时彻底消除 4T–8T 多线程下 `query_caches` 的缓存行乒乓与锁竞争。
3. **Coherence 跨 crate 预索引**：
   - 将 `std`/`core`/`alloc` 中上万条 `impl Trait for Type` 按 `(TraitDefId, SimplifiedTypeTag)` 预先构建不可变二层索引放在 `StdSnapshot` 中；本 crate coherence 检查只查受影响的小桶，耗时从 ~80 ms 压至 **< 5 ms**。

---

### 子系统 D：常驻 `StdSnapshot` 与零 `.rmeta` 内存态 `WorkspaceCtxt`

**现有瓶颈**：当前 `kfrc-server` 虽然缓存了字节流和 `PredecodedTables`，但每个 crate 仍要重新构造 19 个 `std` `CrateMetadata`、重新注册全部 `CrateNum`，编译完又要将本 crate 全量编码为 `.rmeta` 并写磁盘，下游 crate 再从磁盘读回解码。

**改造方案**：
1. **借鉴 Go Unified IR：索引化按需解码的常驻 `StdSnapshot`**：
   - `kfrc-server` 启动时一次加载 `core`/`alloc`/`std`/`compiler_builtins` 等 19 个 sysroot crate，按 **Go Unified IR** 思路构建带扁平偏移索引且**自包含传递类型闭包**的只读快照：
     - 预建 `Arc<Vec<Arc<CrateMetadata>>>`（剥离 per-session 可变字段，固定 `CrateNum(1..=19)` 规范编号），并只按需解码实际被引用的外部符号，跳过 95% 未引用项。
     - 预建 `StdTraitImplIndex`、`StdLangItems`、`StdLayoutCache`。
   - 后续每次编译直接 `Arc::clone` 挂入 `CStore`，**`load_metadata` 阶段耗时归零（< 0.2 ms）**。
2. **借鉴 Swift Explicit Modules + 深化 Pillar 13：接口/实现严格隔离的 `WorkspaceCtxt`**：
   - 新增 `--kfrc-workspace-batch <plan.json>` 模式（一次请求提交整个 Cargo 依赖图）：
     - 严格区分**接口视图（`InterfaceView`）**与**函数体实现**：上游 crate 在 `ItemTree` + Item 签名与 `coherence_checking` 冻结后，直接把只读 `Arc<InMemCrateExport>`（`DefTable`、`CompactTyPool`、导出签名、inline/generic MIR 句柄）注册到进程内 `WorkspaceMemoryGraph`，**不生成磁盘 `.rmeta`**。
     - 下游 crate 立即在内存中以 `CrateNum` 只读引用上游 `InMemCrateExport`，实现**签名级流水线并发**（上游做 borrowck/codegen 的同时，下游已开始 parse/resolve/typeck；且上游仅修改非 inline 函数体时对下游零重编影响）。
   - 仅当外部工具明确要求落盘产物时，在后台异步线程按需刷出 `.rmeta` / `.rlib`。
3. **借鉴 Go / Oxc：后台线程异步析构 `GlobalCtxt`**：
   - 我们在 Wave 1/2 剖析中已实测同步 `drop(GlobalCtxt)` 跨 10 crate 消耗 **~50 ms**；编译完成并交付结果后，将整个 `GlobalCtxt` Arena 所有权移交独立后台回收线程异步释放（一次性 CLI 模式甚至可直接交由 OS 进程回收），关键路径析构延迟降为 **0 ms**。

---

### 子系统 E：跳过 THIR 直降 SoA-MIR + 70% 分层 Borrowck + 直通 `kfrc-cfg`

**现有瓶颈**：`rustc_mir_build` 先把 HIR 转成 THIR（再做一次完整树分配），再转成 `mir::Body`；Wave 2 中 Layer 0/1 Borrowck 覆盖率约 20–30%，仍有 70%+ 函数落入完整 NLL 构造图和约束求解。

**改造方案**：
1. **Bypass THIR 直降 SoA-MIR（针对无复杂模式匹配的常规函数）**：
   - 对 80%+ 不含嵌套守卫/复杂 `match` 穷尽性重构的函数，直接从 `FlatHir + TypeckResults` 一遍线性发射 `SoaMirBody`（扁平 `Statement` / `Terminator` 数组），跳过 `thir_body` 分配。
   - 遇到复杂模式匹配、async/coroutine、宏内嵌复杂控制流时，自动回退原 `thir_body → mir_built` 路径。
2. **Layer-2 Borrowck 快速路径（目标覆盖率从 ~25% 提至 65%–75%）**：
   - 在现有 Layer 0（纯标量）和 Layer 1（`Copy` 聚合 + 只读入参 `&T`）基础上，新增 **Layer 2：单所有权 Move + 局部非逃逸 `&mut T`**：
     - 允许单个可变局部绑定（如 `let mut v = ...; v.push(...);`）或入参 `&mut self` 的顺序字段修改；
     - 用 `SmallBitSet(u64)` 同时跟踪 `init_mask`（已初始化）、`moved_mask`（已 move）、`active_mut_mask`（当前活跃独占借用）；
     - 约束：返回类型不借用局部栈变量、无跨循环块生命周期合并、无高阶闭包捕获；任何违反立即无副作用回退 NLL。
   - 同步向 `tcx.kfrc_dod.borrowck_facts` 发射完整 Pillar 3 `BorrowckSemanticFacts`（`AliasDomainTag` / `ValueFactCompact` / `deref_arg_bytes`）。
3. **直连 `kfrc-cfg` + `kfrc-object`（融入 Go GCShape 与 Swift SIL 实践）**：
   - 将 `kfrc-cfg-backend/crates/rustc_codegen_kfrc/src/dod_bridge.rs` 从仅传提示升级为 **SoA-MIR 直接降级到 `kfrc-cfg` IR**（消除中间 `rustc_codegen_ssa` 抽象适配层开销）。
   - **借鉴 Go GCShape Stenciling（分级泛型擦除）**：在 `-O0` 开发构建中将 Pillar 4（同形泛型擦除）激进拓展至所有指针/引用/等宽布局类型（如 `Vec<*const T>`、`Option<&T>` 共享一份机器码），直接削减 **30%–50%** 单态化与代码生成函数数；在 `-O2` 发布构建中仅保留零成本无损擦除，严守 Rust 零成本抽象承诺。
   - **借鉴 Swift SIL 高阶语义优化**：在 MIR → `kfrc-cfg` 边界持续强化 Pillar 1（Lazy Mono）、Pillar 5（Semantic Ops 边界消除）、Pillar 6（`-C panic=abort` 零 unwind 块）与 Pillar 7（封闭世界 CHA 去虚化），把所有高级类型与所有权事实在前端直接消解完毕。

---

## 3.5 外部编译器最佳实践吸收矩阵与 Rust 语义红线

| 借鉴来源 | 吸收机制 | 在 Tier 2 中的落地点 |
| :--- | :--- | :--- |
| **Oxc** | 256B 分发表 Lexer + `oxc_allocator` 零 `Drop` Arena + `size_of <= 16B` 红线 | 子系统 A（`rustc_kfrc_frontend`） |
| **`rust-analyzer`** | `ItemTree` 跳过 `{ ... }` 函数体 + `ra_ap_parser` 借壳换芯（弃 `rowan`） | 子系统 A/B（大幅缩短 M3/M4 工期） |
| **Zig** | `MultiArrayList` 热冷数组分离（`Span` 剥离出热路径） | 子系统 A（`FlatExprHot` / `FlatExprCold`） |
| **Go** | Unified IR 索引按需解码 + GCShape 同形擦除 + 后台/退出零同步析构 | 子系统 D/E（`StdSnapshot` / Pillar 4 / 异步 Drop） |
| **Swift** | Explicit Modules 接口/实现隔离 + SIL 高阶语义事实直传 | 子系统 D/E（`WorkspaceCtxt` / Pillar 5 & 7） |

> [!WARNING]
> **绝不能盲目照搬的 3 条 Rust 语义红线**：
> 1. **禁止照搬 Zig 的纯声明级惰性 Sema**：Rust 规范要求未被调用的私有函数也必须执行完整 typeck/borrowck 并报错；惰性只允许用于**单态化与代码生成（Pillar 1）**以及语义等价的纯字面量常量表合成。
> 2. **禁止照搬 Go 的无宏单遍解析**：Rust 允许宏生成新 `mod`/`impl`；必须走 **95% 无宏静态并行快路径 + 5% 含宏模块动态补扫**。
> 3. **禁止在 `-O2` 照搬 Swift 默认全动态 Witness Table**：激进形状擦除仅限 `-O0` 与等布局零成本场景，`-O2` 热路径保持完整单态化内联。

---

## 4. 100% 语义等价性与防回归验证机制

> [!CAUTION]
> 替换 `rustc` 内部骨架最大的工程风险是**隐蔽的语义漂移（误接受非法代码或错误单态化）**。必须从第一天建立双轨验证防线：

1. **三层自动化门禁**：
   - **Shadow Diff 模式（`-Z kfrc-shadow-verify`）**：在 CI 中对同一 crate 同时运行 Stock 路径与 Flat-SoA 路径，逐项比对 `Res`、`TypeckResults`、`ConstValue`、`Borrowck` 错误码集合与最终可执行文件输出。
   - **官方 `rustc` UI 测试子集**：引入 `tests/ui/{borrowck,typeck,consts,macros,coherence}` 中 3000+ 正/负用例作为每 PR 必过门禁（负用例错误码必须 100% 匹配）。
   - **生态大 crate 压力集**：除 10-crate 基准外，纳入 `serde`、`syn`、`tokio`、`regex`、`clap` 验证复杂 proc-macro、复杂 trait bound 与生命周期场景（任何不支持的特性必须无损回退 Stock 路径）。

---

## 5. 分阶段实施路线图（28–36 周）

| 阶段 | 周期 | 核心工作 | 交付物与验收目标（10-crate Full `-O0`） |
| :--- | :---: | :--- | :--- |
| **M0：后端切换 & 联调** | 3–4 周 | 将 `rustc_codegen_kfrc --features kfrc-dod-fork` 正式编入 `Shomvel/rustc` stage1；跑通 10-crate 与 `std` 测试 | Full `-O0`: **1181 ms → ~520 ms (3.9×)**；0 语义回归 |
| **M1：`StdSnapshot` + 零 `.rmeta` `WorkspaceCtxt`** | 4–5 周 | 19 个 std `CrateMetadata` 常驻共享；`WorkspaceMemoryGraph` 内存直传跨 crate 签名；异步 drop `GlobalCtxt` | Full `-O0`: **~520 ms → ~310 ms (6.5×)**；FE: **~380 ms** |
| **M2：`DefIndex` 连续 Slab + 零 `DepGraph`** | 5–6 周 | 6 大高频只读 Query 切为无锁 `AtomicPtr` Slab；冷编译关闭 `DepGraph`；预索引 `std` coherence 桶 | Full `-O0`: **~310 ms → ~210 ms (9.6×)**；FE: **~240 ms** |
| **M3：并行 SIMD Lex/Parse + 内置 Derive + `macro_rules!` VM** | 6–8 周 | 新建 `rustc_kfrc_frontend` 替换前端词法/语法/常用宏，Shadow Diff 验证 100% 等价 | Full `-O0`: **~210 ms → ~130 ms (15.6×)**；FE: **~135 ms** |
| **M4：并行 Resolver + Bypass THIR + Layer-2 Borrowck** | 6–8 周 | 并行函数体解析；常规函数跳过 THIR 直降 SoA-MIR；Borrowck 快路径达 70% 覆盖率 | Full `-O0`: **~130 ms → ~85 ms (23.8×)**；FE: **~85 ms** |
| **M5：跨 Crate 流水线调度 + `kfrc-cfg` 直连调优** | 4–5 周 | 8T 跨 crate + 函数级混合调度；`kfrc-object` 内存直出链接；全量 UI 测试与生态 crate 收敛 | Full `-O0`: **~60–95 ms (21×–34×)**；FE: **~65–110 ms** |

---

## 6. 主要风险与应对策略

| 风险 | 影响 | 缓解策略 |
| :--- | :--- | :--- |
| `rustc_hir_typeck` 与 `hir::Expr` 耦合过深，适配层产生二次拷贝抵消收益 | M3/M4 收益缩水 30%+ | 不做“Flat-AST → 完整 `rustc_hir` 重建”；先让 `rustc_kfrc_frontend` 直接输出紧凑 Arena 布局的 HIR，优先砍掉 `TokenStream`/`AST`/串行 parse/derive，再逐步解耦 `typeck` |
| Proc-macro 依赖完整 `TokenStream` 与 Span 卫生信息 | 含 `serde_derive` 等大 crate 回退 | 内置高频标准 derive；对自定义 proc-macro 仅在 `#[proc_macro]` 边界局部转换 token 切片并复用常驻 proc-macro worker |
| `StdSnapshot` 跨 session 复用引发 `Ty<'tcx>` 生命周期/地址混淆 | 偶发 UAF 或跨编译污染 | `StdSnapshot` 严格只存与 `'tcx` 无关的原始解码表、`DefKey`、`TraitImplIndex` 与 `CompactTy`（`u32` ID），绝不跨 session 泄露 arena 裸指针 |
| Layer-2 Borrowck 漏报 `&mut` 别名冲突（E0499/E0502） | 健全性破坏 | 任何存在重借用、多处可变借用、闭包捕获或生命周期返回的函数一律立即回退 stock NLL，宁可漏加速绝不漏报错 |
