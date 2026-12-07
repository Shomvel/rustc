# Tier 3 路线 A 详细规划：全新 Clean-Slate DOD Rust 编译器（冷编译目标 50×–100×）

> [!IMPORTANT]
> **定位**：彻底跳出 `rustc` 历史包袱（5 层指针图 IR、Query Hash 引擎、单 crate 串行边界、磁盘 `.rmeta`/`.rlib`），从第 0 字节开始按**纯数据导向设计（DOD）+ 前后端一体化**构建全新 Rust 编译器（暂称 **`kfrc-rs`**），以 **M3 Pro 8–12 核冷编译 50K LOC 在 20–40 ms 内完成 Full `-O0`（相对 Stock `rustc 1T` 2029 ms 达到 50×–100×）** 为终极物理目标。

---

## 1. 第一性原理：物理吞吐上限与毫秒级预算

测试基准：10 个真实生产 crate（**~50K 编译 LOC / ~1.6 MB 有效 Rust 源码**，Apple M3 Pro 12 核 / 36 GB 统一内存）：

| 阶段 | 单核吞吐目标 | 1T 耗时预算 | **8–12T 并发耗时预算** | 关键物理约束 |
| :--- | :---: | :---: | :---: | :--- |
| 启动 + `StdImage` 加载 | mmap 零拷贝 | 0.2 ms | **0.2 ms** | 预编译只读二进制镜像（0 解码） |
| SIMD Lexer + Flat-CST/AST Parse | 350–500 MB/s | 3.5–5 ms | **0.8–1.2 ms** | 104 文件全并行，受 L2/RAM 带宽限制 |
| 宏展开（内置 Derive + `macro_rules!` VM） | 150–250 MB/s | 5–8 ms | **1.5–2.5 ms** | 无 proc-macro 时零进程通信 |
| 并行 Name Resolution + Def 索引构建 | ~5M items/s | 4–6 ms | **1.5–2.0 ms** | 两遍无锁分片哈希 |
| Typeck + DOD Trait Solver + Coherence | ~1.5–2.5M LOC/s | 18–32 ms | **5.0–9.0 ms** | **前端唯一真正不可压缩的计算核心** |
| 分层 Borrowck（Layer 0/1/2 + 位矩阵 NLL） | ~4–6M LOC/s | 8–14 ms | **2.5–4.5 ms** | 75% O(N) 位图 + 25% 紧凑矩阵 |
| SoA-MIR → `kfrc-cfg` / TPDE `-O0` 代码生成 | 150–300 MB/s IR | 15–25 ms | **3.5–6.0 ms** | 函数级零翻译直发机器码 |
| 内存直出 Mach-O/ELF + 并行重定位链接 | 1–2 GB/s | 4–7 ms | **2.0–4.0 ms** | 跳过 `ar`/`.rlib`，`wild`/`mold` 级链接 |
| 调度/同步/I/O 尾延迟（Amdahl 损耗） | — | 2 ms | **3.0–6.0 ms** | 跨 crate 依赖关键路径尾延迟 |
| **冷编译 Full `-O0` 总计** | — | **~60–100 ms**<br>**(20×–34×)** | **~20–35 ms**<br>**(58×–101× vs Stock 1T)** | 对比 Stock `rustc 1T`: **2029.5 ms** |

> [!TIP]
> **为什么只有 2 层 IR 才能逼近 100×？**
> `rustc` 把源码翻译 **5 次**（`Bytes → TokenStream → AST → HIR → THIR → MIR → LLVM IR → MachineCode`），每次都做全图内存分配和随机指针追逐。`kfrc-rs` 将其压缩为 **2 层连续 `u32` 数组**：
> `Bytes → Flat-HIR-SoA (u32) → Typed-SoA-MIR (u32) → MachineCode`（中间不建 AST 指针树、不建 THIR、不建 LLVM IR、不写 `.rmeta`）。

---

## 2. 端到端架构与跨 Crate 流水线

```mermaid
flowchart LR
    subgraph MEM ["零解析常驻层"]
        STD["StdImage.kfrc (mmap 只读二进制: core/alloc/std 扁平表)"]
        WS["Workspace 文件集 (io_uring / kqueue 批量预读)"]
    end

    subgraph IR1 ["Layer 1: Flat-HIR-SoA (纯 u32 数组)"]
        L1["SIMD Lex + 并行直出 Flat-HIR"]
        L2["内置 Derive + macro_rules! 字节码 VM"]
        L3["并行 Name Resolve + Item 签名就绪"]
        L1 --> L2 --> L3
    end

    subgraph IR2 ["Layer 2: Typed-SoA-MIR (按函数独立 Slab)"]
        T1["并行 Typeck + 倒排索引 Trait Solver"]
        T2["分层 Borrowck (75% 位图 + 25% Bit-Matrix Polonius)"]
        T3["零拷贝发布 SemanticFacts (Pillar 2/3/5/6/7)"]
        T1 --> T2 --> T3
    end

    subgraph CG ["一体化代码生成与链接 (零 IR 翻译)"]
        B1["-O0: TPDE / Copy-and-Patch 单遍机器码发射"]
        B2["-O2: kfrc-cfg 优化后端 (消费 SemanticFacts)"]
        LINK["并行内存链接器 (kfrc-object + 并行重定位)"]
        B1 --> LINK
        B2 --> LINK
    end

    MEM --> IR1
    L3 -->|"签名就绪立即解锁下游 Crate!"| IR1
    L3 --> IR2
    T3 --> B1
    T3 --> B2
```

```mermaid
sequenceDiagram
    participant Sched as 工作窃取调度器 (8–12T)
    participant Up as 上游 Crate (e.g. memchr)
    participant Down as 下游 Crate (e.g. aho-corasick)
    participant Link as 并行链接器

    Sched->>Up: T=0ms 并行 Parse + Resolve + 收集 Item 签名
    Note over Up: T=3ms 签名冻结 (写入全局只读 DefSlab)
    Up-->>Down: T=3ms 立即通知下游：无需等待上游函数体与代码生成！
    par 真正跨 Crate 并发
        Sched->>Up: T=3..14ms 并行 Typeck -> Borrowck -> TPDE/kfrc-cfg 发射函数机器码
        Sched->>Down: T=3..18ms 并行 Parse -> Resolve -> Typeck -> 发射函数机器码
    end
    Up->>Link: 函数字节流就绪 (零磁盘 .rlib)
    Down->>Link: 函数字节流就绪
    Link-->>Sched: T=22ms 并行重定位输出最终可执行文件
```

---

## 3. 七大核心模块数据结构与技术蓝图

### 模块 1：Workspace-First 模型与零解析 `StdImage`（吸收 Go Unified IR & Swift Explicit Modules）

彻底抛弃“每个 crate 启动一个 `rustc` 进程 + 解码 19 个 `.rmeta`”的模式：
- **`StdImage.kfrc` 索引化自包含二进制快照**：
  - 安装工具链时一次性把 `core`/`alloc`/`std` 编译为**内存页对齐的只读扁平二进制文件**（内部全用相对偏移 `u32` 而非指针），并吸收 **Go Unified IR** 设计：文件头携带扁平符号偏移索引表，每条导出定义**自包含其传递依赖的类型闭包**。
  - 编译启动时直接 `mmap(PROT_READ, MAP_PRIVATE)`，内部数组直接强转为 `&[DefHeader]`、`&[TypeNode]`、`&[TraitImplEntry]`；未被引用的 95% `std` 符号**连内存页都不触碰（0 page fault、0 反序列化、启动 < 0.2 ms）**。
- **借鉴 Swift Explicit Modules 的接口/实现边界 + 全局统一 `DefId(u32)`**：
  - `[crate_id: 10 bits | item_idx: 22 bits]`（支持单 workspace 最多 1024 crate、每 crate 400 万 item），彻底消除 `CrateNum + DefIndex` 查表映射；每个 crate 严格区分只读 `InterfaceView`（签名/布局/Trait 约束）与 `BodySlab`（函数体实现），实现零阻塞跨 crate 流水线。

---

### 模块 2：SIMD Lexer + 单遍直出 `Flat-HIR-SoA`（吸收 Oxc / Zig `ZIR` / `rust-analyzer`）

不做“先建完整 CST/AST 再 Lower 到 HIR”的双倍分配：
- **Oxc 级 Lexer + `ra_ap_parser` 借壳换芯 + `ItemTree` 两级解耦**：
  - Lexer 采用 **Oxc 256 字节分发表（`[fn(&mut Lexer); 256]`）+ NEON/AVX2 向量扫描**，输出紧凑 8B `Token` 数组。
  - 初期直接复用 **`rust-analyzer` (`ra_ap_parser`) 完整 Rust 2021/2024 语法状态机**，但**彻底抛弃面向 IDE 的 `rowan` 红绿树**，把语法事件流直接写入无指针 `FlatHirSlab`（省去 4–6 个月从零踩坑全量 Rust 语法）。
  - 借鉴 **`rust-analyzer` `ItemTree`**：先线性扫括号跳过所有 `{ ... }` 函数体产出顶层声明骨架，随即把全部函数体打散给 8–12 个核并行解析与降级（语法糖 `for`/`while let`/`?`/`if let` 在解析期线性直降，省去整层 AST 分配）。
- **借鉴 Zig `MultiArrayList` 热冷分离 + `ZIR` 文件级独立性 + `oxc_allocator` 零 `Drop`**：
  - 每个文件完全无跨文件上下文依赖地并行产出紧凑 **`FileHirBlob`**（类似 Zig `ZIR`），文件级天然可并行、可增量复用。
  - 所有节点放入线程局部 **`oxc_allocator` 单向 Bump Arena**（0 逐节点 `Drop`，后台整块归零回收），并通过编译期静态断言死守 **≤ 16B 节点红线**：
    - `nodes_tag: Vec<u8>`（热遍历只扫 tag 数组时 L1 命中率极高）
    - `nodes_data: Vec<[u32; 3]>`（12B 热载荷）
    - `nodes_span: Vec<u64>`（冷数据彻底分离！**仅报错和 debuginfo 时才碰 `nodes_span`，正常编译路径零缓存污染**）
- **宏系统分层**：
  - 95% 场景（标准 `#[derive]` + `macro_rules!`）在内置字节码 VM 内并行执行，零进程切换；
  - 5% 自定义 proc-macro 通过持久化共享内存 RingBuffer 与长驻 proc-macro worker 通信（同一 workspace 内多个 crate 共享已加载 proc-macro 实例）。

---

### 模块 3：DOD Trait Solver 与统一 `InternPool`（吸收 Zig `InternPool` & 规避 Swift 推断陷阱）

这是 Rust 编译器最难也是最决定正确性与上限的核心：
- **遵循官方新一代 Trait Solver 规范（`rustc_next_trait_solver` 算法语义）**，但在数据表示上彻底 DOD 化：
  1. **借鉴 Zig `InternPool`：类型 + CTFE 常量统一 `u32` 驻留池**（沿用并深化当前 `rustc_kfrc_dod::compact_ty`）：
     - 打破 `rustc` 中 `Ty<'tcx>` 与 `ConstValue`/`Allocation` 分离的割裂设计，将所有规范化类型、泛型实参列表与编译期常量聚合值合入单一全局 `InternPool`，统一以 `InternId(u32)` 标识——类型判等、常量判等、泛型实例键比对全部退化为 **1 条 `u32 == u32` 指令**。
     - 基础标量（`bool`/`u8..u128`/`i8..i128`/`char`/`()`/`!`）硬编码为保留 ID `0..31`，**0 次查表**；每条记录定长 16 字节并内嵌 `TypeFlags` 位掩码（`IS_COPY | IS_FREEZE | HAS_REGION | HAS_PARAM | HAS_INFER | NEEDS_DROP`），`type_is_copy` / `has_regions` 变为 **1 条位测试指令（0.3 ns）**。
  2. **倒排位图 Impl 索引**：
     - 所有 `impl Trait for SelfTy` 按 `(TraitId, HeadTypeTag)` 组织为紧凑连续切片，附带 64-bit 布隆签名快速过滤不匹配的泛型参数，把 trait 候选枚举从哈希表扫描变成连续小切片线性扫。
  3. **规避 Swift 双向表达式推断爆炸教训 + 线程局部求解栈**：
     - 严格坚持 **Canonicalization（规范化子目标）+ 有界缓存 + 线程局部 `BumpArena` 求解栈**，杜绝 Swift 式无界双向重载约束链导致的指数级编译退化；只读查全局 `TraitImplIndex` 与 `DefSlab`，函数间 **0 锁竞争**。
  4. **Coherence 增量分桶**：
     - 只对本 workspace 新增的 `(TraitId, LocalType)` 桶做重叠检测；`std` 内部 impl 之间在构建 `StdImage` 时已证明无重叠，编译用户代码时直接跳过。

---

### 模块 4：三级分层 Borrowck + 位矩阵 Polonius/NLL

继承并在 `kfrc-rs` 中把分层 Borrowck 做到极致：
- **Layer 0（纯标量/常量表）+ Layer 1（`Copy` 聚合 + 只读入参 `&T`）+ Layer 2（单所有权 Move + 局部非逃逸 `&mut`）**：
  - 目标覆盖真实代码中 **70%–80%** 函数；纯栈上 `u64` / `[u64; 4]` 位图线性扫描，单函数耗时 **< 1 μs**。
- **Layer 3（复杂借用：紧凑 Bit-Matrix NLL / Polonius）**：
  - 彻底摒弃 `rustc_borrowck` 的 `FxHashMap` / `BTreeSet` / `SparseBitMatrix` 堆分配：
    - CFG 块编号紧凑为 `0..N_bb`，活跃度与借用点用连续 `u64` 位块矩阵（每行按 64 位对齐，NEON/AVX2 向量 OR/AND 迭代求解不动点）；
    - Region outlives 约束图用 CSR（Compressed Sparse Row）扁平数组表示，Tarjan SCC 压缩后做线性传播。
  - **同时免费产出 Pillar 3 `BorrowckSemanticFacts`**（`AliasDomain` / `NonNull` / `Dereferenceable` / 精确 `DeadAfterBB`），后端零重复分析。

---

### 模块 5：双引擎一体化后端（TPDE 单遍 `-O0` + `kfrc-cfg` `-O2`）

**核心原则：消除“前端 MIR → 后端 IR”的翻译税**。
- **SoA-MIR 直接作为后端输入**：
  - `Typed-SoA-MIR` 的每个函数就是连续的 `InstTag[]` + `InstOp[]` + `BlockOffset[]` 数组，且已自带精确的 `Layout(size, align, niche)` 和 `BorrowckSemanticFacts`。
- **路径 1：极速 `-O0` 引擎（TPDE / Copy-and-Patch 单遍发射器 + Go GCShape 同形擦除）**：
  - 面向日常 `cargo test` / `cargo run` / `cargo build` 调试循环：
  - 吸收 **Go GCShape Stenciling** 与 Pillar 4，在 `-O0` 下对所有指针/引用/等宽布局泛型共享单份机器码（减少 **30%–50%** 发射函数数）；
  - 跳过全局 SSA 重建与图着色寄存器分配，直接按 RPO 顺序单遍扫描 `Typed-SoA-MIR` → 线性扫描/固定寄存器模板发射 ARM64 / x86-64 机器码字节流，单核吞吐 **150–300 MB/s**（50K LOC 8 核仅 **3.5–6 ms**）。
- **路径 2：高性能 `-O2` 引擎（深度复用 `kfrc-cfg` + Swift SIL 高阶语义事实）**：
  - 面向发布构建与性能测试：沿用 **Swift SIL** 思路，在保留完整高级类型/所有权语义的 SoA-MIR 层直接将全部 8 大 Co-Design 支柱（Pillar 1 延迟单态化、Pillar 2 内部 ABI 无 sret 宽返回、Pillar 3 Borrowck 别名与值域事实、Pillar 4 无损零成本形状擦除、Pillar 5 语义化边界消除、Pillar 6 零 unwind 块、Pillar 7 封闭世界去虚化）零拷贝注入 `kfrc-cfg`。

---

### 模块 6：Crate 级 + 函数级混合工作窃取调度器 & 零同步析构

打破 Cargo“必须等上游 crate 完整编译并产出 `.rlib` 后，下游 crate 才能启动”的串行瀑布：
- **三类细粒度任务共存于同一全局工作窃取队列**：
  1. `ParseAndSigTask(CrateId, FileId)`（最高优先级：基于 `ItemTree` 尽快冻结接口并解锁所有下游 crate！）
  2. `CheckFnTask(CrateId, FnId)`（签名就绪后全 workspace 所有 crate 的函数体打散并行 typeck + borrowck）
  3. `CodegenFnTask(MonoItemId)`（每个函数 borrowck 通过后**立刻入队代码生成**，无需等待同 crate 其他函数！）
- **零同步内存回收（吸收 Go / Oxc）**：
  - 一次性 CLI 进程退出时直接由 OS 回收全部 `BumpArena`（0 `drop` 成本）；常驻 daemon 模式下产出可执行文件后立刻返回客户端，由后台线程异步整块归还 Arena 页。
- **效果**：即使在深链式依赖图（`A → B → C → D`）下，12 核利用率也能维持在 **85%+**，把 Amdahl 串行尾延迟压到极致。

---

### 模块 7：内存直出对象、并行链接器与 Zig 式原地修补

- 每个 `CodegenFnTask` 直接把机器码、只读常量段和重定位表写入线程局部缓冲切片，**不生成中间 `.o` 和 `.rlib` 归档文件**。
- 复用并扩展现有 `kfrc-object` crate，参考 `wild` / `mold` 设计实现**两阶段并行链接**：
  - Pass 1：并行汇总符号表与段大小，计算最终虚拟地址布局；
  - Pass 2：主线程 `mmap` 输出二进制文件，多线程并行将各函数机器码与重定位补丁直接写入最终目标文件偏移。
- **Phase 5 热增量延伸（吸收 Zig 原地二进制修补）**：在开发构建中为每个函数代码段预留轻量对齐 padding 槽位，修改单个函数体时由 `kfrc-rs` daemon 直接原地覆写目标二进制对应偏移与跳转表，使增量 edit-run 闭环进一步压缩至 **2–15 ms（200×–1000×）**。
- 50K LOC 冷编译产物的链接耗时从传统 `ar + ld` 的 80–150 ms 压至 **2–4 ms**。

---

## 3.5 外部编译器最佳实践吸收矩阵与 Rust 语义边界

| 借鉴来源 | 吸收的核心设计 | 在 `kfrc-rs` 中的落地点 |
| :--- | :--- | :--- |
| **Zig** | `MultiArrayList` 热冷分离、`ZIR` 文件独立字节码、统一 `InternPool`、原地二进制修补 | 模块 2 / 模块 3 / 模块 7 |
| **Go** | Unified IR 索引化自包含按需解码、GCShape 同形泛型擦除、进程退出/后台零同步析构 | 模块 1 / 模块 5 / 模块 6 |
| **Swift** | Explicit Modules 接口/实现边界、SIL 高阶语义优化；**规避**无界双向推断退化 | 模块 1 / 模块 3 / 模块 5 |
| **Oxc** | 256B 分发表 SIMD Lexer、`oxc_allocator` 零 `Drop` Arena、静态 `size_of <= 16B` 红线 | 模块 2 / 模块 6 |
| **`rust-analyzer`** | `ItemTree` 跳过 `{ ... }` 函数体 + 复用 `ra_ap_parser` 文法直出 `Flat-HIR-SoA` | 模块 2 / 模块 6 |

> [!CAUTION]
> **Rust 语义不可妥协的 3 条边界**：
> 1. **检查不可惰性（区别于 Zig）**：哪怕私有函数从未被调用，也必须运行完整 Typeck + Borrowck 报告编译错误；惰性仅用于**单态化与代码生成**。
> 2. **宏展开可改写作用域（区别于 Go）**：必须保留 `macro_rules!` 字节码 VM 与 proc-macro 沙箱，采用“无宏模块全并行 + 含宏模块局部固定点补扫”。
> 3. **`-O2` 零成本抽象不可妥协（区别于 Swift）**：`-O0` 允许激进 GCShape 擦除换取极速构建，`-O2` 热路径坚持完整单态化内联。

---

## 4. Rust 语言兼容性与自举策略

> [!WARNING]
> 全新重写 Rust 编译器历史上最大的死穴不是性能，而是**长尾语言特性与生态兼容性**（`core`/`std` 内部 unstable 特性、复杂 trait 递归、HRTB、GAT、async/await、unsafe 布局细节）。必须制定务实的兼容分级与逃生舱：

1. **三档兼容性里程碑**：
   - **Level 1（Core-Clean 子集）**：完整 Rust 2021/2024 语法 + 无 proc-macro 的纯库 crate（覆盖 `base64`/`httparse`/`semver`/`unicode-*`/`memchr`/`once_cell`/`smallvec`/`byteorder` 全部 10 个基准 crate）。
   - **Level 2（生产生态集）**：完整 GAT / HRTB / `async fn` 状态机降级 / `const generics` / Proc-Macro IPC Worker（覆盖 `serde`/`tokio`/`regex`/`clap`/`axum`）。
   - **Level 3（自举与官方测试集）**：编译完整 `core`/`alloc`/`std`（含 `rustc_attrs`），通过 `rust-lang/rust` 官方 UI 测试集 > 98%。
2. **混合逃生舱机制（Hybrid Fallback）**：
   - 在 Level 1→3 过渡期，构建系统允许按 crate 粒度配置回退：若依赖图中某个极老旧或深度依赖 nightly 内部特性的 crate 暂不被 `kfrc-rs` 支持，调度器自动无缝交由同机 `Shomvel/rustc` 编译为兼容对象接入最终链接，保证工程团队从第一阶段就能在真实项目中使用。

---

## 5. 分阶段实施路线图（18–30 个月）

| 阶段 | 周期 | 建议团队 | 核心工程里程碑 | 实测验收标准（10-crate 8T Full `-O0`） |
| :--- | :---: | :---: | :--- | :--- |
| **Phase 0：基座与 `StdImage`** | 3 个月 | 2–3 人 | 定义 `Flat-HIR-SoA` / `Typed-SoA-MIR` / `CompactTy` 规范；编写从 `Shomvel/rustc` 导出 `StdImage.kfrc` 的工具链 | `StdImage` 加载 < 0.5 ms；单文件 Hello World 端到端跑通 |
| **Phase 1：极速前端前半段** | 3–4 个月 | 3–4 人 | SIMD Lexer + 并行 Flat-HIR Parser + 内置 Derive + `macro_rules!` 字节码 VM + 并行 Resolver | 10-crate 全部 Parse+Expand+Resolve 完成耗时 **< 6 ms (8T)** |
| **Phase 2：DOD Typeck & Trait Solver** | 5–7 个月 | 3–4 人 | 落地基于 `rustc-next-trait-solver` 规范的 DOD 求解器 + 倒排 Impl 索引 + Coherence；引入官方类型系统 UI 测试集 | 10-crate 全部类型检查通过，FE（不含 borrowck）**< 18 ms (8T)** |
| **Phase 3：分层 Borrowck & CTFE** | 3–4 个月 | 2–3 人 | Layer 0/1/2 位图验证 + Layer 3 紧凑 Bit-Matrix NLL + Pre-THIR 常量求值器 | 10-crate 全部借用检查与负用例测试 100% 通过，FE 总计 **< 22 ms (8T)** |
| **Phase 4：TPDE / `kfrc-cfg` 后端 & 并行链接** | 3–5 个月 | 3–4 人 | SoA-MIR 直通 TPDE `-O0` 单遍发射器 + `kfrc-cfg` `-O2` + 内存并行链接器 + 跨 crate/函数混合调度 | **10-crate Full `-O0` 达 20–35 ms（58×–100× vs Stock 1T）**，全部单测 bit-exact 通过 |
| **Phase 5：生态扩张（`async`/Proc-Macro/`std` 自举）** | 4–7 个月 | 4–6 人 | `async` 协程变换、Proc-Macro 常驻沙箱、`core`/`alloc`/`std` 自举、`serde`/`tokio`/`regex` 全量通过 | 真实百万行工程冷编译稳定 **40×–80×**；热增量 **200×–1000×** |

---

## 6. 关键技术风险与决策检查点

| 风险项 | 严重度 | 根本原因 | 应对与止损设计 |
| :--- | :---: | :--- | :--- |
| **Trait Solver 语义边界无底洞** | 极高 | Rust 隐式推断顺序、coercion、auto-trait、specialization 细节极多 | 严格对齐 `rustc_type_ir` + `rustc_next_trait_solver` 形式化规则，直接复用其 trait 规则测试集而非从零拍脑袋设计语义 |
| **Proc-Macro 成为 Amdahl 新瓶颈** | 高 | `syn` + `quote` 自身解析耗时可达几十毫秒，吞噬掉编译器省下的时间 | (1) 内置主流常用 derive（`serde`、`thiserror` 风格可扩展模板）；(2) Proc-macro 进程常驻预热；(3) 跨 crate 并行执行 proc-macro |
| **单核内存带宽成为 12 核扩展瓶颈** | 中 | 过多中间表导致 L2/L3 cache miss | 严格遵守 SoA 热冷分离（`Span`/诊断信息完全脱离热路径）、定长 8B/16B 结构、每线程独立 `BumpArena` 避免跨核缓存行共享 |
| **冷启动 vs 研发周期 ROI 失衡** | 高 | Clean-slate 需 18–30 个月才具备生产可用性 | **先做 Tier 2 路线拿到 20× 实用收益并沉淀 `StdImage`、`Flat-HIR`、DOD Trait/Borrowck 和 `kfrc-cfg` 组件**，再平滑演进至 Tier 3A，避免长达两年的“黑盒无产出期” |
