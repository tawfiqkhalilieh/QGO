# QGo Compiler & Runtime Architecture

The QGo compiler is architected as a modular **13-crate zero-external-dependency** Rust workspace ([`Cargo.toml`](../Cargo.toml)) paired with a self-hosting compiler written in QGo itself ([`selfhost/qgo_compiler.qg`](../selfhost/qgo_compiler.qg)).

---

## 1. End-to-End Compilation Pipeline

```mermaid
flowchart TD
    SRC["Source File (.qg) + qgo.toml"] --> LEX["Stage 0: qgo_lexer\nZero-Dep Tokenizer + Trivia + Go ASI Filter"]
    LEX --> SYN["Stage 1: qgo_syntax\nRecursive-Descent & Pratt Parser + Idempotent qgo fmt"]
    SYN --> PKG["Stage 1.5: qgo_pkg\nManifests, Multi-File Imports, Cycle (E0501) & Visibility (E0503)"]
    PKG --> HIR["Stage 2: qgo_hir\nMonomorphization, Interfaces (E0315), Purity & Quantum Linearity (E0400-E0405)"]
    HIR --> MIR["Stage 3: qgo_mir\nQuantum MIR (Conjugate, Ctrl-Skip, Adjoint) + Hybrid SSA CFG IR"]
    MIR --> OPT["Stage 4: qgo_opt\nO(n) Comparators, Clifford+T, Ancilla Recycling, Surface-Code Estimator"]
    OPT --> TR["Stage 4.5: qgo_transpile\nDevice Topologies & SABRE Lookahead SWAP Router"]
    TR --> QASM["Stage 5A: qgo_codegen_qasm\nOpenQASM 3.0 & 2.0 Emitter"]
    TR --> QIR["Stage 5B: qgo_codegen_qir\nLLVM 17+/23 Opaque-ptr QIR Base/Adaptive + HUGR v1 + Native Rust AOT"]
    OPT --> SIM["Stage 6: qgo_sim\nParallel Statevector + 512q Stabilizer + DensityMatrix + MPS + Autodiff + QGoVM"]
```

---

## 2. Workspace Crate Breakdown

| Crate | Path | Responsibility |
| :--- | :--- | :--- |
| **`qgo_span`** | [`crates/qgo_span`](../crates/qgo_span/src/lib.rs) | Byte spans (`Span`), multi-file `SourceMap`, string interning, and ANSI/JSON Ariadne-style diagnostic rendering with fix suggestions. |
| **`qgo_lexer`** | [`crates/qgo_lexer`](../crates/qgo_lexer/src/lib.rs) | Zero-dependency tokenizer with comment trivia preservation, octal/hex/Unicode literals, concurrency tokens (`go`, `chan`, `select`, `<-`), and Go ASI. |
| **`qgo_syntax`** | [`crates/qgo_syntax`](../crates/qgo_syntax/src/lib.rs) | Full QGo AST (generics, closures, methods, interfaces, concurrency, negative controls), recursive-descent + Pratt parser, and comment-preserving idempotent `qgo fmt`. |
| **`qgo_pkg`** | [`crates/qgo_pkg`](../crates/qgo_pkg/src/lib.rs) | `qgo.toml` manifest parser, multi-file package loader, recursive import resolver (`E0501`/`E0502`/`E0503`), relocatable `std/` discovery, and FNV-1a `BuildCache`. |
| **`qgo_hir`** | [`crates/qgo_hir`](../crates/qgo_hir/src/lib.rs) | Const-generic & oracle monomorphization, lexical scopes, static type checking (`E0309`–`E0315`), purity hierarchy (`qfree` $\subset$ `unitary` $\subset$ `hybrid`), linear ownership (`E0400`–`E0404`), and quantum thread-escape checks (`E0405`). |
| **`qgo_mir`** | [`crates/qgo_mir`](../crates/qgo_mir/src/lib.rs) | Quantum MIR (`Conjugate`, Pass 3.2 Control-Skip, structural `adj`) AND unified Hybrid Quantum-Classical SSA CFG IR ([`hybrid.rs`](../crates/qgo_mir/src/hybrid.rs)). |
| **`qgo_opt`** | [`crates/qgo_opt`](../crates/qgo_opt/src/lib.rs) | $O(n)$ quantum comparators, modular adders, multipliers, Cuccaro/Draper adders, multi-control V-chain decomposition, 7-T Clifford+T synthesis, commutation-aware peephole optimization, CFG-aware Pass 4.5 Ancilla Recycling, and DAG + surface-code resource estimation. |
| **`qgo_transpile`** | [`crates/qgo_transpile`](../crates/qgo_transpile/src/lib.rs) | Hardware connectivity graphs (`linear`, `grid`, `all-to-all`), native basis translation, and SABRE lookahead SWAP routing. |
| **`qgo_codegen_qasm`** | [`crates/qgo_codegen_qasm`](../crates/qgo_codegen_qasm/src/lib.rs) | Standards-compliant **OpenQASM 3.0** and **OpenQASM 2.0** emitters. |
| **`qgo_codegen_qir`** | [`crates/qgo_codegen_qir`](../crates/qgo_codegen_qir/src/lib.rs) | LLVM 17+/23 opaque-`ptr` **QIR Base & Adaptive Profiles** (validated via `llvm-as`), genuine **Quantinuum HUGR v1** linear dataflow graph emitter ([`hugr.rs`](../crates/qgo_codegen_qir/src/hugr.rs)), and standalone **Native Rust AOT** ([`rust_backend.rs`](../crates/qgo_codegen_qir/src/rust_backend.rs)) with RAII Tri-Color GC, goroutines/channels, and on-demand TCP/TLS/OS/Crypto runtimes. |
| **`qgo_sim`** | [`crates/qgo_sim`](../crates/qgo_sim/src/lib.rs) | Multi-threaded `StatevectorSim` (`std::thread::scope`, Born-rule shots, Pauli expectations, Parameter-Shift & Adjoint autodiff), bit-packed 512+ qubit `StabilizerSim`, `DensityMatrixSim` + `NoiseModel`, 60+ qubit `MpsSim`, `HybridExecutor`, `NetRuntime` (TCP + dynamic `libssl` TLS 1.2/1.3 + HTTP/1.1), `ClassicalHeapGC` (Dijkstra write barriers), `QGoVM`, and GIF/SVG/step-debugger visualizer. |
| **`qgo_lsp`** | [`crates/qgo_lsp`](../crates/qgo_lsp/src/lib.rs) | Full JSON-RPC 2.0 Language Server (`--stdio`) with live diagnostics, hover static quantum resource estimates, go-to-definition, completion, `E0401` quick-fix code actions, document symbols, and formatting. |
| **`qgo_driver`** | [`crates/qgo_driver`](../crates/qgo_driver/src/lib.rs) | End-to-end driver, interactive `qgo repl`, Local & Cloud QPU REST providers (`IonQ`, `IBM Quantum`, `Azure Quantum`), project-mode CLI (`init`, `check`, `build`, `run`, `test`, `estimate`, `debug`, `doc`, `viz`, `fmt`, `repl`, `lsp`). |

---

## 3. Quantum MIR Passes & Optimization Theorems

### 3.1 Pass 3.1: `defer adj` $\to$ `MirStmt::Conjugate`
When lowering a block containing `defer adj CallExpr -> target`, `qgo_mir` absorbs the preceding forward `CallExpr` into `compute`, identifies the last statement in the enclosing block that references `target` to bound the `action` region, and emits:

```rust
MirStmt::Conjugate {
    compute: Vec<MirStmt>,
    action: Vec<MirStmt>,
    target: Option<String>,
}
```
Followed immediately by `MirStmt::QFree { reg: target, size }` so the ancilla is uncomputed and verified in $\vert 0\rangle$ before subsequent statements mutate input registers.

### 3.2 Pass 3.2: Control Distribution over Conjugation
When `ctrl(c)` is applied to `MirStmt::Conjugate { compute, action, target }`, `apply_controls_to_stmt` rewrites only `action`:

$$\Lambda_c(U^\dagger V U) \longrightarrow \text{Conjugate}\big(\text{compute}: U,\; \text{action}: \Lambda_c(V),\; \text{target}\big)$$

### 3.3 Pass 3.3: Structural Adjoint Inversion (`invert_stmts`)
When `adj` is applied to a block or function call:
1. Statement order is reversed topologically.
2. Each elementary gate is replaced by its Hermitian conjugate ($S \leftrightarrow S^\dagger$, $T \leftrightarrow T^\dagger$, $R_k(\theta) \leftrightarrow R_k(-\theta)$, $\text{Phase}(\theta) \leftrightarrow \text{Phase}(-\theta)$).
3. `Conjugate` blocks preserve self-symmetry: $(U^\dagger V U)^\dagger = U^\dagger V^\dagger U$, so `compute` is unchanged and only `action` is inverted!

### 3.4 Pass 4: Peephole Cancellation & Multi-Controlled Gate Synthesis
In [`crates/qgo_opt/src/lib.rs`](../crates/qgo_opt/src/lib.rs):
- **Adjacent Inverse Elimination**: Cancels adjacent self-inverse gates ($X, Y, Z, H, CX, CCX, \text{Swap}$) and adjoint pairs ($S\cdot S^\dagger = I$, $T\cdot T^\dagger = I$) on identical control/target wires.
- **Rotation Merging**: Fuses consecutive $R_x, R_y, R_z, \text{Phase}$ rotations on the same wire ($R_z(\alpha) R_z(\beta) \to R_z(\alpha + \beta)$) and elides zero-angle rotations ($|\alpha + \beta| < 10^{-12}$).
- **Barenco Multi-Controlled Decomposition**: Lowers $k$-controlled gates ($k \ge 3$) into standard 2-controlled Toffoli (`CCX`) cascades using either clean zeroed ancillas (`--synth-mode=depth`, $2(k-2)$ Toffolis) or borrowed dirty wires (`--synth-mode=width`, $4(k-2)$ Toffolis).

### 3.5 Pass 4.5: Physical Qubit Pool & Ancilla Recycling (`recycle_ancillas`)
In [`crates/qgo_opt/src/lib.rs`](../crates/qgo_opt/src/lib.rs):
- Performs live-range analysis over `MirStmt::QAlloc { is_ancilla: true }` and `MirStmt::QFree`.
- When an ancilla register is uncomputed via `defer adj ... -> anc` and released via `MirStmt::QFree`, `AncillaPoolRecycler` places its physical wire range into `free_pool`.
- Subsequent `QAlloc` statements with matching width are elided and rewritten to reuse the freed physical register, minimizing peak hardware qubits and reporting both `ancilla_qubits` (peak) and `recycled_ancillas` in `ResourceReport`.

---

## 4. Simulators & Verification Runtime (`qgo_sim`)

1. **`StatevectorSim` ([`crates/qgo_sim/src/lib.rs`](../crates/qgo_sim/src/lib.rs))**:
   - Exact double-precision complex $2^N$ statevector simulator supporting arbitrary multi-controlled gates, Cuccaro/Draper arithmetic, mid-circuit projective measurement, **runtime physical qubit pool recycling (`free_qubit_pool`, `release_wire`)**, and automatic ancilla uncomputation assertions (`P(|0>) >= 1.0 - 1e-12`).
2. **`StabilizerSim` ([`crates/qgo_sim/src/stabilizer.rs`](../crates/qgo_sim/src/stabilizer.rs))**:
   - Polynomial-time $O(N^2)$ Aaronson-Gottesman destabilizer/stabilizer tableau simulator ($2N \times (2N+1)$ binary symplectic matrix) for pure Clifford circuits ($H, S, S^\dagger, X, Y, Z, CX, \text{Swap}$, and Pauli measurements), including physical qubit pool recycling.
3. **`ClassicalHeapGC` ([`crates/qgo_sim/src/gc.rs`](../crates/qgo_sim/src/gc.rs))**:
   - Deterministic **Tri-Color (`White`, `Gray`, `Black`) Tracing Mark-and-Sweep Garbage Collector** for classical heap objects (`HeapObjKind::Str`, `HeapObjKind::Slice`, `HeapObjKind::Struct`) with Dijkstra-style write barriers and arena slot reuse (`free_slots`).
4. **`QGoVM` ([`crates/qgo_sim/src/vm.rs`](../crates/qgo_sim/src/vm.rs))**:
   - Full hybrid classical-quantum virtual machine executing classical structs, arrays, slices, strings, file/CLI I/O, automatic & explicit GC (`gc_collect`, `gc_live_objects`, `gc_total_swept`, `gc_live_bytes`), and embedded quantum statevector operations (`qpool_peak_qubits`, `qpool_recycled_count`) for `qgo run` and `qgo test`.
5. **Quantum Memory Tracer & GIF89a Renderer ([`crates/qgo_sim/src/viz.rs`](../crates/qgo_sim/src/viz.rs))**:
   - Pure-Rust 2D frame renderer and variable-width LZW GIF89a encoder powering `qgo viz` (tracking `POOL_RECYCLED` and `DIRTY_ANCILLAS` frame by frame).

---

## 5. Self-Hosting QGo Compiler & 3-Stage Bootstrap Fixed Point

Implemented in [`selfhost/qgo_compiler.qg`](../selfhost/qgo_compiler.qg), QGo includes a **complete self-hosting compiler written in QGo itself** (~1,050 lines of `.qg` source):
- Implements a QGo lexer/parser, HIR purity/linearity verifier, MIR `defer adj` conjugation lowerer, Pass 3.2 `ctrl`-conjugation optimizer, OpenQASM 3.0 emitter, QIR emitter, and Rust AOT code generator (`emitRustModule`).
- Verified in `test_self_hosting_compiler_vm_and_3stage_bootstrap_fixed_point` ([`crates/qgo_driver/src/lib.rs`](../crates/qgo_driver/src/lib.rs)):
  1. **Stage 0 (`qgo` in Rust)** compiles `selfhost/qgo_compiler.qg` into a native binary **`stage1_bin`**.
  2. **Stage 1 (`stage1_bin`)** compiles `selfhost/qgo_compiler.qg` into `stage2.rs` $\to$ **`stage2_bin`**.
  3. **Stage 2 (`stage2_bin`)** compiles `selfhost/qgo_compiler.qg` into **`stage3.rs`**.
  4. **Fixed-Point Verification**: `stage2.rs` and `stage3.rs` are verified **byte-for-byte identical**, proving that the QGo compiler is a true self-hosting fixed point.
