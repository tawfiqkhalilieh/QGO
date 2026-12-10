# QGo (`.qg`) — High-Level Statically-Typed Quantum Programming Language

QGo is a Go-inspired, statically-typed, self-hosting quantum programming language implemented in Rust with **zero external Cargo dependencies**. It enforces quantum physics invariants at compile time (No-Cloning disjoint aliasing, branch-sensitive No-Leaked-Ancilla, Linear Type Ownership, active conjugation mutation guards, `qfree` / `unitary` / `hybrid` purity hierarchy, and automatic `defer adj` ancilla uncomputation) and compiles ahead-of-time to **OpenQASM 3.0 & 2.0**, **QIR (LLVM IR Base & Adaptive Profiles)**, **Quantinuum HUGR v1**, and **Native Executables** (`--target=rs` / `--target=native`).

---

## Installation

Install `qgo` and its standard library (`std/*.qg`) into `~/.qgo` (or `%USERPROFILE%\.qgo` on Windows) and automatically add `qgo` to your `PATH` (no `sudo`/Administrator privileges required):

### Linux & macOS
```bash
curl -fsSL https://raw.githubusercontent.com/tawfiqkhalilieh/QGO/main/scripts/install.sh | sh
```
Or from a local checkout:
```bash
./scripts/install.sh
```
Reload your shell (or open a new terminal) and verify:
```bash
. "$HOME/.qgo/env"
qgo --version
```

### Windows (PowerShell)
```powershell
irm https://raw.githubusercontent.com/tawfiqkhalilieh/QGO/main/scripts/install.ps1 | iex
```
Or from a local checkout:
```powershell
.\scripts\install.ps1
```

### Uninstalling
- **Linux / macOS**: `./scripts/uninstall.sh` (or `curl -fsSL https://raw.githubusercontent.com/tawfiqkhalilieh/QGO/main/scripts/uninstall.sh | sh`)
- **Windows (PowerShell)**: `.\scripts\uninstall.ps1`

---

## Documentation Suite (`docs/`)

- [**Documentation Hub (`docs/INDEX.md`)**](./docs/INDEX.md) — Overview, CLI quickstart, and animated quantum memory gallery.
- [**Formal Language Specification (`docs/LANGUAGE_SPEC.md`)**](./docs/LANGUAGE_SPEC.md) — Lexical rules, Go ASI, linear quantum types, purity tiers, `defer adj`, `ctrl`/`adj`, quantum conditionals, built-ins, and EBNF grammar.
- [**Quantum Memory Model (`docs/QUANTUM_MEMORY_MODEL.md`)**](./docs/QUANTUM_MEMORY_MODEL.md) — Linear quantum wire lifecycle, Physical Qubit Pool / Ancilla Recycling Allocator, Classical Tri-Color Mark-and-Sweep GC, reduced density matrix purity $\text{Tr}(\rho_q^2)$, Bloch vector telemetry, Pass 3.2 `ctrl`-conjugation optimization, and annotated memory GIF walkthroughs.
- [**Standard Quantum Algorithms Guide (`docs/ALGORITHMS_GUIDE.md`)**](./docs/ALGORITHMS_GUIDE.md) — Mathematical & code walkthrough of all 13 verified quantum algorithms & memory benchmarks in `std/` with embedded animated memory GIFs.
- [**Compiler & Runtime Architecture (`docs/COMPILER_ARCHITECTURE.md`)**](./docs/COMPILER_ARCHITECTURE.md) — Deep dive into the 11 Rust crates, HIR/MIR/Opt passes, codegen backends, simulators, and 3-stage self-hosting bootstrap compiler.

---

## Animated Quantum Memory Preview (`qgo viz`)

![Grover Search Quantum Memory Evolution](./docs/gifs/grover_memory.gif)

![Cuccaro Arithmetic Conditional Memory Evolution](./docs/gifs/cuccaro_arith_memory.gif)

![Physical Qubit Pool & Ancilla Recycling Memory Evolution](./docs/gifs/ancilla_pool_recycling_memory.gif)

---

## Workspace Architecture (13 Crates, Zero External Dependencies)

- `crates/qgo_span` — Source spans, file IDs, string interning, JSON/ANSI-colored Ariadne-style terminal diagnostics with fix suggestions.
- `crates/qgo_lexer` — Tokenizer with Go Automatic Semicolon Insertion (ASI), comment/trivia preservation, octal/hex/binary/Unicode literals & escapes.
- `crates/qgo_syntax` — AST nodes (const/type generics, methods, interfaces, type aliases, closures, `switch`, `for range`, `map`, tuples, negative controls), recursive-descent + Pratt parser, and comment-preserving idempotent `qgo fmt`.
- `crates/qgo_pkg` — Package manifest (`qgo.toml`), multi-file package loading, recursive transitive import resolver with cycle detection (`E0501`), missing-package errors (`E0502`), Go-style exported visibility enforcement (`E0503`), and FNV-1a build fingerprinting.
- `crates/qgo_hir` — Lexical scope stack, full static type checking (`E0309`–`E0314`), const-generic & higher-order oracle monomorphization, purity hierarchy checker (`qfree` < `unitary` < `hybrid`), Disjoint Aliasing (`E0400`), branch-sensitive No-Leaked-Ancilla (`E0401`), Linear Move (`E0402`), active conjugation guard (`E0404`), and transitive linear struct tracking.
- `crates/qgo_mir` — Mid-Level Quantum IR (`MirStmt::Conjugate`, structural `adj` inversion, Pass 3.2 `ctrl`-conjugation theorem, loop unrolling) AND Unified Hybrid Quantum-Classical SSA CFG IR (`qgo_mir::hybrid`).
- `crates/qgo_opt` — Polynomial-time $O(n)$ quantum comparators, modular adders, multipliers, Cuccaro & Draper adders, multi-control V-chain decomposition, exact 7-T Clifford+T synthesis, commutation-aware peephole & rotation fusion, CFG-aware Pass 4.5 Physical Ancilla Pool Recycling, DAG critical-path resource estimator, and fault-tolerant surface-code estimator.
- `crates/qgo_transpile` — Hardware topology models (`linear`, `grid`, `all-to-all`), native gate basis translation, and SABRE lookahead SWAP router.
- `crates/qgo_codegen_qasm` — OpenQASM 3.0 & OpenQASM 2.0 emitters.
- `crates/qgo_codegen_qir` — LLVM 17+/23 opaque-`ptr` QIR Base & Adaptive Profile emitters (validated via `llvm-as`), genuine Quantinuum HUGR v1 linear dataflow graph emitter, and AOT Rust/Native codegen (`emit_rust_aot`) with real RAII Tri-Color Mark-and-Sweep GC.
- `crates/qgo_sim` — Multi-threaded `StatevectorSim` (`std::thread::scope`, seeded `Xoshiro256++` Born-rule shots, Pauli expectation values, Parameter-Shift & Fast Adjoint variational autodiff), bit-packed `StabilizerSim` (512+ qubits), `DensityMatrixSim` & Monte-Carlo `NoiseModel`, `MpsSim` tensor-network simulator (60+ qubits), `HybridExecutor`, `NetRuntime` (TCP/TLS 1.2/1.3/HTTP), `ClassicalHeapGC` (Dijkstra tri-color write barriers), `QGoVM` (goroutines, channels, `select`, `panic`/`recover`), and `qgo_sim::viz` (GIF89a, SVG circuits, step debugger).
- `crates/qgo_lsp` — Full JSON-RPC 2.0 Language Server (`--stdio`) with live diagnostics, hover with static quantum resource counts, go-to-definition, completion, `E0401` quick-fix code actions, document symbols, and formatting.
- `crates/qgo_driver` — End-to-end compiler driver, interactive `qgo repl`, pluggable Local & Cloud QPU REST providers (`IonQ`, `IBM Quantum`, `Azure Quantum`), project-mode `qgo.toml` discovery, and `qgo` CLI (`init`, `check`, `build`, `run`, `test`, `estimate`, `debug`, `doc`, `viz`, `fmt`, `repl`, `lsp`).
- `std/` — 29 verified standard library modules: 13 algorithm & memory benchmarks + 16 reusable classical, networking, systems, and generic quantum packages (`math`, `slices`, `testing`, `errors`, `strings`, `json`, `os`, `time`, `crypto`, `net`, `http`, `q_qft`, `q_grover`, `q_arith`, `q_chem`, `q_opt`).
- `selfhost/qgo_compiler.qg` — Self-hosting QGo compiler written in QGo itself, verified via a 3-stage bootstrap fixed point (`Stage 0 -> Stage 1 -> Stage 2 == Stage 3`).
- `editors/vscode/` — VS Code extension with TextMate grammar + TypeScript LSP client wired to `qgo lsp --stdio`.

---

## Quick Start

```bash
# Run the full workspace test suite (all crates, all 12 std algorithms, 10 animated GIFs, and 3-stage self-hosting bootstrap)
cargo test --workspace

# Compile Grover's search algorithm to OpenQASM 3.0
cargo run -p qgo_driver -- build std/grover.qg --target=qasm

# Compile to QIR (LLVM IR Adaptive Profile)
cargo run -p qgo_driver -- build std/grover.qg --target=qir

# Estimate quantum resources (logical qubits, ancillas, Toffoli count, T-count, depth)
cargo run -p qgo_driver -- estimate std/grover.qg --synth-mode=width

# Simulate and run all unit tests on StatevectorSim, StabilizerSim, and QGoVM
cargo run -p qgo_driver -- test std/shor.qg

# Generate an animated GIF illustrating quantum memory evolution
cargo run -p qgo_driver -- viz std/grover.qg GroverSearch3Qubit -o docs/gifs/grover_memory.gif

# Compile the self-hosting QGo compiler (`selfhost/qgo_compiler.qg`) into a native executable
cargo run -p qgo_driver -- build selfhost/qgo_compiler.qg --target=native -o /tmp/qgo_selfhost
/tmp/qgo_selfhost test
```
