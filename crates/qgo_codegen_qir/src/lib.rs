//! `qgo_codegen_qir`: Pass 5.2 QIR (Quantum Intermediate Representation) LLVM IR
//! (QIR 1.0/2.0 Base & Adaptive Profiles with opaque `ptr`) and HUGR emitter.

mod aot_net_rt;
mod aot_sys_rt;
pub mod hugr;
pub mod rust_backend;
pub use hugr::emit_hugr_v1_json;
pub use rust_backend::emit_rust_aot;

use std::collections::{BTreeSet, HashMap};
use qgo_mir::{MirFunc, MirGateKind, MirModule, MirStmt, QubitWire};
use qgo_opt::{decompose_multi_controlled, flatten_conjugates};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QirProfile {
    Base,
    Adaptive,
}

/// Emits valid LLVM IR (opaque `ptr`, compatible with LLVM 17+ / QIR 1.0 Adaptive Profile).
pub fn emit_qir_llvm(module: &MirModule) -> String {
    emit_qir_llvm_with_profile(module, QirProfile::Adaptive)
}

/// Emits LLVM IR conforming to the requested QIR profile (`Base` or `Adaptive`).
pub fn emit_qir_llvm_with_profile(module: &MirModule, profile: QirProfile) -> String {
    let mut out = String::new();
    out.push_str("; ModuleID = 'qgo_qir_module'\n");
    out.push_str(&format!("source_filename = \"{}.qg\"\n\n", module.package));
    out.push_str("%Qubit = type opaque\n");
    out.push_str("%Result = type opaque\n\n");

    // External QIR runtime and intrinsic declarations (opaque `ptr`)
    out.push_str("declare ptr @__quantum__rt__qubit_allocate()\n");
    out.push_str("declare void @__quantum__rt__qubit_release(ptr)\n");
    out.push_str("declare void @__quantum__qis__h__body(ptr)\n");
    out.push_str("declare void @__quantum__qis__x__body(ptr)\n");
    out.push_str("declare void @__quantum__qis__y__body(ptr)\n");
    out.push_str("declare void @__quantum__qis__z__body(ptr)\n");
    out.push_str("declare void @__quantum__qis__s__body(ptr)\n");
    out.push_str("declare void @__quantum__qis__s__adj(ptr)\n");
    out.push_str("declare void @__quantum__qis__t__body(ptr)\n");
    out.push_str("declare void @__quantum__qis__t__adj(ptr)\n");
    out.push_str("declare void @__quantum__qis__rx__body(double, ptr)\n");
    out.push_str("declare void @__quantum__qis__ry__body(double, ptr)\n");
    out.push_str("declare void @__quantum__qis__rz__body(double, ptr)\n");
    out.push_str("declare void @__quantum__qis__cnot__body(ptr, ptr)\n");
    out.push_str("declare void @__quantum__qis__ccx__body(ptr, ptr, ptr)\n");
    out.push_str("declare void @__quantum__qis__swap__body(ptr, ptr)\n");
    out.push_str("declare ptr @__quantum__qis__mz__body(ptr)\n");
    out.push_str("declare void @__quantum__qis__mz__body_base(ptr, ptr)\n");
    out.push_str("declare void @__quantum__qis__reset__body(ptr)\n");
    out.push_str("declare i1 @__quantum__rt__read_result(ptr)\n\n");

    for (fidx, func) in module.funcs.iter().enumerate() {
        emit_func_qir(func, fidx, profile, &mut out);
        out.push('\n');
    }

    let profile_str = match profile {
        QirProfile::Base => "base_profile",
        QirProfile::Adaptive => "adaptive_profile",
    };
    out.push_str(&format!(
        "attributes #0 = {{ \"entry_point\" \"qir_profiles\"=\"{}\" \"output_labeling_schema\"=\"schema_id\" }}\n",
        profile_str
    ));
    out.push_str("!llvm.module.flags = !{!0, !1}\n");
    out.push_str("!0 = !{i32 1, !\"qir_major_version\", i32 1}\n");
    out.push_str("!1 = !{i32 7, !\"qir_minor_version\", i32 0}\n");

    out
}

struct QirFuncEmitter<'a> {
    profile: QirProfile,
    wire_ssa: HashMap<QubitWire, String>,
    next_wire_id: usize,
    next_ssa: usize,
    next_blk: usize,
    next_res_id: usize,
    /// Maps classical variable names to their `alloca i1` stack pointer SSA name.
    cvar_slots: HashMap<String, String>,
    out: &'a mut String,
}

impl<'a> QirFuncEmitter<'a> {
    fn alloc_wire(&mut self, w: &QubitWire) -> String {
        if let Some(existing) = self.wire_ssa.get(w) {
            return existing.clone();
        }
        let id = self.next_wire_id;
        self.next_wire_id += 1;
        let ssa = match self.profile {
            QirProfile::Base => format!("inttoptr (i64 {} to ptr)", id),
            QirProfile::Adaptive => {
                let name = format!("%q_{}", self.next_ssa);
                self.next_ssa += 1;
                self.out.push_str(&format!(
                    "  {} = call ptr @__quantum__rt__qubit_allocate()\n",
                    name
                ));
                name
            }
        };
        self.wire_ssa.insert(w.clone(), ssa.clone());
        ssa
    }

    fn emit_stmts(&mut self, stmts: &[MirStmt]) {
        for stmt in stmts {
            match stmt {
                MirStmt::QAlloc { reg, size, .. } => {
                    for b in 0..(*size).max(1) {
                        let w = QubitWire::new(reg.clone(), b);
                        let _ = self.alloc_wire(&w);
                    }
                }
                MirStmt::QFree { reg, size } => {
                    for b in 0..(*size).max(1) {
                        let w = QubitWire::new(reg.clone(), b);
                        if let Some(ssa) = self.wire_ssa.remove(&w) {
                            if self.profile == QirProfile::Adaptive {
                                self.out.push_str(&format!(
                                    "  call void @__quantum__rt__qubit_release(ptr {})\n",
                                    ssa
                                ));
                            }
                        }
                    }
                }
                MirStmt::Gate {
                    kind,
                    controls,
                    targets,
                } => {
                    let mut c_ssas = Vec::with_capacity(controls.len());
                    for c in controls {
                        c_ssas.push(self.alloc_wire(c));
                    }
                    let mut t_ssas = Vec::with_capacity(targets.len());
                    for t in targets {
                        t_ssas.push(self.alloc_wire(t));
                    }
                    let Some(t0) = t_ssas.first() else { continue };

                    match (kind, c_ssas.as_slice()) {
                        (MirGateKind::H, []) => {
                            self.out.push_str(&format!("  call void @__quantum__qis__h__body(ptr {})\n", t0));
                        }
                        (MirGateKind::X, []) => {
                            self.out.push_str(&format!("  call void @__quantum__qis__x__body(ptr {})\n", t0));
                        }
                        (MirGateKind::X, [c0]) => {
                            self.out.push_str(&format!(
                                "  call void @__quantum__qis__cnot__body(ptr {}, ptr {})\n",
                                c0, t0
                            ));
                        }
                        (MirGateKind::X, [c0, c1]) => {
                            self.out.push_str(&format!(
                                "  call void @__quantum__qis__ccx__body(ptr {}, ptr {}, ptr {})\n",
                                c0, c1, t0
                            ));
                        }
                        (MirGateKind::Y, []) => {
                            self.out.push_str(&format!("  call void @__quantum__qis__y__body(ptr {})\n", t0));
                        }
                        (MirGateKind::Z, []) => {
                            self.out.push_str(&format!("  call void @__quantum__qis__z__body(ptr {})\n", t0));
                        }
                        (MirGateKind::S, []) => {
                            self.out.push_str(&format!("  call void @__quantum__qis__s__body(ptr {})\n", t0));
                        }
                        (MirGateKind::Sdg, []) => {
                            self.out.push_str(&format!("  call void @__quantum__qis__s__adj(ptr {})\n", t0));
                        }
                        (MirGateKind::T, []) => {
                            self.out.push_str(&format!("  call void @__quantum__qis__t__body(ptr {})\n", t0));
                        }
                        (MirGateKind::Tdg, []) => {
                            self.out.push_str(&format!("  call void @__quantum__qis__t__adj(ptr {})\n", t0));
                        }
                        (MirGateKind::Rx(theta), []) => {
                            self.out.push_str(&format!(
                                "  call void @__quantum__qis__rx__body(double {:.8e}, ptr {})\n",
                                theta, t0
                            ));
                        }
                        (MirGateKind::Ry(theta), []) => {
                            self.out.push_str(&format!(
                                "  call void @__quantum__qis__ry__body(double {:.8e}, ptr {})\n",
                                theta, t0
                            ));
                        }
                        (MirGateKind::Rz(theta) | MirGateKind::Phase(theta), []) => {
                            self.out.push_str(&format!(
                                "  call void @__quantum__qis__rz__body(double {:.8e}, ptr {})\n",
                                theta, t0
                            ));
                        }
                        (MirGateKind::Swap, []) if t_ssas.len() >= 2 => {
                            self.out.push_str(&format!(
                                "  call void @__quantum__qis__swap__body(ptr {}, ptr {})\n",
                                t_ssas[0], t_ssas[1]
                            ));
                        }
                        _ => {
                            // Unreachable after `decompose_multi_controlled`
                        }
                    }
                }
                MirStmt::Measure { qubit, dst_var } => {
                    let q_ssa = self.alloc_wire(qubit);
                    match self.profile {
                        QirProfile::Base => {
                            let rid = self.next_res_id;
                            self.next_res_id += 1;
                            self.out.push_str(&format!(
                                "  call void @__quantum__qis__mz__body_base(ptr {}, ptr inttoptr (i64 {} to ptr))\n",
                                q_ssa, rid
                            ));
                        }
                        QirProfile::Adaptive => {
                            let res_ssa = format!("%res_{}", self.next_ssa);
                            self.next_ssa += 1;
                            let bit_ssa = format!("%bit_{}", self.next_ssa);
                            self.next_ssa += 1;
                            self.out.push_str(&format!(
                                "  {} = call ptr @__quantum__qis__mz__body(ptr {})\n",
                                res_ssa, q_ssa
                            ));
                            self.out.push_str(&format!(
                                "  {} = call i1 @__quantum__rt__read_result(ptr {})\n",
                                bit_ssa, res_ssa
                            ));
                            if let Some(slot) = self.cvar_slots.get(dst_var) {
                                self.out.push_str(&format!(
                                    "  store i1 {}, ptr {}\n",
                                    bit_ssa, slot
                                ));
                            }
                        }
                    }
                }
                MirStmt::Reset { qubit } => {
                    let q_ssa = self.alloc_wire(qubit);
                    self.out.push_str(&format!(
                        "  call void @__quantum__qis__reset__body(ptr {})\n",
                        q_ssa
                    ));
                }
                MirStmt::ClassicalIf {
                    cond_var,
                    then_body,
                    else_body,
                } if self.profile == QirProfile::Adaptive => {
                    let bid = self.next_blk;
                    self.next_blk += 1;
                    let cond_ssa = format!("%cond_{}", self.next_ssa);
                    self.next_ssa += 1;
                    if let Some(slot) = self.cvar_slots.get(cond_var) {
                        self.out.push_str(&format!(
                            "  {} = load i1, ptr {}\n",
                            cond_ssa, slot
                        ));
                    } else {
                        self.out.push_str(&format!("  {} = add i1 0, 0\n", cond_ssa));
                    }
                    let then_lbl = format!("if.then.{}", bid);
                    let else_lbl = format!("if.else.{}", bid);
                    let end_lbl = format!("if.end.{}", bid);
                    self.out.push_str(&format!(
                        "  br i1 {}, label %{}, label %{}\n",
                        cond_ssa, then_lbl, else_lbl
                    ));
                    self.out.push_str(&format!("{}:\n", then_lbl));
                    self.emit_stmts(then_body);
                    self.out.push_str(&format!("  br label %{}\n", end_lbl));
                    self.out.push_str(&format!("{}:\n", else_lbl));
                    self.emit_stmts(else_body);
                    self.out.push_str(&format!("  br label %{}\n", end_lbl));
                    self.out.push_str(&format!("{}:\n", end_lbl));
                }
                MirStmt::While { cond_var, body } if self.profile == QirProfile::Adaptive => {
                    let bid = self.next_blk;
                    self.next_blk += 1;
                    let cond_lbl = format!("while.cond.{}", bid);
                    let body_lbl = format!("while.body.{}", bid);
                    let end_lbl = format!("while.end.{}", bid);
                    self.out.push_str(&format!("  br label %{}\n", cond_lbl));
                    self.out.push_str(&format!("{}:\n", cond_lbl));
                    let cond_ssa = format!("%wcond_{}", self.next_ssa);
                    self.next_ssa += 1;
                    if let Some(slot) = self.cvar_slots.get(cond_var) {
                        self.out.push_str(&format!(
                            "  {} = load i1, ptr {}\n",
                            cond_ssa, slot
                        ));
                    } else {
                        self.out.push_str(&format!("  {} = add i1 0, 0\n", cond_ssa));
                    }
                    self.out.push_str(&format!(
                        "  br i1 {}, label %{}, label %{}\n",
                        cond_ssa, body_lbl, end_lbl
                    ));
                    self.out.push_str(&format!("{}:\n", body_lbl));
                    self.emit_stmts(body);
                    self.out.push_str(&format!("  br label %{}\n", cond_lbl));
                    self.out.push_str(&format!("{}:\n", end_lbl));
                }
                _ => {}
            }
        }
    }
}

fn collect_classical_vars(stmts: &[MirStmt], out: &mut BTreeSet<String>) {
    for s in stmts {
        match s {
            MirStmt::Measure { dst_var, .. } => {
                out.insert(dst_var.clone());
            }
            MirStmt::ClassicalIf {
                cond_var,
                then_body,
                else_body,
            } => {
                out.insert(cond_var.clone());
                collect_classical_vars(then_body, out);
                collect_classical_vars(else_body, out);
            }
            MirStmt::While { cond_var, body } => {
                out.insert(cond_var.clone());
                collect_classical_vars(body, out);
            }
            _ => {}
        }
    }
}

fn collect_all_wires(func: &MirFunc, stmts: &[MirStmt], out: &mut BTreeSet<QubitWire>) {
    for p in &func.params {
        if p.is_quantum {
            for b in 0..p.width.max(1) {
                out.insert(QubitWire::new(p.name.clone(), b));
            }
        }
    }
    fn walk(stmts: &[MirStmt], out: &mut BTreeSet<QubitWire>) {
        for s in stmts {
            match s {
                MirStmt::QAlloc { reg, size, .. } => {
                    for b in 0..(*size).max(1) {
                        out.insert(QubitWire::new(reg.clone(), b));
                    }
                }
                MirStmt::Gate { controls, targets, .. } => {
                    for c in controls {
                        out.insert(c.clone());
                    }
                    for t in targets {
                        out.insert(t.clone());
                    }
                }
                MirStmt::Measure { qubit, .. } | MirStmt::Reset { qubit } => {
                    out.insert(qubit.clone());
                }
                MirStmt::ClassicalIf { then_body, else_body, .. } => {
                    walk(then_body, out);
                    walk(else_body, out);
                }
                MirStmt::While { body, .. } => walk(body, out),
                _ => {}
            }
        }
    }
    walk(stmts, out);
}

fn emit_func_qir(func: &MirFunc, _fidx: usize, profile: QirProfile, out: &mut String) {
    let flat = flatten_conjugates(&func.body);
    let lowered = decompose_multi_controlled(&flat);

    let mut cvars = BTreeSet::new();
    collect_classical_vars(&lowered, &mut cvars);
    let mut all_wires = BTreeSet::new();
    collect_all_wires(func, &lowered, &mut all_wires);

    out.push_str(&format!("define void @{}() #0 {{\nentry:\n", func.name));

    let mut cvar_slots = HashMap::new();
    if profile == QirProfile::Adaptive {
        for (i, cv) in cvars.iter().enumerate() {
            let slot = format!("%cslot_{}", i);
            out.push_str(&format!("  {} = alloca i1\n", slot));
            out.push_str(&format!("  store i1 0, ptr {}\n", slot));
            cvar_slots.insert(cv.clone(), slot);
        }
    }

    let mut emitter = QirFuncEmitter {
        profile,
        wire_ssa: HashMap::new(),
        next_wire_id: 0,
        next_ssa: 0,
        next_blk: 0,
        next_res_id: 0,
        cvar_slots,
        out,
    };

    // Pre-allocate all wires in `entry` block so SSA values dominate all CFG blocks
    for w in &all_wires {
        let _ = emitter.alloc_wire(w);
    }

    emitter.emit_stmts(&lowered);
    emitter.out.push_str("  ret void\n}\n");
}

/// Emits a serialized HUGR v1 linear quantum dataflow graph JSON envelope for `MirModule`.
pub fn emit_hugr_json(module: &MirModule) -> String {
    hugr::emit_hugr_v1_json(module)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::process::{Command, Stdio};
    use qgo_hir::check_module;
    use qgo_mir::lower_to_mir;
    use qgo_span::FileId;
    use qgo_syntax::parse_source;

    #[test]
    fn test_emit_qir_llvm_profile() {
        let src = r#"package main
func Bell(a qubit, b qubit) unitary {
    H(a)
    CX(a, b)
}
func Entangle() {
    q := qalloc[3]()
    H(q[0])
    CX(q[0], q[1])
    ctrl(q[0], q[1]) Z(q[2])
    b := measure(q[0])
    if b == 1 {
        X(q[2])
    }
}
"#;
        let (ast, _) = parse_source(FileId(0), src);
        let (hir, diags) = check_module(&ast);
        assert!(diags.is_empty(), "{:?}", diags);
        let mir = lower_to_mir(&hir);
        let qir = emit_qir_llvm(&mir);
        assert!(qir.contains("%Qubit = type opaque"));
        assert!(qir.contains("@__quantum__rt__qubit_allocate()"));
        assert!(qir.contains("@__quantum__qis__h__body"));
        assert!(qir.contains("@__quantum__qis__cnot__body"));
        assert!(qir.contains("@__quantum__qis__ccx__body"));
        assert!(qir.contains("@__quantum__qis__mz__body"));
        assert_eq!(qir.matches("attributes #0 =").count(), 1);

        // Validate generated LLVM IR with `llvm-as` if installed on the system!
        if let Ok(mut child) = Command::new("llvm-as")
            .arg("-")
            .arg("-o")
            .arg("/dev/null")
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(qir.as_bytes());
            }
            let output = child.wait_with_output().expect("llvm-as wait");
            assert!(
                output.status.success(),
                "llvm-as rejected generated QIR:\n{}\n--- QIR ---\n{}",
                String::from_utf8_lossy(&output.stderr),
                qir
            );
        }
    }
}
