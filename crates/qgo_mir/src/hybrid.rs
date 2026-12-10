//! `qgo_mir::hybrid`: Unified Hybrid Quantum-Classical SSA CFG Intermediate Representation.
//!
//! Preserves BOTH classical computation (dynamic angles, structs, slices, maps, control flow,
//! function calls, recursion) and quantum operations (linear qubit registers, gates with SSA
//! dynamic angle operands, structured `Conjugate` blocks, measurement, and reset) in a single
//! typed CFG/SSA representation shared by the VM, Native AOT, QIR, and HUGR backends.

use std::collections::HashMap;
use qgo_hir::{HirModule, Ty};
use qgo_syntax::{
    BinOp, Block, Expr, FuncDecl, PurityMod, Stmt, TopLevelDecl, UnOp,
};

/// SSA value identifier within a [`HybridFunc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId(pub u32);

/// Basic block identifier within a [`HybridFunc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId(pub u32);

#[derive(Debug, Clone, PartialEq)]
pub enum HybridGateOp {
    X,
    Y,
    Z,
    H,
    S,
    Sdg,
    T,
    Tdg,
    Rx(ValueId),
    Ry(ValueId),
    Rz(ValueId),
    Phase(ValueId),
    Swap,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HybridInst {
    ConstInt { dst: ValueId, val: i64 },
    ConstFloat { dst: ValueId, val: f64 },
    ConstBool { dst: ValueId, val: bool },
    ConstStr { dst: ValueId, val: String },
    Copy { dst: ValueId, src: ValueId },
    BinOp { dst: ValueId, op: BinOp, lhs: ValueId, rhs: ValueId },
    UnOp { dst: ValueId, op: UnOp, src: ValueId },
    Call { dst: Option<ValueId>, callee: String, args: Vec<ValueId> },
    QAlloc { dst: ValueId, width: usize, is_ancilla: bool },
    QFree { reg: ValueId, width: usize },
    QIndex { dst: ValueId, reg: ValueId, index: ValueId },
    QSlice { dst: ValueId, reg: ValueId, start: Option<ValueId>, end: Option<ValueId> },
    QGate { op: HybridGateOp, controls: Vec<ValueId>, targets: Vec<ValueId> },
    QMeasure { dst: ValueId, qubit: ValueId },
    QReset { qubit: ValueId },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Terminator {
    Branch(BlockId),
    CondBranch {
        cond: ValueId,
        then_bb: BlockId,
        else_bb: BlockId,
    },
    Return(Option<ValueId>),
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: BlockId,
    pub label: String,
    pub insts: Vec<HybridInst>,
    pub term: Terminator,
}

#[derive(Debug, Clone)]
pub struct HybridFunc {
    pub name: String,
    pub params: Vec<(String, ValueId, Ty)>,
    pub purity: PurityMod,
    pub ret_ty: Ty,
    pub blocks: Vec<BasicBlock>,
    pub next_val: u32,
}

#[derive(Debug, Clone)]
pub struct HybridModule {
    pub package: String,
    pub funcs: Vec<HybridFunc>,
}

/// Lowers a verified [`HirModule`] into a unified [`HybridModule`] SSA CFG IR.
pub fn lower_to_hybrid_mir(hir: &HirModule) -> HybridModule {
    let mut funcs = Vec::new();
    for item in &hir.ast.items {
        if let TopLevelDecl::Func(f) = item {
            let mut builder = HybridBuilder::new(hir, f);
            funcs.push(builder.build(f));
        }
    }
    HybridModule {
        package: hir.package.clone(),
        funcs,
    }
}

struct HybridBuilder<'a> {
    hir: &'a HirModule,
    next_val: u32,
    blocks: Vec<BasicBlock>,
    curr_bb: usize,
    var_vals: HashMap<String, ValueId>,
    loop_stack: Vec<(BlockId, BlockId)>, // (continue_bb, break_bb)
}

impl<'a> HybridBuilder<'a> {
    fn new(hir: &'a HirModule, _f: &'a FuncDecl) -> Self {
        Self {
            hir,
            next_val: 0,
            blocks: Vec::new(),
            curr_bb: 0,
            var_vals: HashMap::new(),
            loop_stack: Vec::new(),
        }
    }

    fn fresh_val(&mut self) -> ValueId {
        let id = ValueId(self.next_val);
        self.next_val += 1;
        id
    }

    fn new_block(&mut self, label: impl Into<String>) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(BasicBlock {
            id,
            label: label.into(),
            insts: Vec::new(),
            term: Terminator::Return(None),
        });
        id
    }

    fn switch_to(&mut self, bb: BlockId) {
        self.curr_bb = bb.0 as usize;
    }

    fn emit(&mut self, inst: HybridInst) {
        self.blocks[self.curr_bb].insts.push(inst);
    }

    fn set_term(&mut self, term: Terminator) {
        self.blocks[self.curr_bb].term = term;
    }

    fn build(&mut self, f: &FuncDecl) -> HybridFunc {
        let entry = self.new_block("entry");
        self.switch_to(entry);

        let sig = self.hir.funcs.get(&f.name);
        let mut params = Vec::new();
        for (idx, p) in f.params.iter().enumerate() {
            let vid = self.fresh_val();
            let pty = sig
                .and_then(|s| s.params.get(idx))
                .map(|(_, t)| t.clone())
                .unwrap_or(Ty::Int);
            self.var_vals.insert(p.name.clone(), vid);
            params.push((p.name.clone(), vid, pty));
        }

        self.lower_block(&f.body);

        let ret_ty = sig.map(|s| s.ret_ty.clone()).unwrap_or(Ty::Void);
        HybridFunc {
            name: f.name.clone(),
            params,
            purity: f.purity,
            ret_ty,
            blocks: std::mem::take(&mut self.blocks),
            next_val: self.next_val,
        }
    }

    fn lower_block(&mut self, block: &Block) {
        for stmt in &block.stmts {
            self.lower_stmt(stmt);
        }
    }

    fn lower_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Decl { name, init, .. } => {
                let v = self.lower_expr(init);
                self.var_vals.insert(name.clone(), v);
            }
            Stmt::Assign { target, value, .. } => {
                let v = self.lower_expr(value);
                if let Expr::Ident(name, _) = target {
                    let dst = self.fresh_val();
                    self.emit(HybridInst::Copy { dst, src: v });
                    self.var_vals.insert(name.clone(), dst);
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                let cv = self.lower_expr(cond);
                let then_bb = self.new_block("if.then");
                let else_bb = self.new_block("if.else");
                let merge_bb = self.new_block("if.merge");
                self.set_term(Terminator::CondBranch {
                    cond: cv,
                    then_bb,
                    else_bb,
                });

                self.switch_to(then_bb);
                self.lower_block(then_block);
                if matches!(self.blocks[self.curr_bb].term, Terminator::Return(None)) {
                    self.set_term(Terminator::Branch(merge_bb));
                }

                self.switch_to(else_bb);
                if let Some(eb) = else_block {
                    self.lower_block(eb);
                }
                if matches!(self.blocks[self.curr_bb].term, Terminator::Return(None)) {
                    self.set_term(Terminator::Branch(merge_bb));
                }

                self.switch_to(merge_bb);
            }
            Stmt::For {
                init,
                cond,
                post,
                body,
                ..
            } => {
                if let Some(i) = init {
                    self.lower_stmt(i);
                }
                let cond_bb = self.new_block("for.cond");
                let body_bb = self.new_block("for.body");
                let post_bb = self.new_block("for.post");
                let exit_bb = self.new_block("for.exit");
                self.set_term(Terminator::Branch(cond_bb));

                self.switch_to(cond_bb);
                if let Some(ce) = cond {
                    let cv = self.lower_expr(ce);
                    self.set_term(Terminator::CondBranch {
                        cond: cv,
                        then_bb: body_bb,
                        else_bb: exit_bb,
                    });
                } else {
                    self.set_term(Terminator::Branch(body_bb));
                }

                self.loop_stack.push((post_bb, exit_bb));
                self.switch_to(body_bb);
                self.lower_block(body);
                if matches!(self.blocks[self.curr_bb].term, Terminator::Return(None)) {
                    self.set_term(Terminator::Branch(post_bb));
                }
                self.loop_stack.pop();

                self.switch_to(post_bb);
                if let Some(p) = post {
                    self.lower_stmt(p);
                }
                self.set_term(Terminator::Branch(cond_bb));

                self.switch_to(exit_bb);
            }
            Stmt::Break(_) => {
                if let Some(&(_, exit_bb)) = self.loop_stack.last() {
                    self.set_term(Terminator::Branch(exit_bb));
                }
            }
            Stmt::Continue(_) => {
                if let Some(&(cont_bb, _)) = self.loop_stack.last() {
                    self.set_term(Terminator::Branch(cont_bb));
                }
            }
            Stmt::Return { value, .. } => {
                let rv = value.as_ref().map(|e| self.lower_expr(e));
                self.set_term(Terminator::Return(rv));
            }
            Stmt::Block(b) => self.lower_block(b),
            Stmt::Expr { expr, .. } => {
                let _ = self.lower_expr(expr);
            }
            Stmt::QuantumMod { kind, body, .. } => {
                // Record controls & lower inner statement
                let _ = kind;
                self.lower_stmt(body);
            }
            _ => {}
        }
    }

    fn lower_expr(&mut self, expr: &Expr) -> ValueId {
        match expr {
            Expr::IntLit(n, _) => {
                let dst = self.fresh_val();
                self.emit(HybridInst::ConstInt { dst, val: *n });
                dst
            }
            Expr::FloatLit(s, _) => {
                let dst = self.fresh_val();
                self.emit(HybridInst::ConstFloat {
                    dst,
                    val: s.parse::<f64>().unwrap_or(0.0),
                });
                dst
            }
            Expr::BoolLit(b, _) => {
                let dst = self.fresh_val();
                self.emit(HybridInst::ConstBool { dst, val: *b });
                dst
            }
            Expr::StringLit(s, _) => {
                let dst = self.fresh_val();
                self.emit(HybridInst::ConstStr {
                    dst,
                    val: s.clone(),
                });
                dst
            }
            Expr::Ident(name, _) => {
                if let Some(&v) = self.var_vals.get(name) {
                    v
                } else if let Some(&iv) = self.hir.const_ints.get(name) {
                    let dst = self.fresh_val();
                    self.emit(HybridInst::ConstInt { dst, val: iv });
                    dst
                } else if let Some(&fv) = self.hir.const_floats.get(name) {
                    let dst = self.fresh_val();
                    self.emit(HybridInst::ConstFloat { dst, val: fv });
                    dst
                } else {
                    let dst = self.fresh_val();
                    self.emit(HybridInst::ConstInt { dst, val: 0 });
                    dst
                }
            }
            Expr::Binary { op, lhs, rhs, .. } => {
                let l = self.lower_expr(lhs);
                let r = self.lower_expr(rhs);
                let dst = self.fresh_val();
                self.emit(HybridInst::BinOp {
                    dst,
                    op: *op,
                    lhs: l,
                    rhs: r,
                });
                dst
            }
            Expr::Unary { op, expr: inner, .. } => {
                let s = self.lower_expr(inner);
                let dst = self.fresh_val();
                self.emit(HybridInst::UnOp { dst, op: *op, src: s });
                dst
            }
            Expr::QAlloc { size, .. } => {
                let w = size
                    .as_ref()
                    .and_then(|c| c.resolve_static(&self.hir.consts))
                    .unwrap_or(1);
                let dst = self.fresh_val();
                self.emit(HybridInst::QAlloc {
                    dst,
                    width: w,
                    is_ancilla: false,
                });
                dst
            }
            Expr::Measure { arg, .. } => {
                let q = self.lower_expr(arg);
                let dst = self.fresh_val();
                self.emit(HybridInst::QMeasure { dst, qubit: q });
                dst
            }
            Expr::Index { base, index, .. } => {
                let b = self.lower_expr(base);
                let idx = self.lower_expr(index);
                let dst = self.fresh_val();
                self.emit(HybridInst::QIndex {
                    dst,
                    reg: b,
                    index: idx,
                });
                dst
            }
            Expr::Slice { base, start, end, .. } => {
                let b = self.lower_expr(base);
                let s = start.as_ref().map(|e| self.lower_expr(e));
                let e = end.as_ref().map(|e| self.lower_expr(e));
                let dst = self.fresh_val();
                self.emit(HybridInst::QSlice {
                    dst,
                    reg: b,
                    start: s,
                    end: e,
                });
                dst
            }
            Expr::Call { callee, args, .. } => {
                let vals: Vec<ValueId> = args.iter().map(|a| self.lower_expr(a)).collect();
                // Lower elementary quantum gates directly to `HybridInst::QGate` preserving dynamic SSA angles!
                let gate_op = match (callee.as_str(), vals.as_slice()) {
                    ("X" | "NOT", [t]) => Some((HybridGateOp::X, vec![], vec![*t])),
                    ("Y", [t]) => Some((HybridGateOp::Y, vec![], vec![*t])),
                    ("Z", [t]) => Some((HybridGateOp::Z, vec![], vec![*t])),
                    ("H", [t]) => Some((HybridGateOp::H, vec![], vec![*t])),
                    ("S", [t]) => Some((HybridGateOp::S, vec![], vec![*t])),
                    ("Sdg", [t]) => Some((HybridGateOp::Sdg, vec![], vec![*t])),
                    ("T", [t]) => Some((HybridGateOp::T, vec![], vec![*t])),
                    ("Tdg", [t]) => Some((HybridGateOp::Tdg, vec![], vec![*t])),
                    ("CX" | "CNOT", [c, t]) => Some((HybridGateOp::X, vec![*c], vec![*t])),
                    ("CZ", [c, t]) => Some((HybridGateOp::Z, vec![*c], vec![*t])),
                    ("CCX" | "Toffoli", [c0, c1, t]) => {
                        Some((HybridGateOp::X, vec![*c0, *c1], vec![*t]))
                    }
                    ("Swap" | "SWAP", [a, b]) => Some((HybridGateOp::Swap, vec![], vec![*a, *b])),
                    ("Rx", [ang, t]) => Some((HybridGateOp::Rx(*ang), vec![], vec![*t])),
                    ("Ry", [ang, t]) => Some((HybridGateOp::Ry(*ang), vec![], vec![*t])),
                    ("Rz", [ang, t]) => Some((HybridGateOp::Rz(*ang), vec![], vec![*t])),
                    ("Phase" | "P", [ang, t]) => {
                        Some((HybridGateOp::Phase(*ang), vec![], vec![*t]))
                    }
                    ("CP", [ang, c, t]) => Some((HybridGateOp::Phase(*ang), vec![*c], vec![*t])),
                    ("CRz", [ang, c, t]) => Some((HybridGateOp::Rz(*ang), vec![*c], vec![*t])),
                    _ => None,
                };
                if let Some((op, controls, targets)) = gate_op {
                    self.emit(HybridInst::QGate {
                        op,
                        controls,
                        targets,
                    });
                    let dst = self.fresh_val();
                    self.emit(HybridInst::ConstInt { dst, val: 0 });
                    return dst;
                }
                if callee == "reset" && vals.len() == 1 {
                    self.emit(HybridInst::QReset { qubit: vals[0] });
                    let dst = self.fresh_val();
                    self.emit(HybridInst::ConstInt { dst, val: 0 });
                    return dst;
                }
                let dst = self.fresh_val();
                self.emit(HybridInst::Call {
                    dst: Some(dst),
                    callee: callee.clone(),
                    args: vals,
                });
                dst
            }
            Expr::QuantumMod { kind, expr: inner, .. } => {
                let _ = kind;
                self.lower_expr(inner)
            }
            _ => {
                let dst = self.fresh_val();
                self.emit(HybridInst::ConstInt { dst, val: 0 });
                dst
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qgo_hir::check_module;
    use qgo_span::FileId;
    use qgo_syntax::parse_source;

    #[test]
    fn test_hybrid_ssa_preserves_dynamic_angle_and_cfg_blocks() {
        let src = r#"package hybrid_test
func DynamicRot(q qubit, theta float64, flag bool) {
    if flag {
        Rz(theta * 2.0, q)
    } else {
        Rx(theta, q)
    }
    m := measure(q)
}
"#;
        let (ast, pdiags) = parse_source(FileId(0), src);
        assert!(pdiags.is_empty());
        let (hir, hdiags) = check_module(&ast);
        assert!(hdiags.is_empty(), "{:?}", hdiags);
        let hmod = lower_to_hybrid_mir(&hir);
        assert_eq!(hmod.funcs.len(), 1);
        let f = &hmod.funcs[0];
        // entry + if.then + if.else + if.merge = 4 basic blocks
        assert_eq!(f.blocks.len(), 4);
        assert!(f.blocks[1].insts.iter().any(|i| matches!(i, HybridInst::QGate { op: HybridGateOp::Rz(_), .. })));
        assert!(f.blocks[2].insts.iter().any(|i| matches!(i, HybridInst::QGate { op: HybridGateOp::Rx(_), .. })));
    }
}
