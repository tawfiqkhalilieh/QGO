//! `qgo_sim::bytecode`: Compact Slot-Based Bytecode Compiler & Execution Engine for `QGoVM`.
//!
//! Compiles QGo AST functions into flat `Vec<Op>` instruction streams with:
//! - Contiguous `bc_stack: Vec<VmVal>` frame slots (zero per-call `HashMap` allocations)
//! - Direct `func_id` call dispatch (`Op::CallDirect`) with in-place argument passing
//! - Superinstructions for hot loops (`IncLocal`, `JumpIfLocalLtLocal`, `JumpIfLocalLtConst`)
//! - In-place Copy-on-Write slice/string mutations (`AppendLocal`, `StrAppendLocal`)
//! - Direct zero-allocation quantum gate opcodes (`Gate1Q`, `GateRot`, `GateCX`, `GateCZ`, `GateCCX`, `GateSwap`, `CtrlPush`/`CtrlPop`)
//! - Transparent AST fallback for rare dynamic constructs (`defer adj`, `go`, `select`, closures, etc.)

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use qgo_mir::MirGateKind;
use qgo_syntax::{BinOp, Block, Expr, FuncDecl, ModKind, Stmt, TypeExpr, UnOp};
use crate::vm::{QGoVM, StructLayout, VmVal, PHYS_UNMAPPED};

/// Compact tag for built-in 1-qubit fixed gates in bytecode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate1QTag {
    X,
    Y,
    Z,
    H,
    S,
    Sdg,
    T,
    Tdg,
}

impl Gate1QTag {
    #[inline]
    pub fn to_mir(self) -> MirGateKind {
        match self {
            Gate1QTag::X => MirGateKind::X,
            Gate1QTag::Y => MirGateKind::Y,
            Gate1QTag::Z => MirGateKind::Z,
            Gate1QTag::H => MirGateKind::H,
            Gate1QTag::S => MirGateKind::S,
            Gate1QTag::Sdg => MirGateKind::Sdg,
            Gate1QTag::T => MirGateKind::T,
            Gate1QTag::Tdg => MirGateKind::Tdg,
        }
    }
}

/// Compact tag for parameterized 1-qubit rotation gates in bytecode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateRotTag {
    Rx,
    Ry,
    Rz,
    Phase,
}

/// Compact stack/slot bytecode instruction.
#[derive(Debug, Clone, Copy)]
pub enum Op {
    LoadVoid,
    LoadBool(bool),
    LoadInt(i32),
    LoadConst(u16),
    LoadLocal(u16),
    StoreLocal(u16),
    Pop,

    /// Fast loop superinstructions
    IncLocal(u16, i32),
    JumpIfLocalLtLocal(u16, u16, u32),
    JumpIfLocalLtConst(u16, u16, u32),

    /// Arithmetic, bitwise, and comparisons
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Neg,
    Not,
    BitNot,

    /// Control flow
    Jump(u32),
    JumpIfFalse(u32),
    JumpIfTrue(u32),
    /// Short-circuit `&&`: if top is false, jump keeping `Bool(false)`; else pop and fall through
    JumpIfFalseKeep(u32),
    /// Short-circuit `||`: if top is true, jump keeping `Bool(true)`; else pop and fall through
    JumpIfTrueKeep(u32),

    /// Collections, strings, structs
    MakeSlice(u16),
    MakeStruct(u16, u16), // (layout_id, field_count)
    IndexGet,
    SliceGet(bool, bool), // (has_start, has_end)
    IndexSetLocal(u16),
    GetField(u16),        // str_name_idx
    SetFieldLocal(u16, u16),
    Len,
    ByteAt,
    /// In-place CoW `local = append(local, arg1..argN)`
    AppendLocal(u16, u8),
    /// In-place CoW `local = local + rhs` (string concat or int add)
    StrAppendLocal(u16),

    /// Calls & returns
    CallDirect(u32, u8), // (func_id, arg_count)
    CallNamed(u16, u8),  // (str_name_idx, arg_count)
    Return,
    ReturnVoid,

    /// Direct quantum operations (zero allocation)
    Gate1Q(Gate1QTag),
    GateRot(GateRotTag),
    GateCX,
    GateCZ,
    GateCCX,
    GateSwap,
    CtrlPush(u8),
    CtrlPop,
    Measure,
    ProbZero,
}

#[derive(Debug, Clone)]
pub struct CompiledFunc {
    pub name: String,
    pub ast_ptr: usize,
    pub param_count: u16,
    pub num_locals: u16,
    pub ops: Vec<Op>,
    pub consts: Vec<VmVal>,
    pub names: Vec<String>,
    pub layouts: Vec<Arc<StructLayout>>,
    pub is_fallback_ast: bool,
}

#[derive(Debug, Default)]
pub struct BytecodeModule {
    pub funcs: Vec<CompiledFunc>,
    pub func_ids: HashMap<String, u32>,
    pub compiled_func_count: usize,
}

struct LoopCtx {
    break_patches: Vec<usize>,
    continue_patches: Vec<usize>,
}

struct FuncCompiler<'a> {
    vm: &'a QGoVM,
    func_ids: &'a HashMap<String, u32>,
    locals: HashMap<String, u16>,
    quantum_locals: HashSet<String>,
    ops: Vec<Op>,
    consts: Vec<VmVal>,
    names: Vec<String>,
    name_map: HashMap<String, u16>,
    layouts: Vec<Arc<StructLayout>>,
    layout_map: HashMap<String, u16>,
    loops: Vec<LoopCtx>,
    fallback: bool,
}

impl<'a> FuncCompiler<'a> {
    fn new(vm: &'a QGoVM, func_ids: &'a HashMap<String, u32>) -> Self {
        Self {
            vm,
            func_ids,
            locals: HashMap::new(),
            quantum_locals: HashSet::new(),
            ops: Vec::new(),
            consts: Vec::new(),
            names: Vec::new(),
            name_map: HashMap::new(),
            layouts: Vec::new(),
            layout_map: HashMap::new(),
            loops: Vec::new(),
            fallback: false,
        }
    }

    fn alloc_local(&mut self, name: &str) -> u16 {
        if let Some(&slot) = self.locals.get(name) {
            return slot;
        }
        let slot = self.locals.len() as u16;
        self.locals.insert(name.to_owned(), slot);
        slot
    }

    fn intern_const(&mut self, v: VmVal) -> u16 {
        let idx = self.consts.len() as u16;
        self.consts.push(v);
        idx
    }

    fn intern_name(&mut self, s: &str) -> u16 {
        if let Some(&idx) = self.name_map.get(s) {
            return idx;
        }
        let idx = self.names.len() as u16;
        self.names.push(s.to_owned());
        self.name_map.insert(s.to_owned(), idx);
        idx
    }

    fn intern_layout(&mut self, name: &str, layout: Arc<StructLayout>) -> u16 {
        if let Some(&idx) = self.layout_map.get(name) {
            return idx;
        }
        let idx = self.layouts.len() as u16;
        self.layouts.push(layout);
        self.layout_map.insert(name.to_owned(), idx);
        idx
    }

    fn emit(&mut self, op: Op) -> usize {
        let pos = self.ops.len();
        self.ops.push(op);
        pos
    }

    fn patch_jump(&mut self, pos: usize, target: u32) {
        match &mut self.ops[pos] {
            Op::Jump(t)
            | Op::JumpIfFalse(t)
            | Op::JumpIfTrue(t)
            | Op::JumpIfFalseKeep(t)
            | Op::JumpIfTrueKeep(t)
            | Op::JumpIfLocalLtLocal(_, _, t)
            | Op::JumpIfLocalLtConst(_, _, t) => *t = target,
            _ => {}
        }
    }

    fn expr_mentions_quantum(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Ident(n, _) => self.quantum_locals.contains(n),
            Expr::Index { base, .. } | Expr::Slice { base, .. } => self.expr_mentions_quantum(base),
            Expr::Binary { lhs, rhs, .. } => {
                self.expr_mentions_quantum(lhs) || self.expr_mentions_quantum(rhs)
            }
            Expr::Unary { expr, .. } => self.expr_mentions_quantum(expr),
            _ => false,
        }
    }

    fn compile_block(&mut self, block: &Block) {
        for stmt in &block.stmts {
            if self.fallback {
                return;
            }
            self.compile_stmt(stmt);
        }
    }

    fn compile_stmt(&mut self, stmt: &Stmt) {
        if self.fallback {
            return;
        }
        match stmt {
            Stmt::Decl { name, init, .. } => {
                // Functional quantum oracle shorthand (`flag := Oracle(x)`): fallback to AST
                if let Expr::Call { callee, args, .. } = init {
                    if let Some(f) = self.vm.funcs.get(callee) {
                        if f.ret_ty.is_none() && f.params.len() == args.len() + 1 {
                            self.fallback = true;
                            return;
                        }
                    }
                }
                if matches!(init, Expr::QAlloc { .. }) {
                    self.fallback = true;
                    return;
                }
                self.compile_expr(init);
                let slot = self.alloc_local(name);
                self.emit(Op::StoreLocal(slot));
            }
            Stmt::Assign { target, value, .. } => {
                match target {
                    Expr::Ident(tname, _) => {
                        if self.quantum_locals.contains(tname) {
                            self.fallback = true;
                            return;
                        }
                        let slot = self.alloc_local(tname);
                        // Superinstruction 1: `i = i + k` or `i = i - k`
                        if let Expr::Binary { op, lhs, rhs, .. } = value {
                            if let Expr::Ident(lname, _) = lhs.as_ref() {
                                if lname == tname {
                                    if matches!(op, BinOp::Add | BinOp::Sub) {
                                        if let Expr::IntLit(k, _) = rhs.as_ref() {
                                            let delta = if *op == BinOp::Add { *k } else { -*k };
                                            if let Ok(d32) = i32::try_from(delta) {
                                                self.emit(Op::IncLocal(slot, d32));
                                                return;
                                            }
                                        }
                                    }
                                    // Superinstruction 2: `s = s + rhs` (in-place CoW string append or fast int add)
                                    if *op == BinOp::Add {
                                        self.compile_expr(rhs);
                                        self.emit(Op::StrAppendLocal(slot));
                                        return;
                                    }
                                }
                            }
                        }
                        // Superinstruction 3: `s = append(s, a1..aN)` (in-place CoW Vec::push)
                        if let Expr::Call { callee, args, .. } = value {
                            if callee == "append" && !args.is_empty() && args.len() <= 255 {
                                if let Expr::Ident(aname, _) = &args[0] {
                                    if aname == tname {
                                        for a in &args[1..] {
                                            self.compile_expr(a);
                                        }
                                        self.emit(Op::AppendLocal(slot, (args.len() - 1) as u8));
                                        return;
                                    }
                                }
                            }
                        }
                        self.compile_expr(value);
                        self.emit(Op::StoreLocal(slot));
                    }
                    Expr::Index { base, index, .. } => {
                        if let Expr::Ident(bname, _) = base.as_ref() {
                            if let Some(&slot) = self.locals.get(bname) {
                                self.compile_expr(index);
                                self.compile_expr(value);
                                self.emit(Op::IndexSetLocal(slot));
                                return;
                            }
                        }
                        self.fallback = true;
                    }
                    Expr::FieldAccess { base, field, .. } => {
                        if let Expr::Ident(bname, _) = base.as_ref() {
                            if let Some(&slot) = self.locals.get(bname) {
                                self.compile_expr(value);
                                let fname_idx = self.intern_name(field);
                                self.emit(Op::SetFieldLocal(slot, fname_idx));
                                return;
                            }
                        }
                        self.fallback = true;
                    }
                    _ => {
                        self.fallback = true;
                    }
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                if self.expr_mentions_quantum(cond) {
                    self.fallback = true;
                    return;
                }
                self.compile_expr(cond);
                let jf = self.emit(Op::JumpIfFalse(0));
                self.compile_block(then_block);
                if let Some(eb) = else_block {
                    let jend = self.emit(Op::Jump(0));
                    let else_pc = self.ops.len() as u32;
                    self.patch_jump(jf, else_pc);
                    self.compile_block(eb);
                    let end_pc = self.ops.len() as u32;
                    self.patch_jump(jend, end_pc);
                } else {
                    let end_pc = self.ops.len() as u32;
                    self.patch_jump(jf, end_pc);
                }
            }
            Stmt::For {
                init,
                cond,
                post,
                body,
                ..
            } => {
                if let Some(init_s) = init {
                    self.compile_stmt(init_s);
                    if self.fallback {
                        return;
                    }
                }
                let loop_start = self.ops.len() as u32;
                let mut exit_jump = None;
                if let Some(cond_e) = cond {
                    // Superinstruction: fused `local < local` or `local < int_const` loop guard!
                    let mut emitted_fused = false;
                    if let Expr::Binary {
                        op: BinOp::Lt,
                        lhs,
                        rhs,
                        ..
                    } = cond_e
                    {
                        if let Expr::Ident(lname, _) = lhs.as_ref() {
                            if let Some(&lslot) = self.locals.get(lname) {
                                match rhs.as_ref() {
                                    Expr::Ident(rname, _) => {
                                        if let Some(&rslot) = self.locals.get(rname) {
                                            exit_jump = Some(self.emit(
                                                Op::JumpIfLocalLtLocal(lslot, rslot, 0),
                                            ));
                                            emitted_fused = true;
                                        }
                                    }
                                    Expr::IntLit(k, _) => {
                                        let cidx = self.intern_const(VmVal::Int(*k));
                                        exit_jump = Some(self.emit(Op::JumpIfLocalLtConst(
                                            lslot, cidx, 0,
                                        )));
                                        emitted_fused = true;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    if !emitted_fused {
                        self.compile_expr(cond_e);
                        exit_jump = Some(self.emit(Op::JumpIfFalse(0)));
                    }
                }
                self.loops.push(LoopCtx {
                    break_patches: Vec::new(),
                    continue_patches: Vec::new(),
                });
                self.compile_block(body);
                let lctx = self.loops.pop().unwrap();
                let post_pc = self.ops.len() as u32;
                for cp in lctx.continue_patches {
                    self.patch_jump(cp, post_pc);
                }
                if let Some(post_s) = post {
                    self.compile_stmt(post_s);
                }
                self.emit(Op::Jump(loop_start));
                let end_pc = self.ops.len() as u32;
                if let Some(ej) = exit_jump {
                    self.patch_jump(ej, end_pc);
                }
                for bp in lctx.break_patches {
                    self.patch_jump(bp, end_pc);
                }
            }
            Stmt::Return { value, .. } => {
                if let Some(e) = value {
                    self.compile_expr(e);
                    self.emit(Op::Return);
                } else {
                    self.emit(Op::ReturnVoid);
                }
            }
            Stmt::Break(_) => {
                if let Some(lctx) = self.loops.last_mut() {
                    let pos = self.ops.len();
                    self.ops.push(Op::Jump(0));
                    lctx.break_patches.push(pos);
                } else {
                    self.fallback = true;
                }
            }
            Stmt::Continue(_) => {
                if let Some(lctx) = self.loops.last_mut() {
                    let pos = self.ops.len();
                    self.ops.push(Op::Jump(0));
                    lctx.continue_patches.push(pos);
                } else {
                    self.fallback = true;
                }
            }
            Stmt::Block(b) => self.compile_block(b),
            Stmt::Expr { expr, .. } => {
                self.compile_expr(expr);
                self.emit(Op::Pop);
            }
            // Rare/dynamic forms transparently fall back to AST interpreter
            Stmt::DeferAdj { .. }
            | Stmt::DeferCall { .. }
            | Stmt::Go { .. }
            | Stmt::ChanSend { .. }
            | Stmt::Select { .. }
            | Stmt::Switch { .. }
            | Stmt::ForRange { .. }
            | Stmt::QuantumMod { .. }
            | Stmt::MultiDecl { .. }
            | Stmt::MultiAssign { .. } => {
                self.fallback = true;
            }
        }
    }

    fn emit_default_for_type(&mut self, ty: &TypeExpr) -> bool {
        match ty {
            TypeExpr::Bool => {
                self.emit(Op::LoadBool(false));
                true
            }
            TypeExpr::Int
            | TypeExpr::Int32
            | TypeExpr::Int64
            | TypeExpr::Uint
            | TypeExpr::Uint64
            | TypeExpr::Byte
            | TypeExpr::Rune => {
                self.emit(Op::LoadInt(0));
                true
            }
            TypeExpr::Float32 | TypeExpr::Float64 => {
                let idx = self.intern_const(VmVal::Float(0.0));
                self.emit(Op::LoadConst(idx));
                true
            }
            TypeExpr::StringTy => {
                let idx = self.intern_const(VmVal::str_val(""));
                self.emit(Op::LoadConst(idx));
                true
            }
            TypeExpr::Slice(_) => {
                self.emit(Op::MakeSlice(0));
                true
            }
            _ => false,
        }
    }

    fn compile_expr(&mut self, expr: &Expr) {
        if self.fallback {
            return;
        }
        match expr {
            Expr::Ident(name, _) => {
                if let Some(&slot) = self.locals.get(name) {
                    self.emit(Op::LoadLocal(slot));
                } else if let Some(cval) = self.vm.consts.get(name) {
                    let idx = self.intern_const(cval.clone());
                    self.emit(Op::LoadConst(idx));
                } else {
                    self.fallback = true;
                }
            }
            Expr::IntLit(n, _) => {
                if let Ok(n32) = i32::try_from(*n) {
                    self.emit(Op::LoadInt(n32));
                } else {
                    let idx = self.intern_const(VmVal::Int(*n));
                    self.emit(Op::LoadConst(idx));
                }
            }
            Expr::FloatLit(s, _) => {
                let f = s.parse::<f64>().unwrap_or(0.0);
                let idx = self.intern_const(VmVal::Float(f));
                self.emit(Op::LoadConst(idx));
            }
            Expr::BoolLit(b, _) => {
                self.emit(Op::LoadBool(*b));
            }
            Expr::StringLit(s, _) => {
                let idx = self.intern_const(VmVal::str_val(s.clone()));
                self.emit(Op::LoadConst(idx));
            }
            Expr::NilLit(_) => {
                self.emit(Op::LoadVoid);
            }
            Expr::SliceLit { elems, .. } => {
                if elems.len() > u16::MAX as usize {
                    self.fallback = true;
                    return;
                }
                for e in elems {
                    self.compile_expr(e);
                }
                self.emit(Op::MakeSlice(elems.len() as u16));
            }
            Expr::StructLit { name, fields, .. } => {
                let Some(decl_fields) = self.vm.structs.get(name) else {
                    self.fallback = true;
                    return;
                };
                let Some(layout) = self.vm.struct_layouts.get(name).cloned() else {
                    self.fallback = true;
                    return;
                };
                let n = decl_fields.len();
                let mut expr_slots: Vec<Option<&Expr>> = vec![None; n];
                for (k, vexpr) in fields {
                    if let Some(pos_idx) = k.strip_prefix('_').and_then(|s| s.parse::<usize>().ok())
                    {
                        if pos_idx < n {
                            expr_slots[pos_idx] = Some(vexpr);
                            continue;
                        }
                    }
                    if let Some(&fidx) = layout.field_index.get(k) {
                        expr_slots[fidx] = Some(vexpr);
                    } else {
                        self.fallback = true;
                        return;
                    }
                }
                for (i, opt_e) in expr_slots.into_iter().enumerate() {
                    if let Some(e) = opt_e {
                        self.compile_expr(e);
                    } else if !self.emit_default_for_type(&decl_fields[i].1) {
                        self.fallback = true;
                        return;
                    }
                }
                let lid = self.intern_layout(name, layout);
                self.emit(Op::MakeStruct(lid, n as u16));
            }
            Expr::FieldAccess { base, field, .. } => {
                self.compile_expr(base);
                let fidx = self.intern_name(field);
                self.emit(Op::GetField(fidx));
            }
            Expr::Index { base, index, .. } => {
                self.compile_expr(base);
                self.compile_expr(index);
                self.emit(Op::IndexGet);
            }
            Expr::Slice {
                base, start, end, ..
            } => {
                self.compile_expr(base);
                if let Some(s) = start {
                    self.compile_expr(s);
                }
                if let Some(e) = end {
                    self.compile_expr(e);
                }
                self.emit(Op::SliceGet(start.is_some(), end.is_some()));
            }
            Expr::Unary { op, expr: inner, .. } => {
                self.compile_expr(inner);
                match op {
                    UnOp::Neg => self.emit(Op::Neg),
                    UnOp::Not => self.emit(Op::Not),
                    UnOp::BitNot => self.emit(Op::BitNot),
                };
            }
            Expr::Binary { op, lhs, rhs, .. } => {
                if *op == BinOp::And {
                    self.compile_expr(lhs);
                    let j = self.emit(Op::JumpIfFalseKeep(0));
                    self.compile_expr(rhs);
                    let end = self.ops.len() as u32;
                    self.patch_jump(j, end);
                    return;
                }
                if *op == BinOp::Or {
                    self.compile_expr(lhs);
                    let j = self.emit(Op::JumpIfTrueKeep(0));
                    self.compile_expr(rhs);
                    let end = self.ops.len() as u32;
                    self.patch_jump(j, end);
                    return;
                }
                self.compile_expr(lhs);
                self.compile_expr(rhs);
                let bop = match op {
                    BinOp::Add => Op::Add,
                    BinOp::Sub => Op::Sub,
                    BinOp::Mul => Op::Mul,
                    BinOp::Div => Op::Div,
                    BinOp::Rem => Op::Rem,
                    BinOp::BitAnd => Op::BitAnd,
                    BinOp::BitOr => Op::BitOr,
                    BinOp::BitXor => Op::BitXor,
                    BinOp::Shl => Op::Shl,
                    BinOp::Shr => Op::Shr,
                    BinOp::Eq => Op::Eq,
                    BinOp::NotEq => Op::Neq,
                    BinOp::Lt => Op::Lt,
                    BinOp::LtEq => Op::Le,
                    BinOp::Gt => Op::Gt,
                    BinOp::GtEq => Op::Ge,
                    BinOp::And | BinOp::Or => unreachable!(),
                };
                self.emit(bop);
            }
            Expr::Measure { arg, .. } => {
                self.compile_expr(arg);
                self.emit(Op::Measure);
            }
            Expr::QuantumMod { kind, expr: inner, .. } => {
                // Compile positive `ctrl(q...) DirectGate(...)` directly into zero-alloc CtrlPush/Gate/CtrlPop!
                if let ModKind::Ctrl(ctrl_exprs) = kind {
                    let has_neg = ctrl_exprs
                        .iter()
                        .any(|ce| matches!(ce, Expr::Unary { op: UnOp::Not, .. }));
                    let is_direct_gate = matches!(
                        inner.as_ref(),
                        Expr::Call { callee, .. }
                            if matches!(
                                callee.as_str(),
                                "X" | "NOT"
                                    | "Y"
                                    | "Z"
                                    | "H"
                                    | "S"
                                    | "Sdg"
                                    | "T"
                                    | "Tdg"
                                    | "Rx"
                                    | "Ry"
                                    | "Rz"
                                    | "Phase"
                                    | "P"
                                    | "CX"
                                    | "CNOT"
                                    | "CZ"
                                    | "CCX"
                                    | "Toffoli"
                                    | "Swap"
                                    | "SWAP"
                            )
                    );
                    if !has_neg && is_direct_gate && ctrl_exprs.len() <= 16 {
                        for ce in ctrl_exprs {
                            self.compile_expr(ce);
                        }
                        self.emit(Op::CtrlPush(ctrl_exprs.len() as u8));
                        self.compile_expr(inner);
                        self.emit(Op::CtrlPop);
                        return;
                    }
                }
                self.fallback = true;
            }
            Expr::Call { callee, args, .. } | Expr::GenericCall { callee, args, .. } => {
                // Local closure call or `delete(m, k)`: fallback to AST
                if self.locals.contains_key(callee) || callee == "delete" || args.len() > 255 {
                    self.fallback = true;
                    return;
                }
                // Direct specialized built-in opcodes (zero Vec<VmVal> allocation!)
                match (callee.as_str(), args.len()) {
                    ("len", 1) => {
                        self.compile_expr(&args[0]);
                        self.emit(Op::Len);
                        return;
                    }
                    ("byte_at", 2) => {
                        self.compile_expr(&args[0]);
                        self.compile_expr(&args[1]);
                        self.emit(Op::ByteAt);
                        return;
                    }
                    ("prob_zero", 1) => {
                        self.compile_expr(&args[0]);
                        self.emit(Op::ProbZero);
                        return;
                    }
                    ("X" | "NOT", 1) => {
                        self.compile_expr(&args[0]);
                        self.emit(Op::Gate1Q(Gate1QTag::X));
                        return;
                    }
                    ("Y", 1) => {
                        self.compile_expr(&args[0]);
                        self.emit(Op::Gate1Q(Gate1QTag::Y));
                        return;
                    }
                    ("Z", 1) => {
                        self.compile_expr(&args[0]);
                        self.emit(Op::Gate1Q(Gate1QTag::Z));
                        return;
                    }
                    ("H", 1) => {
                        self.compile_expr(&args[0]);
                        self.emit(Op::Gate1Q(Gate1QTag::H));
                        return;
                    }
                    ("S", 1) => {
                        self.compile_expr(&args[0]);
                        self.emit(Op::Gate1Q(Gate1QTag::S));
                        return;
                    }
                    ("Sdg", 1) => {
                        self.compile_expr(&args[0]);
                        self.emit(Op::Gate1Q(Gate1QTag::Sdg));
                        return;
                    }
                    ("T", 1) => {
                        self.compile_expr(&args[0]);
                        self.emit(Op::Gate1Q(Gate1QTag::T));
                        return;
                    }
                    ("Tdg", 1) => {
                        self.compile_expr(&args[0]);
                        self.emit(Op::Gate1Q(Gate1QTag::Tdg));
                        return;
                    }
                    ("Rx", 2) => {
                        self.compile_expr(&args[0]);
                        self.compile_expr(&args[1]);
                        self.emit(Op::GateRot(GateRotTag::Rx));
                        return;
                    }
                    ("Ry", 2) => {
                        self.compile_expr(&args[0]);
                        self.compile_expr(&args[1]);
                        self.emit(Op::GateRot(GateRotTag::Ry));
                        return;
                    }
                    ("Rz", 2) => {
                        self.compile_expr(&args[0]);
                        self.compile_expr(&args[1]);
                        self.emit(Op::GateRot(GateRotTag::Rz));
                        return;
                    }
                    ("Phase" | "P", 2) => {
                        self.compile_expr(&args[0]);
                        self.compile_expr(&args[1]);
                        self.emit(Op::GateRot(GateRotTag::Phase));
                        return;
                    }
                    ("CX" | "CNOT", 2) => {
                        self.compile_expr(&args[0]);
                        self.compile_expr(&args[1]);
                        self.emit(Op::GateCX);
                        return;
                    }
                    ("CZ", 2) => {
                        self.compile_expr(&args[0]);
                        self.compile_expr(&args[1]);
                        self.emit(Op::GateCZ);
                        return;
                    }
                    ("CCX" | "Toffoli", 3) => {
                        self.compile_expr(&args[0]);
                        self.compile_expr(&args[1]);
                        self.compile_expr(&args[2]);
                        self.emit(Op::GateCCX);
                        return;
                    }
                    ("Swap" | "SWAP", 2) => {
                        self.compile_expr(&args[0]);
                        self.compile_expr(&args[1]);
                        self.emit(Op::GateSwap);
                        return;
                    }
                    _ => {}
                }

                for a in args {
                    self.compile_expr(a);
                }

                // Direct user function call if known & exact arity
                if let Some(&fid) = self.func_ids.get(callee) {
                    if let Some(fdecl) = self.vm.funcs.get(callee) {
                        if fdecl.params.len() == args.len() {
                            self.emit(Op::CallDirect(fid, args.len() as u8));
                            return;
                        }
                    }
                }
                let nidx = self.intern_name(callee);
                self.emit(Op::CallNamed(nidx, args.len() as u8));
            }
            // Rare expressions fall back to AST interpreter
            Expr::MapLit { .. }
            | Expr::TupleLit { .. }
            | Expr::FuncLit { .. }
            | Expr::QAlloc { .. }
            | Expr::ChanRecv { .. }
            | Expr::MakeChan { .. }
            | Expr::MethodCall { .. } => {
                self.fallback = true;
            }
        }
    }
}

/// Compiles all functions currently registered in `vm.funcs` into a `BytecodeModule`.
pub fn compile_module(vm: &QGoVM) -> BytecodeModule {
    let mut func_ids: HashMap<String, u32> = HashMap::with_capacity(vm.funcs.len());
    let mut ordered: Vec<(String, Arc<FuncDecl>)> = vm
        .funcs
        .iter()
        .map(|(k, v)| (k.clone(), Arc::clone(v)))
        .collect();
    ordered.sort_by(|a, b| a.0.cmp(&b.0));

    for (idx, (name, _)) in ordered.iter().enumerate() {
        func_ids.insert(name.clone(), idx as u32);
    }

    let mut funcs = Vec::with_capacity(ordered.len());
    for (name, fdecl) in &ordered {
        let mut c = FuncCompiler::new(vm, &func_ids);
        for p in &fdecl.params {
            c.alloc_local(&p.name);
            if p.ty.is_quantum() {
                c.quantum_locals.insert(p.name.clone());
            }
        }
        c.compile_block(&fdecl.body);
        if !c.fallback {
            c.emit(Op::ReturnVoid);
        }
        funcs.push(CompiledFunc {
            name: name.clone(),
            ast_ptr: Arc::as_ptr(fdecl) as usize,
            param_count: fdecl.params.len() as u16,
            num_locals: c.locals.len() as u16,
            ops: if c.fallback { Vec::new() } else { c.ops },
            consts: if c.fallback { Vec::new() } else { c.consts },
            names: if c.fallback { Vec::new() } else { c.names },
            layouts: if c.fallback { Vec::new() } else { c.layouts },
            is_fallback_ast: c.fallback,
        });
    }

    // Rewrite `CallDirect(target_fid, argc)` pointing to a fallback function into `CallNamed`
    let fallback_flags: Vec<bool> = funcs.iter().map(|f| f.is_fallback_ast).collect();
    let func_names: Vec<String> = funcs.iter().map(|f| f.name.clone()).collect();
    for cf in &mut funcs {
        if cf.is_fallback_ast {
            continue;
        }
        for op in &mut cf.ops {
            if let Op::CallDirect(fid, argc) = *op {
                if fallback_flags.get(fid as usize).copied().unwrap_or(true) {
                    let target_name = func_names[fid as usize].clone();
                    let nidx = if let Some(pos) = cf.names.iter().position(|n| n == &target_name) {
                        pos as u16
                    } else {
                        let pos = cf.names.len() as u16;
                        cf.names.push(target_name);
                        pos
                    };
                    *op = Op::CallNamed(nidx, argc);
                }
            }
        }
    }

    BytecodeModule {
        compiled_func_count: vm.funcs.len(),
        funcs,
        func_ids,
    }
}

struct BcFrame {
    func_id: usize,
    ip: usize,
    bp: usize,
}

impl QGoVM {
    /// Ensures `self.bytecode` is compiled and up to date with `self.funcs`.
    pub(crate) fn ensure_bytecode_compiled(&mut self) {
        if self.bytecode.compiled_func_count != self.funcs.len() {
            self.bytecode = Arc::new(compile_module(self));
        }
    }

    /// Executes a compiled function `entry_fid` using the flat slot-based bytecode VM.
    pub(crate) fn exec_bytecode(
        &mut self,
        entry_fid: usize,
        init_args: Vec<VmVal>,
    ) -> Result<VmVal, String> {
        let bc = Arc::clone(&self.bytecode);
        let mut stack = std::mem::take(&mut self.bc_stack);
        let entry_bp = stack.len();
        let entry_num_locals = bc.funcs[entry_fid].num_locals as usize;
        for a in init_args {
            stack.push(a);
        }
        let target_len = entry_bp + entry_num_locals;
        if stack.len() < target_len {
            stack.resize(target_len, VmVal::Void);
        }

        let mut frames: Vec<BcFrame> = Vec::with_capacity(16);
        let mut ctrl_mask_stack: Vec<usize> = Vec::new();
        let mut cur_fid = entry_fid;
        let mut cur_func = &bc.funcs[cur_fid];
        let mut ops = cur_func.ops.as_slice();
        let mut ip: usize = 0;
        let mut bp: usize = entry_bp;

        let result: Result<VmVal, String> = loop {
            let op = ops[ip];
            ip += 1;

            match op {
                Op::LoadVoid => stack.push(VmVal::Void),
                Op::LoadBool(b) => stack.push(VmVal::Bool(b)),
                Op::LoadInt(n) => stack.push(VmVal::Int(n as i64)),
                Op::LoadConst(idx) => {
                    stack.push(cur_func.consts[idx as usize].fast_clone());
                }
                Op::LoadLocal(slot) => {
                    let v = stack[bp + slot as usize].fast_clone();
                    stack.push(v);
                }
                Op::StoreLocal(slot) => {
                    let v = stack.pop().unwrap_or(VmVal::Void);
                    stack[bp + slot as usize] = v;
                }
                Op::Pop => {
                    let _ = stack.pop();
                }
                Op::IncLocal(slot, delta) => {
                    let idx = bp + slot as usize;
                    if let VmVal::Int(ref mut n) = stack[idx] {
                        *n = n.wrapping_add(delta as i64);
                    } else {
                        let v = stack[idx].as_int().wrapping_add(delta as i64);
                        stack[idx] = VmVal::Int(v);
                    }
                }
                Op::JumpIfLocalLtLocal(lslot, rslot, exit_pc) => {
                    let cond = match (&stack[bp + lslot as usize], &stack[bp + rslot as usize]) {
                        (VmVal::Int(a), VmVal::Int(b)) => *a < *b,
                        (a, b) => a.as_int() < b.as_int(),
                    };
                    if !cond {
                        ip = exit_pc as usize;
                    }
                }
                Op::JumpIfLocalLtConst(lslot, cidx, exit_pc) => {
                    let cond = match (
                        &stack[bp + lslot as usize],
                        &cur_func.consts[cidx as usize],
                    ) {
                        (VmVal::Int(a), VmVal::Int(b)) => *a < *b,
                        (a, b) => a.as_int() < b.as_int(),
                    };
                    if !cond {
                        ip = exit_pc as usize;
                    }
                }
                Op::Add => {
                    let r = stack.pop().unwrap_or(VmVal::Void);
                    if let Some(top) = stack.last_mut() {
                        match (top, r) {
                            (VmVal::Int(a), VmVal::Int(b)) => *a = a.wrapping_add(b),
                            (VmVal::Float(a), VmVal::Float(b)) => *a += b,
                            (t, r) => Self::bc_slow_add(t, r),
                        }
                    }
                }
                Op::Sub => {
                    let r = stack.pop().unwrap_or(VmVal::Void);
                    if let Some(top) = stack.last_mut() {
                        match (top, r) {
                            (VmVal::Int(a), VmVal::Int(b)) => *a = a.wrapping_sub(b),
                            (VmVal::Float(a), VmVal::Float(b)) => *a -= b,
                            (t, r) => Self::bc_slow_sub(t, r),
                        }
                    }
                }
                Op::Mul => {
                    let r = stack.pop().unwrap_or(VmVal::Void);
                    if let Some(top) = stack.last_mut() {
                        match (top, r) {
                            (VmVal::Int(a), VmVal::Int(b)) => *a = a.wrapping_mul(b),
                            (VmVal::Float(a), VmVal::Float(b)) => *a *= b,
                            (t, r) => Self::bc_slow_mul(t, r),
                        }
                    }
                }
                Op::Div => {
                    let r = stack.pop().unwrap_or(VmVal::Void);
                    if let Some(top) = stack.last_mut() {
                        match (top, r) {
                            (VmVal::Int(a), VmVal::Int(b)) => {
                                *a = if b != 0 { *a / b } else { 0 };
                            }
                            (VmVal::Float(a), VmVal::Float(b)) => {
                                *a = if b.abs() > 1e-15 { *a / b } else { 0.0 };
                            }
                            (t, r) => Self::bc_slow_div(t, r),
                        }
                    }
                }
                Op::Rem => {
                    let r = stack.pop().unwrap_or(VmVal::Void);
                    if let Some(top) = stack.last_mut() {
                        match (top, r) {
                            (VmVal::Int(a), VmVal::Int(b)) => {
                                *a = if b != 0 { *a % b } else { 0 };
                            }
                            (t, r) => {
                                let bi = r.as_int();
                                let ai = t.as_int();
                                *t = VmVal::Int(if bi != 0 { ai % bi } else { 0 });
                            }
                        }
                    }
                }
                Op::BitAnd => {
                    let r = stack.pop().unwrap_or(VmVal::Void).as_int();
                    if let Some(top) = stack.last_mut() {
                        let a = top.as_int();
                        *top = VmVal::Int(a & r);
                    }
                }
                Op::BitOr => {
                    let r = stack.pop().unwrap_or(VmVal::Void).as_int();
                    if let Some(top) = stack.last_mut() {
                        let a = top.as_int();
                        *top = VmVal::Int(a | r);
                    }
                }
                Op::BitXor => {
                    let r = stack.pop().unwrap_or(VmVal::Void).as_int();
                    if let Some(top) = stack.last_mut() {
                        let a = top.as_int();
                        *top = VmVal::Int(a ^ r);
                    }
                }
                Op::Shl => {
                    let r = stack.pop().unwrap_or(VmVal::Void).as_int();
                    if let Some(top) = stack.last_mut() {
                        let a = top.as_int();
                        *top = VmVal::Int(a.wrapping_shl(r as u32));
                    }
                }
                Op::Shr => {
                    let r = stack.pop().unwrap_or(VmVal::Void).as_int();
                    if let Some(top) = stack.last_mut() {
                        let a = top.as_int();
                        *top = VmVal::Int(a.wrapping_shr(r as u32));
                    }
                }
                Op::Eq => {
                    let r = stack.pop().unwrap_or(VmVal::Void);
                    if let Some(top) = stack.last_mut() {
                        let b = match (&*top, &r) {
                            (VmVal::Int(a), VmVal::Int(b)) => a == b,
                            (VmVal::Bool(a), VmVal::Bool(b)) => a == b,
                            _ => Self::bc_slow_eq(top, &r),
                        };
                        *top = VmVal::Bool(b);
                    }
                }
                Op::Neq => {
                    let r = stack.pop().unwrap_or(VmVal::Void);
                    if let Some(top) = stack.last_mut() {
                        let b = match (&*top, &r) {
                            (VmVal::Int(a), VmVal::Int(b)) => a != b,
                            (VmVal::Bool(a), VmVal::Bool(b)) => a != b,
                            _ => !Self::bc_slow_eq(top, &r),
                        };
                        *top = VmVal::Bool(b);
                    }
                }
                Op::Lt => {
                    let r = stack.pop().unwrap_or(VmVal::Void);
                    if let Some(top) = stack.last_mut() {
                        let b = match (&*top, &r) {
                            (VmVal::Int(a), VmVal::Int(b)) => a < b,
                            (VmVal::Float(a), VmVal::Float(b)) => a < b,
                            (l, r) if matches!(l, VmVal::Float(_)) || matches!(r, VmVal::Float(_)) => {
                                l.as_float() < r.as_float()
                            }
                            (l, r) => l.as_int() < r.as_int(),
                        };
                        *top = VmVal::Bool(b);
                    }
                }
                Op::Le => {
                    let r = stack.pop().unwrap_or(VmVal::Void);
                    if let Some(top) = stack.last_mut() {
                        let b = match (&*top, &r) {
                            (VmVal::Int(a), VmVal::Int(b)) => a <= b,
                            (VmVal::Float(a), VmVal::Float(b)) => a <= b,
                            (l, r) if matches!(l, VmVal::Float(_)) || matches!(r, VmVal::Float(_)) => {
                                l.as_float() <= r.as_float()
                            }
                            (l, r) => l.as_int() <= r.as_int(),
                        };
                        *top = VmVal::Bool(b);
                    }
                }
                Op::Gt => {
                    let r = stack.pop().unwrap_or(VmVal::Void);
                    if let Some(top) = stack.last_mut() {
                        let b = match (&*top, &r) {
                            (VmVal::Int(a), VmVal::Int(b)) => a > b,
                            (VmVal::Float(a), VmVal::Float(b)) => a > b,
                            (l, r) if matches!(l, VmVal::Float(_)) || matches!(r, VmVal::Float(_)) => {
                                l.as_float() > r.as_float()
                            }
                            (l, r) => l.as_int() > r.as_int(),
                        };
                        *top = VmVal::Bool(b);
                    }
                }
                Op::Ge => {
                    let r = stack.pop().unwrap_or(VmVal::Void);
                    if let Some(top) = stack.last_mut() {
                        let b = match (&*top, &r) {
                            (VmVal::Int(a), VmVal::Int(b)) => a >= b,
                            (VmVal::Float(a), VmVal::Float(b)) => a >= b,
                            (l, r) if matches!(l, VmVal::Float(_)) || matches!(r, VmVal::Float(_)) => {
                                l.as_float() >= r.as_float()
                            }
                            (l, r) => l.as_int() >= r.as_int(),
                        };
                        *top = VmVal::Bool(b);
                    }
                }
                Op::Neg => {
                    let v = stack.pop().unwrap_or(VmVal::Void);
                    let out = match v {
                        VmVal::Float(f) => VmVal::Float(-f),
                        other => VmVal::Int(-other.as_int()),
                    };
                    stack.push(out);
                }
                Op::Not => {
                    let v = stack.pop().unwrap_or(VmVal::Void);
                    stack.push(VmVal::Bool(!v.as_bool()));
                }
                Op::BitNot => {
                    let v = stack.pop().unwrap_or(VmVal::Void);
                    stack.push(VmVal::Int(!v.as_int()));
                }
                Op::Jump(target) => {
                    ip = target as usize;
                }
                Op::JumpIfFalse(target) => {
                    let v = stack.pop().unwrap_or(VmVal::Void);
                    if !v.as_bool() {
                        ip = target as usize;
                    }
                }
                Op::JumpIfTrue(target) => {
                    let v = stack.pop().unwrap_or(VmVal::Void);
                    if v.as_bool() {
                        ip = target as usize;
                    }
                }
                Op::JumpIfFalseKeep(target) => {
                    let v = stack.pop().unwrap_or(VmVal::Void);
                    if !v.as_bool() {
                        stack.push(VmVal::Bool(false));
                        ip = target as usize;
                    }
                }
                Op::JumpIfTrueKeep(target) => {
                    let v = stack.pop().unwrap_or(VmVal::Void);
                    if v.as_bool() {
                        stack.push(VmVal::Bool(true));
                        ip = target as usize;
                    }
                }
                Op::MakeSlice(n) => {
                    let count = n as usize;
                    let start = stack.len() - count;
                    let elems: Vec<VmVal> = stack.drain(start..).collect();
                    let val = self.alloc_slice_val(elems);
                    stack.push(val);
                }
                Op::MakeStruct(lid, n) => {
                    let count = n as usize;
                    let start = stack.len() - count;
                    let fields: Vec<VmVal> = stack.drain(start..).collect();
                    let layout = Arc::clone(&cur_func.layouts[lid as usize]);
                    let val = self.alloc_struct_val_indexed(layout, fields);
                    stack.push(val);
                }
                Op::IndexGet => {
                    let idx_val = stack.pop().unwrap_or(VmVal::Void);
                    let bval = stack.pop().unwrap_or(VmVal::Void);
                    let out = match bval {
                        VmVal::Slice(s) => {
                            let idx = idx_val.as_int().max(0) as usize;
                            s.elems.get(idx).map(|v| v.fast_clone()).unwrap_or(VmVal::Void)
                        }
                        VmVal::Str(s) => {
                            let idx = idx_val.as_int().max(0) as usize;
                            VmVal::Int(s.as_bytes().get(idx).copied().unwrap_or(0) as i64)
                        }
                        VmVal::Map(m) => {
                            if let Some(ks) = idx_val.as_str_ref() {
                                m.get(ks).cloned().unwrap_or(VmVal::Void)
                            } else {
                                m.get(&idx_val.as_str()).cloned().unwrap_or(VmVal::Void)
                            }
                        }
                        VmVal::QReg {
                            reg,
                            offset,
                            phys_base,
                            ..
                        } => {
                            let idx = idx_val.as_int().max(0) as u32;
                            VmVal::QReg {
                                reg,
                                offset: offset + idx,
                                width: 1,
                                phys_base: if phys_base != PHYS_UNMAPPED {
                                    phys_base + idx
                                } else {
                                    PHYS_UNMAPPED
                                },
                            }
                        }
                        _ => VmVal::Void,
                    };
                    stack.push(out);
                }
                Op::SliceGet(has_start, has_end) => {
                    let e_opt = if has_end {
                        Some(stack.pop().unwrap_or(VmVal::Void).as_int().max(0) as usize)
                    } else {
                        None
                    };
                    let s_idx = if has_start {
                        stack.pop().unwrap_or(VmVal::Void).as_int().max(0) as usize
                    } else {
                        0
                    };
                    let bval = stack.pop().unwrap_or(VmVal::Void);
                    let out = match bval {
                        VmVal::Slice(sl) => {
                            let len = sl.elems.len();
                            let s = s_idx.min(len);
                            let e = e_opt.unwrap_or(len).min(len).max(s);
                            self.alloc_slice_val(sl.elems[s..e].to_vec())
                        }
                        VmVal::Str(st) => {
                            let len = st.len();
                            let s = s_idx.min(len);
                            let e = e_opt.unwrap_or(len).min(len).max(s);
                            VmVal::str_val(&st[s..e])
                        }
                        VmVal::QReg {
                            reg,
                            offset,
                            width,
                            phys_base,
                        } => {
                            let w = width as usize;
                            let s = s_idx.min(w);
                            let e = e_opt.unwrap_or(w).min(w).max(s);
                            VmVal::QReg {
                                reg,
                                offset: offset + s as u32,
                                width: (e - s) as u32,
                                phys_base: if phys_base != PHYS_UNMAPPED {
                                    phys_base + s as u32
                                } else {
                                    PHYS_UNMAPPED
                                },
                            }
                        }
                        other => other,
                    };
                    stack.push(out);
                }
                Op::IndexSetLocal(slot) => {
                    let new_val = stack.pop().unwrap_or(VmVal::Void);
                    let idx_val = stack.pop().unwrap_or(VmVal::Void);
                    let local_idx = bp + slot as usize;
                    let mut base_val = std::mem::replace(&mut stack[local_idx], VmVal::Void);
                    match base_val {
                        VmVal::Slice(ref mut s_arc) => {
                            let idx = idx_val.as_int().max(0) as usize;
                            let s = Arc::make_mut(s_arc);
                            if idx < s.elems.len() {
                                if let Some(h) = s.gc {
                                    self.gc.set_slice_elem(h, idx, new_val.gc_handle());
                                }
                                s.elems[idx] = new_val;
                            }
                        }
                        VmVal::Map(ref mut m_arc) => {
                            let key = idx_val
                                .as_str_ref()
                                .map(|s| s.to_owned())
                                .unwrap_or_else(|| idx_val.as_str());
                            Arc::make_mut(m_arc).insert(key, new_val);
                        }
                        _ => {}
                    }
                    stack[local_idx] = base_val;
                }
                Op::GetField(name_idx) => {
                    let bval = stack.pop().unwrap_or(VmVal::Void);
                    let out = if let VmVal::Struct(st) = bval {
                        let fname = cur_func.names[name_idx as usize].as_str();
                        if let Some(fidx) = st.layout.find_field(fname) {
                            st.fields
                                .get(fidx)
                                .map(|v| v.fast_clone())
                                .unwrap_or(VmVal::Void)
                        } else {
                            VmVal::Void
                        }
                    } else {
                        VmVal::Void
                    };
                    stack.push(out);
                }
                Op::SetFieldLocal(slot, name_idx) => {
                    let new_val = stack.pop().unwrap_or(VmVal::Void);
                    let local_idx = bp + slot as usize;
                    let mut base_val = std::mem::replace(&mut stack[local_idx], VmVal::Void);
                    if let VmVal::Struct(ref mut st_arc) = base_val {
                        let fname = cur_func.names[name_idx as usize].as_str();
                        let st = Arc::make_mut(st_arc);
                        if let Some(fidx) = st.layout.find_field(fname) {
                            if let Some(h) = st.gc {
                                self.gc.set_struct_field_idx(h, fidx, new_val.gc_handle());
                            }
                            if fidx < st.fields.len() {
                                st.fields[fidx] = new_val;
                            }
                        }
                    }
                    stack[local_idx] = base_val;
                }
                Op::Len => {
                    let v = stack.pop().unwrap_or(VmVal::Void);
                    let n = match v {
                        VmVal::Str(s) => s.len() as i64,
                        VmVal::Slice(s) => s.elems.len() as i64,
                        VmVal::Map(m) => m.len() as i64,
                        VmVal::QReg { width, .. } => width as i64,
                        _ => 0,
                    };
                    stack.push(VmVal::Int(n));
                }
                Op::ByteAt => {
                    let idx = stack.pop().unwrap_or(VmVal::Void).as_int().max(0) as usize;
                    let sv = stack.pop().unwrap_or(VmVal::Void);
                    let b = if let Some(s) = sv.as_str_ref() {
                        s.as_bytes().get(idx).copied().unwrap_or(0) as i64
                    } else {
                        sv.as_str().as_bytes().get(idx).copied().unwrap_or(0) as i64
                    };
                    stack.push(VmVal::Int(b));
                }
                Op::AppendLocal(slot, argc) => {
                    let count = argc as usize;
                    let start = stack.len() - count;
                    let local_idx = bp + slot as usize;
                    let cur = std::mem::replace(&mut stack[local_idx], VmVal::Void);
                    if let VmVal::Slice(mut slice_arc) = cur {
                        if Arc::strong_count(&slice_arc) == 1 {
                            let slice_obj = Arc::make_mut(&mut slice_arc);
                            let gc_h = slice_obj.gc;
                            for elem in stack.drain(start..) {
                                let ch = self.elem_gc_handle_pub(&elem);
                                if let Some(h) = gc_h {
                                    self.gc.push_slice_child(h, ch);
                                }
                                slice_obj.elems.push(elem);
                            }
                            stack[local_idx] = VmVal::Slice(slice_arc);
                        } else {
                            let new_elems: Vec<VmVal> = stack.drain(start..).collect();
                            let mut v = Vec::with_capacity(slice_arc.elems.len() + new_elems.len());
                            v.extend(slice_arc.elems.iter().cloned());
                            v.extend(new_elems);
                            stack[local_idx] = self.alloc_slice_val(v);
                        }
                    } else {
                        let new_elems: Vec<VmVal> = stack.drain(start..).collect();
                        stack[local_idx] = self.alloc_slice_val(new_elems);
                    }
                }
                Op::StrAppendLocal(slot) => {
                    let rhs = stack.pop().unwrap_or(VmVal::Void);
                    let local_idx = bp + slot as usize;
                    match (&mut stack[local_idx], rhs) {
                        (VmVal::Str(l_arc), VmVal::Str(r_arc)) => {
                            Arc::make_mut(l_arc).push_str(r_arc.as_str());
                        }
                        (VmVal::Int(a), VmVal::Int(b)) => {
                            *a = a.wrapping_add(b);
                        }
                        (VmVal::Float(a), VmVal::Float(b)) => {
                            *a += b;
                        }
                        (lhs_slot, r) => {
                            let l = std::mem::replace(lhs_slot, VmVal::Void);
                            *lhs_slot = match (&l, &r) {
                                (VmVal::Float(_), _) | (_, VmVal::Float(_)) => {
                                    VmVal::Float(l.as_float() + r.as_float())
                                }
                                _ => VmVal::Int(l.as_int().wrapping_add(r.as_int())),
                            };
                        }
                    }
                }
                Op::CallDirect(target_fid, argc) => {
                    let callee_fid = target_fid as usize;
                    let callee_bp = stack.len() - (argc as usize);
                    let callee_func = &bc.funcs[callee_fid];
                    let needed = callee_bp + callee_func.num_locals as usize;
                    if stack.len() < needed {
                        stack.resize(needed, VmVal::Void);
                    }
                    frames.push(BcFrame {
                        func_id: cur_fid,
                        ip,
                        bp,
                    });
                    cur_fid = callee_fid;
                    cur_func = callee_func;
                    ops = cur_func.ops.as_slice();
                    ip = 0;
                    bp = callee_bp;
                }
                Op::CallNamed(name_idx, argc) => {
                    let count = argc as usize;
                    let start = stack.len() - count;
                    let args: Vec<VmVal> = stack.drain(start..).collect();
                    let callee = cur_func.names[name_idx as usize].clone();
                    // Restore stack into `self.bc_stack` so GC/re-entrant calls see all live roots
                    self.bc_stack = stack;
                    let empty_vars = HashMap::new();
                    let call_res = self.eval_call(&callee, args, &empty_vars);
                    stack = std::mem::take(&mut self.bc_stack);
                    match call_res {
                        Ok(res) => stack.push(res),
                        Err(e) => break Err(e),
                    }
                }
                Op::Return => {
                    let ret_val = stack.pop().unwrap_or(VmVal::Void);
                    stack.truncate(bp);
                    if self.gc.should_collect() {
                        self.bc_stack = stack;
                        let empty_vars = HashMap::new();
                        self.collect_gc_roots_and_sweep(&empty_vars, Some(&ret_val));
                        stack = std::mem::take(&mut self.bc_stack);
                    }
                    if let Some(prev) = frames.pop() {
                        stack.push(ret_val);
                        cur_fid = prev.func_id;
                        cur_func = &bc.funcs[cur_fid];
                        ops = cur_func.ops.as_slice();
                        ip = prev.ip;
                        bp = prev.bp;
                    } else {
                        break Ok(ret_val);
                    }
                }
                Op::ReturnVoid => {
                    stack.truncate(bp);
                    if self.gc.should_collect() {
                        self.bc_stack = stack;
                        let empty_vars = HashMap::new();
                        self.collect_gc_roots_and_sweep(&empty_vars, None);
                        stack = std::mem::take(&mut self.bc_stack);
                    }
                    if let Some(prev) = frames.pop() {
                        stack.push(VmVal::Void);
                        cur_fid = prev.func_id;
                        cur_func = &bc.funcs[cur_fid];
                        ops = cur_func.ops.as_slice();
                        ip = prev.ip;
                        bp = prev.bp;
                    } else {
                        break Ok(VmVal::Void);
                    }
                }
                Op::Gate1Q(tag) => {
                    let q = stack.pop().unwrap_or(VmVal::Void);
                    let kind = tag.to_mir();
                    self.exec_direct_1q_gate(&kind, &q);
                    stack.push(VmVal::Void);
                }
                Op::GateRot(tag) => {
                    let q = stack.pop().unwrap_or(VmVal::Void);
                    let theta = stack.pop().unwrap_or(VmVal::Void).as_float();
                    let kind = match tag {
                        GateRotTag::Rx => MirGateKind::Rx(theta),
                        GateRotTag::Ry => MirGateKind::Ry(theta),
                        GateRotTag::Rz => MirGateKind::Rz(theta),
                        GateRotTag::Phase => MirGateKind::Phase(theta),
                    };
                    self.exec_direct_1q_gate(&kind, &q);
                    stack.push(VmVal::Void);
                }
                Op::GateCX => {
                    let tq = stack.pop().unwrap_or(VmVal::Void);
                    let cq = stack.pop().unwrap_or(VmVal::Void);
                    self.exec_direct_2q_gate(&MirGateKind::X, &cq, &tq);
                    stack.push(VmVal::Void);
                }
                Op::GateCZ => {
                    let tq = stack.pop().unwrap_or(VmVal::Void);
                    let cq = stack.pop().unwrap_or(VmVal::Void);
                    self.exec_direct_2q_gate(&MirGateKind::Z, &cq, &tq);
                    stack.push(VmVal::Void);
                }
                Op::GateCCX => {
                    let tq = stack.pop().unwrap_or(VmVal::Void);
                    let c1 = stack.pop().unwrap_or(VmVal::Void);
                    let c0 = stack.pop().unwrap_or(VmVal::Void);
                    if self.recording_is_empty() {
                        if let (Some(i0), Some(i1), Some(it)) = (
                            c0.phys_qubit_idx(0),
                            c1.phys_qubit_idx(0),
                            tq.phys_qubit_idx(0),
                        ) {
                            let cm = self.active_ctrl_mask() | (1usize << i0) | (1usize << i1);
                            self.q_apply_gate_idx(&MirGateKind::X, cm, it);
                            stack.push(VmVal::Void);
                            continue;
                        }
                    }
                    self.bc_stack = stack;
                    let empty_vars = HashMap::new();
                    let call_res = self.eval_call("CCX", vec![c0, c1, tq], &empty_vars);
                    stack = std::mem::take(&mut self.bc_stack);
                    if let Err(e) = call_res {
                        break Err(e);
                    }
                    stack.push(VmVal::Void);
                }
                Op::GateSwap => {
                    let q1 = stack.pop().unwrap_or(VmVal::Void);
                    let q0 = stack.pop().unwrap_or(VmVal::Void);
                    if self.recording_is_empty() {
                        if let (
                            VmVal::QReg {
                                width: w0,
                                phys_base: b0,
                                ..
                            },
                            VmVal::QReg {
                                width: w1,
                                phys_base: b1,
                                ..
                            },
                        ) = (&q0, &q1)
                        {
                            if *b0 != PHYS_UNMAPPED && *b1 != PHYS_UNMAPPED {
                                let n = (*w0).min(*w1) as usize;
                                let cm = self.active_ctrl_mask();
                                for b in 0..n {
                                    self.q_apply_swap_idx(cm, *b0 as usize + b, *b1 as usize + b);
                                }
                                stack.push(VmVal::Void);
                                continue;
                            }
                        }
                    }
                    self.bc_stack = stack;
                    let empty_vars = HashMap::new();
                    let call_res = self.eval_call("SWAP", vec![q0, q1], &empty_vars);
                    stack = std::mem::take(&mut self.bc_stack);
                    if let Err(e) = call_res {
                        break Err(e);
                    }
                    stack.push(VmVal::Void);
                }
                Op::CtrlPush(n) => {
                    let count = n as usize;
                    let start = stack.len() - count;
                    let prev_mask = self.active_ctrl_mask();
                    ctrl_mask_stack.push(prev_mask);
                    let mut add_mask = 0usize;
                    for slot_val in &stack[start..] {
                        if let VmVal::QReg {
                            width, phys_base, ..
                        } = slot_val
                        {
                            if *phys_base != PHYS_UNMAPPED {
                                for b in 0..(*width as usize) {
                                    add_mask |= 1usize << (*phys_base as usize + b);
                                }
                            } else {
                                for w in slot_val.wires() {
                                    if let Some(&idx) = self.sim.wire_map.get(&w) {
                                        add_mask |= 1usize << idx;
                                    }
                                }
                            }
                        }
                    }
                    stack.truncate(start);
                    self.set_active_ctrl_mask(prev_mask | add_mask);
                }
                Op::CtrlPop => {
                    if let Some(prev) = ctrl_mask_stack.pop() {
                        self.set_active_ctrl_mask(prev);
                    }
                }
                Op::Measure => {
                    let qval = stack.pop().unwrap_or(VmVal::Void);
                    let wires = qval.wires();
                    let mut acc = 0i64;
                    for (bit, w) in wires.iter().enumerate() {
                        let b = self.q_measure_wire(w);
                        if b != 0 {
                            acc |= 1i64 << bit;
                        }
                    }
                    stack.push(VmVal::Int(acc));
                }
                Op::ProbZero => {
                    let q = stack.pop().unwrap_or(VmVal::Void);
                    let p = if let Some(idx) = q.phys_qubit_idx(0) {
                        self.q_prob_zero_idx(idx)
                    } else if let Some(w) = q.wires().first() {
                        if let Some(ref stab) = self.stab_sim {
                            stab.prob_zero(w)
                        } else {
                            self.sim.flush_all_1q();
                            self.sim.prob_zero(w)
                        }
                    } else {
                        1.0
                    };
                    stack.push(VmVal::Float(p));
                }
            }
        };

        // Ensure stack is truncated back to entry_bp on error & restored into `self.bc_stack`
        if result.is_err() {
            stack.truncate(entry_bp);
        }
        self.bc_stack = stack;
        result
    }

    #[cold]
    #[inline(never)]
    fn bc_slow_add(top: &mut VmVal, r: VmVal) {
        let l = std::mem::replace(top, VmVal::Void);
        *top = match (l, r) {
            (VmVal::Float(a), VmVal::Int(b)) => VmVal::Float(a + b as f64),
            (VmVal::Int(a), VmVal::Float(b)) => VmVal::Float(a as f64 + b),
            (VmVal::Str(a), VmVal::Str(b)) => {
                let mut s = String::with_capacity(a.len() + b.len());
                s.push_str(a.as_str());
                s.push_str(b.as_str());
                VmVal::str_val(s)
            }
            (VmVal::Complex(ar, ai), VmVal::Complex(br, bi)) => VmVal::Complex(ar + br, ai + bi),
            (a, b) => VmVal::Int(a.as_int().wrapping_add(b.as_int())),
        };
    }

    #[cold]
    #[inline(never)]
    fn bc_slow_sub(top: &mut VmVal, r: VmVal) {
        let l = std::mem::replace(top, VmVal::Void);
        *top = match (l, r) {
            (VmVal::Float(a), VmVal::Int(b)) => VmVal::Float(a - b as f64),
            (VmVal::Int(a), VmVal::Float(b)) => VmVal::Float(a as f64 - b),
            (VmVal::Complex(ar, ai), VmVal::Complex(br, bi)) => VmVal::Complex(ar - br, ai - bi),
            (a, b) => VmVal::Int(a.as_int().wrapping_sub(b.as_int())),
        };
    }

    #[cold]
    #[inline(never)]
    fn bc_slow_mul(top: &mut VmVal, r: VmVal) {
        let l = std::mem::replace(top, VmVal::Void);
        *top = match (l, r) {
            (VmVal::Float(a), VmVal::Int(b)) => VmVal::Float(a * b as f64),
            (VmVal::Int(a), VmVal::Float(b)) => VmVal::Float(a as f64 * b),
            (VmVal::Complex(ar, ai), VmVal::Complex(br, bi)) => {
                VmVal::Complex(ar * br - ai * bi, ar * bi + ai * br)
            }
            (a, b) => VmVal::Int(a.as_int().wrapping_mul(b.as_int())),
        };
    }

    #[cold]
    #[inline(never)]
    fn bc_slow_div(top: &mut VmVal, r: VmVal) {
        let l = std::mem::replace(top, VmVal::Void);
        *top = match (l, r) {
            (VmVal::Float(a), VmVal::Int(b)) => {
                let bf = b as f64;
                VmVal::Float(if bf.abs() > 1e-15 { a / bf } else { 0.0 })
            }
            (VmVal::Int(a), VmVal::Float(b)) => {
                VmVal::Float(if b.abs() > 1e-15 { a as f64 / b } else { 0.0 })
            }
            (VmVal::Complex(ar, ai), VmVal::Complex(br, bi)) => {
                let d = br * br + bi * bi;
                if d > 1e-18 {
                    VmVal::Complex((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
                } else {
                    VmVal::Complex(0.0, 0.0)
                }
            }
            (a, b) => {
                let bi = b.as_int();
                VmVal::Int(if bi != 0 { a.as_int() / bi } else { 0 })
            }
        };
    }

    #[cold]
    #[inline(never)]
    fn bc_slow_eq(l: &VmVal, r: &VmVal) -> bool {
        match (l, r) {
            (VmVal::Float(a), VmVal::Float(b)) => (a - b).abs() < 1e-12,
            (VmVal::Float(_), _) | (_, VmVal::Float(_)) => (l.as_float() - r.as_float()).abs() < 1e-12,
            (VmVal::Complex(ar, ai), VmVal::Complex(br, bi)) => {
                (ar - br).abs() < 1e-12 && (ai - bi).abs() < 1e-12
            }
            _ => l == r,
        }
    }
}
