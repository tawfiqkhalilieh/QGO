//! `QGoVM`: Hybrid Classical-Quantum Virtual Machine & Interpreter.
//! Executes full QGo programs (classical structs, slices, strings, loops, recursion, file I/O)
//! tightly coupled with the live `StatevectorSim` quantum statevector engine.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use qgo_mir::{
    apply_controls_to_stmt, invert_stmts, MirGateKind, MirStmt, QubitWire,
};
use qgo_opt::{
    flatten_conjugates, synthesize_cuccaro_adder, synthesize_draper_qft_adder, SynthMode,
};
use qgo_syntax::{
    BinOp, Block, ConstExpr, Expr, FuncDecl, ModKind, SourceFile, Stmt, TopLevelDecl, TypeExpr,
    UnOp,
};
use crate::gc::{ClassicalHeapGC, GcHandle};
use crate::StatevectorSim;

/// Bounded/unbuffered Go-style thread-safe channel shared across `go` goroutines.
#[derive(Debug)]
pub struct QgoChannel {
    state: Mutex<(VecDeque<VmVal>, bool)>,
    cap: usize,
    cvar: Condvar,
}

impl QgoChannel {
    pub fn new(cap: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new((VecDeque::new(), false)),
            cap: cap.max(1),
            cvar: Condvar::new(),
        })
    }

    pub fn send(&self, val: VmVal) -> Result<(), String> {
        let mut st = self.state.lock().unwrap();
        while !st.1 && st.0.len() >= self.cap {
            st = self.cvar.wait(st).unwrap();
        }
        if st.1 {
            return Err("send on closed channel".to_string());
        }
        st.0.push_back(val);
        self.cvar.notify_all();
        Ok(())
    }

    pub fn try_send(&self, val: VmVal) -> Result<bool, String> {
        let mut st = self.state.lock().unwrap();
        if st.1 {
            return Err("send on closed channel".to_string());
        }
        if st.0.len() >= self.cap {
            return Ok(false);
        }
        st.0.push_back(val);
        self.cvar.notify_all();
        Ok(true)
    }

    pub fn recv(&self) -> Option<VmVal> {
        let mut st = self.state.lock().unwrap();
        while st.0.is_empty() && !st.1 {
            st = self.cvar.wait(st).unwrap();
        }
        let v = st.0.pop_front();
        self.cvar.notify_all();
        v
    }

    pub fn try_recv(&self) -> Option<Option<VmVal>> {
        let mut st = self.state.lock().unwrap();
        if let Some(v) = st.0.pop_front() {
            self.cvar.notify_all();
            return Some(Some(v));
        }
        if st.1 {
            return Some(None);
        }
        None
    }

    pub fn close(&self) {
        let mut st = self.state.lock().unwrap();
        st.1 = true;
        self.cvar.notify_all();
    }
}

/// Sentinel value for `VmVal::QReg::phys_base` when qubits are symbolic or non-contiguous.
pub const PHYS_UNMAPPED: u32 = u32::MAX;

/// Copy-on-Write slice payload with optional Tri-Color GC handle.
#[derive(Debug, Clone)]
pub struct SliceObj {
    pub elems: Vec<VmVal>,
    pub gc: Option<GcHandle>,
}

/// Shared field-index layout for a QGo struct type (eliminates per-instance HashMaps).
#[derive(Debug, Clone)]
pub struct StructLayout {
    pub name: Arc<str>,
    pub field_names: Vec<String>,
    pub field_index: HashMap<String, usize>,
}

impl StructLayout {
    pub fn new(name: impl Into<Arc<str>>, field_names: Vec<String>) -> Arc<Self> {
        let mut field_index = HashMap::with_capacity(field_names.len());
        for (i, fname) in field_names.iter().enumerate() {
            field_index.insert(fname.clone(), i);
        }
        Arc::new(Self {
            name: name.into(),
            field_names,
            field_index,
        })
    }

    #[inline]
    pub fn find_field(&self, name: &str) -> Option<usize> {
        if self.field_names.len() <= 8 {
            self.field_names.iter().position(|n| n == name)
        } else {
            self.field_index.get(name).copied()
        }
    }
}

/// Copy-on-Write indexed struct instance payload.
#[derive(Debug, Clone)]
pub struct StructObj {
    pub layout: Arc<StructLayout>,
    pub fields: Vec<VmVal>,
    pub gc: Option<GcHandle>,
}

impl PartialEq for StructObj {
    fn eq(&self, other: &Self) -> bool {
        if self.layout.name != other.layout.name {
            return false;
        }
        if Arc::ptr_eq(&self.layout, &other.layout) || self.layout.field_names == other.layout.field_names {
            return self.fields == other.fields;
        }
        if self.fields.len() != other.fields.len() {
            return false;
        }
        for (name, &idx_a) in &self.layout.field_index {
            match other.layout.field_index.get(name) {
                Some(&idx_b) if self.fields[idx_a] == other.fields[idx_b] => {}
                _ => return false,
            }
        }
        true
    }
}

/// Shared closure payload (boxed behind `Arc` to keep `size_of::<VmVal>() <= 24`).
#[derive(Debug, Clone)]
pub struct ClosureObj {
    pub params: Vec<String>,
    pub body: Block,
    pub env: HashMap<String, VmVal>,
}

/// Runtime value in the Hybrid Classical-Quantum Virtual Machine (`QGoVM`).
/// Compact 24-byte representation with `Arc`-backed Copy-on-Write heap payloads (`Send + Sync`).
#[derive(Debug, Clone)]
pub enum VmVal {
    Void,
    Int(i64),
    Float(f64),
    Complex(f64, f64),
    Bool(bool),
    Str(Arc<String>),
    Slice(Arc<SliceObj>),
    Map(Arc<HashMap<String, VmVal>>),
    Chan(Arc<QgoChannel>),
    Tuple(Arc<Vec<VmVal>>),
    Closure(Arc<ClosureObj>),
    Struct(Arc<StructObj>),
    QReg {
        reg: Arc<String>,
        offset: u32,
        width: u32,
        phys_base: u32,
    },
}

impl PartialEq for VmVal {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (VmVal::Void, VmVal::Void) => true,
            (VmVal::Int(a), VmVal::Int(b)) => a == b,
            (VmVal::Float(a), VmVal::Float(b)) => a == b,
            (VmVal::Complex(ar, ai), VmVal::Complex(br, bi)) => ar == br && ai == bi,
            (VmVal::Bool(a), VmVal::Bool(b)) => a == b,
            (VmVal::Str(a), VmVal::Str(b)) => Arc::ptr_eq(a, b) || a == b,
            (VmVal::Slice(a), VmVal::Slice(b)) => Arc::ptr_eq(a, b) || a.elems == b.elems,
            (VmVal::Map(a), VmVal::Map(b)) => Arc::ptr_eq(a, b) || a == b,
            (VmVal::Tuple(a), VmVal::Tuple(b)) => Arc::ptr_eq(a, b) || a == b,
            (VmVal::Struct(a), VmVal::Struct(b)) => Arc::ptr_eq(a, b) || a == b,
            (
                VmVal::QReg {
                    reg: ra,
                    offset: oa,
                    width: wa,
                    ..
                },
                VmVal::QReg {
                    reg: rb,
                    offset: ob,
                    width: wb,
                    ..
                },
            ) => ra == rb && oa == ob && wa == wb,
            _ => false,
        }
    }
}

impl VmVal {
    /// Fast inline clone prioritizing copy-only scalar variants (`Int`, `Float`, `Bool`, `Void`).
    #[inline(always)]
    pub fn fast_clone(&self) -> Self {
        match self {
            VmVal::Int(n) => VmVal::Int(*n),
            VmVal::Float(f) => VmVal::Float(*f),
            VmVal::Bool(b) => VmVal::Bool(*b),
            VmVal::Void => VmVal::Void,
            other => other.clone(),
        }
    }

    #[inline]
    pub fn str_val(s: impl Into<String>) -> Self {
        VmVal::Str(Arc::new(s.into()))
    }

    #[inline]
    pub fn as_str_ref(&self) -> Option<&str> {
        match self {
            VmVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn phys_qubit_idx(&self, bit: usize) -> Option<usize> {
        match self {
            VmVal::QReg {
                width, phys_base, ..
            } if *phys_base != PHYS_UNMAPPED && bit < (*width as usize) => {
                Some(*phys_base as usize + bit)
            }
            _ => None,
        }
    }

    pub fn gc_handle(&self) -> Option<GcHandle> {
        match self {
            VmVal::Slice(s) => s.gc,
            VmVal::Struct(s) => s.gc,
            _ => None,
        }
    }

    pub fn collect_gc_roots(&self, out: &mut Vec<GcHandle>) {
        match self {
            VmVal::Slice(s) => {
                if let Some(handle) = s.gc {
                    out.push(handle);
                }
                for item in &s.elems {
                    item.collect_gc_roots(out);
                }
            }
            VmVal::Struct(s) => {
                if let Some(handle) = s.gc {
                    out.push(handle);
                }
                for v in &s.fields {
                    v.collect_gc_roots(out);
                }
            }
            _ => {}
        }
    }

    #[inline]
    pub fn as_int(&self) -> i64 {
        match self {
            VmVal::Int(n) => *n,
            VmVal::Bool(b) => *b as i64,
            VmVal::Float(f) => *f as i64,
            _ => 0,
        }
    }

    #[inline]
    pub fn as_float(&self) -> f64 {
        match self {
            VmVal::Float(f) => *f,
            VmVal::Int(n) => *n as f64,
            _ => 0.0,
        }
    }

    #[inline]
    pub fn as_bool(&self) -> bool {
        match self {
            VmVal::Bool(b) => *b,
            VmVal::Int(n) => *n != 0,
            VmVal::Str(s) => !s.is_empty(),
            _ => false,
        }
    }

    pub fn as_str(&self) -> String {
        match self {
            VmVal::Str(s) => s.as_ref().clone(),
            VmVal::Int(n) => n.to_string(),
            VmVal::Float(f) => format!("{}", f),
            VmVal::Complex(re, im) => format!("({}+{}i)", re, im),
            VmVal::Bool(b) => b.to_string(),
            VmVal::Void => "void".to_owned(),
            VmVal::Slice(s) => {
                let parts: Vec<String> = s.elems.iter().map(|v| v.as_str()).collect();
                format!("[{}]", parts.join(", "))
            }
            VmVal::Map(entries) => {
                let mut pairs: Vec<_> = entries.iter().collect();
                pairs.sort_by_key(|(k, _)| *k);
                let s: Vec<String> = pairs
                    .into_iter()
                    .map(|(k, v)| format!("{}: {}", k, v.as_str()))
                    .collect();
                format!("map[{}]", s.join(", "))
            }
            VmVal::Chan(_) => "<chan>".to_owned(),
            VmVal::Tuple(items) => {
                let parts: Vec<String> = items.iter().map(|v| v.as_str()).collect();
                format!("({})", parts.join(", "))
            }
            VmVal::Closure(_) => "<closure>".to_owned(),
            VmVal::Struct(st) => {
                let mut pairs: Vec<(&str, &VmVal)> = st
                    .layout
                    .field_names
                    .iter()
                    .enumerate()
                    .filter_map(|(i, k)| st.fields.get(i).map(|v| (k.as_str(), v)))
                    .collect();
                pairs.sort_by_key(|(k, _)| *k);
                let s: Vec<String> = pairs
                    .into_iter()
                    .map(|(k, v)| format!("{}: {}", k, v.as_str()))
                    .collect();
                format!("{}{{ {} }}", st.layout.name, s.join(", "))
            }
            VmVal::QReg {
                reg, offset, width, ..
            } => {
                format!("{}[{}..{}]", reg, offset, offset + width)
            }
        }
    }

    pub fn wires(&self) -> Vec<QubitWire> {
        match self {
            VmVal::QReg {
                reg, offset, width, ..
            } => {
                let off = *offset as usize;
                let w = *width as usize;
                (off..(off + w))
                    .map(|i| QubitWire::new(reg.as_ref().clone(), i))
                    .collect()
            }
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum FlowSignal {
    None,
    Return(VmVal),
    Break,
    Continue,
}

/// Logged Clifford operation for transparent promotion from `StabilizerSim` to `StatevectorSim`.
#[derive(Debug, Clone)]
enum CliffordLogOp {
    Gate1Q(MirGateKind, usize),
    Cx(usize, usize),
    Cz(usize, usize),
    Swap(usize, usize),
}

/// Hybrid Classical-Quantum Virtual Machine executing `.qg` AST/Bytecode modules with a live `StatevectorSim`
/// (and optional auto-promoting `StabilizerSim` Clifford fast-path) plus a Tri-Color Mark-and-Sweep GC.
pub struct QGoVM {
    pub consts: HashMap<String, VmVal>,
    pub const_uints: HashMap<String, usize>,
    pub structs: HashMap<String, Vec<(String, TypeExpr)>>,
    pub struct_layouts: HashMap<String, Arc<StructLayout>>,
    pub funcs: HashMap<String, Arc<FuncDecl>>,
    pub sim: StatevectorSim,
    /// Optional $O(N^2/64)$ bit-packed Clifford fast-path simulator (`with_auto_stabilizer(true)`).
    pub stab_sim: Option<crate::StabilizerSim>,
    clifford_allocs: Vec<(QubitWire, bool)>,
    clifford_log: Vec<CliffordLogOp>,
    pub gc: ClassicalHeapGC,
    pub net: Arc<Mutex<crate::net::NetRuntime>>,
    pub call_frame_stack: Vec<HashMap<String, VmVal>>,
    pub synth_mode: SynthMode,
    pub stdout: String,
    pub cli_args: Vec<String>,
    pub active_panic: Option<String>,
    next_qreg_id: usize,
    /// When non-empty, quantum gates are recorded into this buffer (for `adj` / `ctrl` transform)
    /// before being committed to `self.sim`.
    recording_stack: Vec<Vec<MirStmt>>,
    /// Active direct physical control bitmask for zero-alloc `ctrl(q)` fast path.
    active_ctrl_mask: usize,
    /// Per-call-frame stack of classical `defer Call(...)` expressions executed LIFO on return.
    defer_stack: Vec<Vec<Expr>>,
    /// Compiled slot-based bytecode module (lazily synchronized with `self.funcs`).
    pub(crate) bytecode: Arc<crate::bytecode::BytecodeModule>,
    /// Shared value stack for active bytecode frames (scanned as GC roots).
    pub(crate) bc_stack: Vec<VmVal>,
    /// Whether bytecode execution is enabled (`QGO_VM_MODE=ast` disables it for differential testing).
    pub use_bytecode: bool,
}

impl QGoVM {
    pub fn new(ast: &SourceFile, synth_mode: SynthMode) -> Self {
        let use_bytecode = std::env::var("QGO_VM_MODE")
            .map(|v| !v.eq_ignore_ascii_case("ast"))
            .unwrap_or(true);
        let auto_stab = std::env::var("QGO_BACKEND")
            .map(|v| v.eq_ignore_ascii_case("auto") || v.eq_ignore_ascii_case("stabilizer"))
            .unwrap_or(false);
        let mut vm = Self {
            consts: HashMap::new(),
            const_uints: HashMap::new(),
            structs: HashMap::new(),
            struct_layouts: HashMap::new(),
            funcs: HashMap::new(),
            sim: StatevectorSim::new(),
            stab_sim: if auto_stab {
                Some(crate::StabilizerSim::new())
            } else {
                None
            },
            clifford_allocs: Vec::new(),
            clifford_log: Vec::new(),
            gc: ClassicalHeapGC::new(),
            net: Arc::new(Mutex::new(crate::net::NetRuntime::new())),
            call_frame_stack: Vec::new(),
            synth_mode,
            stdout: String::new(),
            cli_args: Vec::new(),
            active_panic: None,
            next_qreg_id: 0,
            recording_stack: Vec::new(),
            active_ctrl_mask: 0,
            defer_stack: Vec::new(),
            bytecode: Arc::new(crate::bytecode::BytecodeModule::default()),
            bc_stack: Vec::with_capacity(256),
            use_bytecode,
        };
        vm.load_module(ast);
        vm
    }

    pub fn with_bytecode(mut self, enabled: bool) -> Self {
        self.use_bytecode = enabled;
        self
    }

    /// Enables transparent $O(N^2/64)$ `StabilizerSim` execution for Clifford circuits,
    /// automatically promoting to `StatevectorSim` if a non-Clifford gate is encountered.
    pub fn with_auto_stabilizer(mut self, enabled: bool) -> Self {
        self.stab_sim = if enabled {
            Some(crate::StabilizerSim::new())
        } else {
            None
        };
        self.clifford_allocs.clear();
        self.clifford_log.clear();
        self
    }

    /// Promotes an active `StabilizerSim` fast-path into `self.sim` (`StatevectorSim`) by replaying
    /// the recorded Clifford prefix. No-op if already in `StatevectorSim` mode.
    pub fn promote_to_statevector(&mut self) {
        if self.stab_sim.take().is_none() {
            return;
        }
        let allocs = std::mem::take(&mut self.clifford_allocs);
        for (w, is_anc) in allocs {
            self.sim.allocate_wire(w, is_anc);
        }
        let ops = std::mem::take(&mut self.clifford_log);
        for op in ops {
            match op {
                CliffordLogOp::Gate1Q(kind, t) => {
                    self.sim.apply_gate_fused_idx(&kind, 0, t);
                }
                CliffordLogOp::Cx(c, t) => {
                    self.sim.apply_gate_fused_idx(&MirGateKind::X, 1usize << c, t);
                }
                CliffordLogOp::Cz(c, t) => {
                    self.sim.apply_gate_fused_idx(&MirGateKind::Z, 1usize << c, t);
                }
                CliffordLogOp::Swap(a, b) => {
                    self.sim.apply_swap_idx(0, a, b);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn q_apply_gate_idx(&mut self, kind: &MirGateKind, ctrl_mask: usize, t_idx: usize) {
        if let Some(ref mut stab) = self.stab_sim {
            if stab.try_apply_clifford_idx(kind, ctrl_mask, t_idx) {
                match ctrl_mask.count_ones() {
                    0 => self.clifford_log.push(CliffordLogOp::Gate1Q(kind.clone(), t_idx)),
                    1 => {
                        let c = ctrl_mask.trailing_zeros() as usize;
                        if matches!(kind, MirGateKind::X) {
                            self.clifford_log.push(CliffordLogOp::Cx(c, t_idx));
                        } else {
                            self.clifford_log.push(CliffordLogOp::Cz(c, t_idx));
                        }
                    }
                    _ => {}
                }
                return;
            }
            self.promote_to_statevector();
        }
        self.sim.apply_gate_fused_idx(kind, ctrl_mask, t_idx);
    }

    /// Direct 2-qubit controlled gate (`CX`/`CZ`) supporting >64 qubits in `StabilizerSim` without bitmask overflow.
    #[inline]
    pub(crate) fn q_apply_2q_ctrl_idx(
        &mut self,
        kind: &MirGateKind,
        base_cm: usize,
        ctrl_idx: usize,
        t_idx: usize,
    ) {
        if let Some(ref mut stab) = self.stab_sim {
            if base_cm == 0 {
                match kind {
                    MirGateKind::X => {
                        stab.cx(ctrl_idx, t_idx);
                        self.clifford_log.push(CliffordLogOp::Cx(ctrl_idx, t_idx));
                        return;
                    }
                    MirGateKind::Z => {
                        stab.h(t_idx);
                        stab.cx(ctrl_idx, t_idx);
                        stab.h(t_idx);
                        self.clifford_log.push(CliffordLogOp::Cz(ctrl_idx, t_idx));
                        return;
                    }
                    _ => {}
                }
            }
            self.promote_to_statevector();
        }
        let cm = base_cm | (1usize << ctrl_idx);
        self.sim.apply_gate_fused_idx(kind, cm, t_idx);
    }

    #[inline]
    pub(crate) fn q_apply_swap_idx(&mut self, ctrl_mask: usize, t0: usize, t1: usize) {
        if let Some(ref mut stab) = self.stab_sim {
            if ctrl_mask == 0 {
                stab.swap(t0, t1);
                self.clifford_log.push(CliffordLogOp::Swap(t0, t1));
                return;
            }
            self.promote_to_statevector();
        }
        self.sim.apply_swap_idx(ctrl_mask, t0, t1);
    }

    #[inline]
    pub(crate) fn q_prob_zero_idx(&mut self, idx: usize) -> f64 {
        if let Some(ref stab) = self.stab_sim {
            return stab.prob_zero_idx(idx);
        }
        self.sim.flush_all_1q();
        self.sim.prob_zero_idx(idx)
    }

    #[inline]
    pub(crate) fn q_measure_wire(&mut self, w: &QubitWire) -> u8 {
        if let Some(ref mut stab) = self.stab_sim {
            stab.allocate_wire(w.clone(), false);
            return stab.measure(w);
        }
        self.sim.flush_all_1q();
        self.sim.measure_wire(w)
    }

    #[inline]
    pub(crate) fn recording_is_empty(&self) -> bool {
        self.recording_stack.is_empty()
    }

    #[inline]
    pub(crate) fn active_ctrl_mask(&self) -> usize {
        self.active_ctrl_mask
    }

    #[inline]
    pub(crate) fn set_active_ctrl_mask(&mut self, mask: usize) {
        self.active_ctrl_mask = mask;
    }

    #[inline]
    pub(crate) fn elem_gc_handle_pub(&mut self, v: &VmVal) -> Option<GcHandle> {
        self.elem_gc_handle(v)
    }

    #[inline]
    pub(crate) fn exec_direct_1q_gate(&mut self, kind: &MirGateKind, q: &VmVal) {
        if self.recording_stack.is_empty() {
            if let VmVal::QReg {
                width, phys_base, ..
            } = q
            {
                if *phys_base != PHYS_UNMAPPED {
                    let base = *phys_base as usize;
                    let w = *width as usize;
                    let cm = self.active_ctrl_mask;
                    for b in 0..w {
                        self.q_apply_gate_idx(kind, cm, base + b);
                    }
                    return;
                }
            }
        }
        let stmts: Vec<MirStmt> = q
            .wires()
            .into_iter()
            .map(|w| MirStmt::Gate {
                kind: kind.clone(),
                controls: vec![],
                targets: vec![w],
            })
            .collect();
        self.emit_or_exec_mir(stmts);
    }

    #[inline]
    pub(crate) fn exec_direct_2q_gate(&mut self, kind: &MirGateKind, cq: &VmVal, tq: &VmVal) {
        if self.recording_stack.is_empty() {
            if let (
                VmVal::QReg {
                    width: cw,
                    phys_base: cb,
                    ..
                },
                VmVal::QReg {
                    width: tw,
                    phys_base: tb,
                    ..
                },
            ) = (cq, tq)
            {
                if *cb != PHYS_UNMAPPED && *tb != PHYS_UNMAPPED {
                    let n = (*cw).min(*tw) as usize;
                    let base_cm = self.active_ctrl_mask;
                    for b in 0..n {
                        self.q_apply_2q_ctrl_idx(kind, base_cm, *cb as usize + b, *tb as usize + b);
                    }
                    return;
                }
            }
        }
        let cw = cq.wires();
        let tw = tq.wires();
        let stmts: Vec<MirStmt> = cw
            .into_iter()
            .zip(tw)
            .map(|(c, t)| MirStmt::Gate {
                kind: kind.clone(),
                controls: vec![c],
                targets: vec![t],
            })
            .collect();
        self.emit_or_exec_mir(stmts);
    }

    pub fn with_args(mut self, args: Vec<String>) -> Self {
        self.cli_args = args;
        self
    }

    #[inline]
    fn elem_gc_handle(&mut self, v: &VmVal) -> Option<GcHandle> {
        if let Some(h) = v.gc_handle() {
            Some(h)
        } else if let VmVal::Str(s) = v {
            if !s.is_empty() {
                Some(self.gc.alloc_str(s.as_str()))
            } else {
                None
            }
        } else {
            None
        }
    }

    pub(crate) fn alloc_slice_val(&mut self, elems: Vec<VmVal>) -> VmVal {
        let mut child_handles = Vec::with_capacity(elems.len());
        for e in &elems {
            let ch = self.elem_gc_handle(e);
            child_handles.push(ch);
        }
        let h = self.gc.alloc_slice(child_handles, 8);
        VmVal::Slice(Arc::new(SliceObj { elems, gc: Some(h) }))
    }

    pub(crate) fn alloc_struct_val_indexed(
        &mut self,
        layout: Arc<StructLayout>,
        fields: Vec<VmVal>,
    ) -> VmVal {
        let mut field_handles = Vec::with_capacity(fields.len());
        for v in &fields {
            let ch = self.elem_gc_handle(v);
            field_handles.push(ch);
        }
        let h = self
            .gc
            .alloc_struct_indexed(Arc::clone(&layout.name), field_handles, 16);
        VmVal::Struct(Arc::new(StructObj {
            layout,
            fields,
            gc: Some(h),
        }))
    }

    fn get_or_create_layout(&mut self, name: &str, field_names: Vec<String>) -> Arc<StructLayout> {
        if let Some(layout) = self.struct_layouts.get(name) {
            return Arc::clone(layout);
        }
        let layout = StructLayout::new(Arc::<str>::from(name), field_names);
        self.struct_layouts
            .insert(name.to_owned(), Arc::clone(&layout));
        layout
    }

    /// Runs a Tri-Color Mark-and-Sweep GC cycle using all active call frames, `current_vars`,
    /// and an optional return value as the root set.
    pub fn collect_gc_roots_and_sweep(
        &mut self,
        current_vars: &HashMap<String, VmVal>,
        extra_root: Option<&VmVal>,
    ) -> usize {
        let mut roots = Vec::new();
        for v in self.consts.values() {
            v.collect_gc_roots(&mut roots);
        }
        for frame in &self.call_frame_stack {
            for v in frame.values() {
                v.collect_gc_roots(&mut roots);
            }
        }
        for v in &self.bc_stack {
            v.collect_gc_roots(&mut roots);
        }
        for v in current_vars.values() {
            v.collect_gc_roots(&mut roots);
        }
        if let Some(er) = extra_root {
            er.collect_gc_roots(&mut roots);
        }
        self.gc.collect_garbage(&roots)
    }

    pub fn load_module(&mut self, ast: &SourceFile) {
        for item in &ast.items {
            match item {
                TopLevelDecl::Const(c) => {
                    let mut dummy_vars = HashMap::new();
                    let val = self.eval_expr(&c.value, &mut dummy_vars).unwrap_or(VmVal::Int(0));
                    if let VmVal::Int(n) = val {
                        self.const_uints.insert(c.name.clone(), n.max(0) as usize);
                    }
                    self.consts.insert(c.name.clone(), val);
                }
                TopLevelDecl::Struct(s) => {
                    let fields: Vec<(String, TypeExpr)> = s
                        .fields
                        .iter()
                        .map(|f| (f.name.clone(), f.ty.clone()))
                        .collect();
                    let field_names: Vec<String> = fields.iter().map(|(n, _)| n.clone()).collect();
                    let layout = StructLayout::new(Arc::<str>::from(s.name.as_str()), field_names);
                    self.struct_layouts.insert(s.name.clone(), layout);
                    self.structs.insert(s.name.clone(), fields);
                }
                TopLevelDecl::Func(f) => {
                    self.funcs.insert(f.name.clone(), Arc::new(f.clone()));
                }
                TopLevelDecl::TypeAlias(_) | TopLevelDecl::Interface(_) => {}
            }
        }
    }

    fn default_val_for_type(&mut self, ty: &TypeExpr) -> VmVal {
        match ty {
            TypeExpr::Bool => VmVal::Bool(false),
            TypeExpr::Int
            | TypeExpr::Int32
            | TypeExpr::Int64
            | TypeExpr::Uint
            | TypeExpr::Uint64
            | TypeExpr::Byte
            | TypeExpr::Rune => VmVal::Int(0),
            TypeExpr::Float32 | TypeExpr::Float64 => VmVal::Float(0.0),
            TypeExpr::Complex128 => VmVal::Complex(0.0, 0.0),
            TypeExpr::StringTy => VmVal::str_val(""),
            TypeExpr::Map(_, _) => VmVal::Map(Arc::new(HashMap::new())),
            TypeExpr::Slice(_) => self.alloc_slice_val(Vec::new()),
            TypeExpr::Array(c, inner) => {
                let n = c.resolve_static(&self.const_uints).unwrap_or(0);
                let mut elems = Vec::with_capacity(n);
                for _ in 0..n {
                    elems.push(self.default_val_for_type(inner));
                }
                self.alloc_slice_val(elems)
            }
            TypeExpr::Named(sname) => {
                if let Some(decl_fields) = self.structs.get(sname).cloned() {
                    let layout = self
                        .struct_layouts
                        .get(sname)
                        .cloned()
                        .unwrap_or_else(|| {
                            StructLayout::new(
                                Arc::<str>::from(sname.as_str()),
                                decl_fields.iter().map(|(n, _)| n.clone()).collect(),
                            )
                        });
                    let mut vals = Vec::with_capacity(decl_fields.len());
                    for (_, fty) in &decl_fields {
                        vals.push(self.default_val_for_type(fty));
                    }
                    self.alloc_struct_val_indexed(layout, vals)
                } else {
                    let layout = self.get_or_create_layout(sname, Vec::new());
                    self.alloc_struct_val_indexed(layout, Vec::new())
                }
            }
            _ => VmVal::Void,
        }
    }

    fn alloc_quantum_reg(&mut self, prefix: &str, width: usize, is_ancilla: bool) -> VmVal {
        let reg_name = format!("{}_{}", prefix, self.next_qreg_id);
        self.next_qreg_id += 1;
        let w = width.max(1);
        let mut phys_base = PHYS_UNMAPPED;
        if is_ancilla && !self.recording_stack.is_empty() {
            if let Some(buf) = self.recording_stack.last_mut() {
                buf.push(MirStmt::QAlloc {
                    reg: reg_name.clone(),
                    size: w,
                    is_ancilla: true,
                });
            }
        } else if let Some(ref mut stab) = self.stab_sim {
            let mut contiguous = true;
            let mut first = 0usize;
            for b in 0..w {
                let wire = QubitWire::new(reg_name.clone(), b);
                let idx = stab.allocate_wire(wire.clone(), is_ancilla);
                self.clifford_allocs.push((wire, is_ancilla));
                if b == 0 {
                    first = idx;
                } else if idx != first + b {
                    contiguous = false;
                }
            }
            if contiguous {
                phys_base = first as u32;
            }
        } else {
            let mut contiguous = true;
            let mut first = 0usize;
            for b in 0..w {
                let idx = self
                    .sim
                    .allocate_wire(QubitWire::new(reg_name.clone(), b), is_ancilla);
                if b == 0 {
                    first = idx;
                } else if idx != first + b {
                    contiguous = false;
                }
            }
            if contiguous {
                phys_base = first as u32;
            }
        }
        VmVal::QReg {
            reg: Arc::new(reg_name),
            offset: 0,
            width: w as u32,
            phys_base,
        }
    }

    fn emit_or_exec_mir(&mut self, stmts: Vec<MirStmt>) {
        if let Some(buf) = self.recording_stack.last_mut() {
            buf.extend(stmts);
        } else {
            self.promote_to_statevector();
            let flat = flatten_conjugates(&stmts);
            self.sim.execute_stmts(&flat);
        }
    }

    /// Executes `main()` if defined in the loaded module.
    pub fn run_main(&mut self) -> Result<VmVal, String> {
        let res = self.call_function("main", Vec::new());
        self.sim.flush_all_1q();
        res
    }

    /// Calls a function by name with evaluated arguments.
    /// If the function has quantum parameters and `args` is empty (e.g. during `qgo test`),
    /// zero-initialized quantum registers are automatically allocated for its parameters.
    pub fn call_function(&mut self, name: &str, args: Vec<VmVal>) -> Result<VmVal, String> {
        let Some(func) = self.funcs.get(name).cloned() else {
            return Err(format!("undefined function `{}`", name));
        };

        // Fast-path: execute compiled slot-based bytecode when not recording MIR (`adj`/`ctrl`)
        if self.use_bytecode && self.recording_stack.is_empty() {
            self.ensure_bytecode_compiled();
            if let Some(&fid) = self.bytecode.func_ids.get(name) {
                let fid_usize = fid as usize;
                let cf = &self.bytecode.funcs[fid_usize];
                if !cf.is_fallback_ast && cf.ast_ptr == Arc::as_ptr(&func) as usize {
                    let mut init_args = Vec::with_capacity(func.params.len());
                    for (idx, param) in func.params.iter().enumerate() {
                        let val = if let Some(v) = args.get(idx) {
                            v.clone()
                        } else if param.ty.is_quantum() {
                            let w = self.type_qubit_width(&param.ty);
                            self.alloc_quantum_reg(&param.name, w, false)
                        } else {
                            self.default_val_for_type(&param.ty)
                        };
                        init_args.push(val);
                    }
                    let res = self.exec_bytecode(fid_usize, init_args);
                    self.sim.flush_all_1q();
                    return res;
                }
            }
        }

        let mut vars: HashMap<String, VmVal> = HashMap::new();
        for (idx, param) in func.params.iter().enumerate() {
            let val = if let Some(v) = args.get(idx) {
                v.clone()
            } else if param.ty.is_quantum() {
                let w = self.type_qubit_width(&param.ty);
                self.alloc_quantum_reg(&param.name, w, false)
            } else {
                self.default_val_for_type(&param.ty)
            };
            vars.insert(param.name.clone(), val);
        }

        self.defer_stack.push(Vec::new());
        let body_res = self.exec_block(&func.body, &mut vars);
        if let Some(defers) = self.defer_stack.pop() {
            for call_expr in defers.into_iter().rev() {
                let _ = self.eval_expr(&call_expr, &mut vars)?;
            }
        }
        let sig = match body_res {
            Ok(s) => s,
            Err(e) if e.starts_with("__QGO_PANIC__:") => {
                if self.active_panic.is_none() {
                    let default_ret = func
                        .ret_ty
                        .as_ref()
                        .map(|t| self.default_val_for_type(t))
                        .unwrap_or(VmVal::Void);
                    FlowSignal::Return(default_ret)
                } else {
                    return Err(e);
                }
            }
            Err(e) => return Err(e),
        };
        let ret_val = match sig {
            FlowSignal::Return(v) => v,
            _ => VmVal::Void,
        };

        // At function exit, `vars` goes out of scope; if heap growth crossed the GC pacing
        // threshold (`GOGC`), trigger an automatic Tri-Color Mark-and-Sweep collection!
        if self.gc.should_collect() {
            let empty_vars = HashMap::new();
            self.collect_gc_roots_and_sweep(&empty_vars, Some(&ret_val));
        }
        self.sim.flush_all_1q();

        Ok(ret_val)
    }

    fn type_qubit_width(&self, ty: &TypeExpr) -> usize {
        match ty {
            TypeExpr::Qubit => 1,
            TypeExpr::QReg(c) | TypeExpr::QInt(c) | TypeExpr::QFixed(c, _) => {
                c.resolve_static(&self.const_uints).unwrap_or(1)
            }
            _ => 1,
        }
    }

    fn exec_block(
        &mut self,
        block: &Block,
        vars: &mut HashMap<String, VmVal>,
    ) -> Result<FlowSignal, String> {
        let stmts = &block.stmts;
        let mut idx = 0;

        while idx < stmts.len() {
            if let Stmt::DeferAdj { call, target, .. } = &stmts[idx] {
                // Determine live range of `target` in remaining statements of this block
                let action_end = if let Some(tname) = target {
                    stmts[idx + 1..]
                        .iter()
                        .rposition(|s| stmt_touches_ident(s, tname))
                        .map(|rel| idx + 1 + rel + 1)
                        .unwrap_or(stmts.len())
                } else {
                    stmts.len()
                };

                let action_block = Block {
                    stmts: stmts[idx + 1..action_end].to_vec(),
                    span: block.span,
                };
                let sig = self.exec_block(&action_block, vars)?;

                // Execute the deferred adjoint `adj call`
                let adj_expr = Expr::QuantumMod {
                    kind: ModKind::Adj,
                    expr: Box::new(call.clone()),
                    span: call.span(),
                };
                let _ = self.eval_expr(&adj_expr, vars)?;

                // Verify ancilla target returned to |0> within 1e-12 and release to physical qubit pool
                if let Some(tname) = target {
                    if let Some(tval) = vars.get(tname) {
                        if self.recording_stack.is_empty() {
                            self.sim.flush_all_1q();
                            for w in tval.wires() {
                                let p0 = self.sim.prob_zero(&w);
                                if (1.0 - p0).abs() >= 1e-12 {
                                    return Err(format!(
                                        "Ancilla `{}` ({}) not uncomputed to |0> after `defer adj`: P(|0>) = {:.15}",
                                        tname, w, p0
                                    ));
                                }
                                self.sim.release_wire(&w);
                            }
                        } else if let VmVal::QReg { reg, width, .. } = tval {
                            if let Some(buf) = self.recording_stack.last_mut() {
                                buf.push(MirStmt::QFree {
                                    reg: reg.as_ref().clone(),
                                    size: *width as usize,
                                });
                            }
                        }
                    }
                }

                if !matches!(sig, FlowSignal::None) {
                    return Ok(sig);
                }
                idx = action_end;
                continue;
            }

            let sig = self.exec_stmt(&stmts[idx], vars)?;
            if !matches!(sig, FlowSignal::None) {
                return Ok(sig);
            }
            idx += 1;
        }

        Ok(FlowSignal::None)
    }

    pub fn exec_stmt(
        &mut self,
        stmt: &Stmt,
        vars: &mut HashMap<String, VmVal>,
    ) -> Result<FlowSignal, String> {
        match stmt {
            Stmt::Decl { name, init, .. } => {
                // Handle functional quantum oracle form `flag := ComputeOracle(x)` where `ComputeOracle` returns void
                if let Expr::Call { callee, args, span } = init {
                    if let Some(f) = self.funcs.get(callee) {
                        if f.ret_ty.is_none() && f.params.len() == args.len() + 1 {
                            let anc = self.alloc_quantum_reg(name, 1, true);
                            vars.insert(name.clone(), anc);
                            let mut ext_args = args.clone();
                            ext_args.push(Expr::Ident(name.clone(), *span));
                            let synth_call = Expr::Call {
                                callee: callee.clone(),
                                args: ext_args,
                                span: *span,
                            };
                            let _ = self.eval_expr(&synth_call, vars)?;
                            return Ok(FlowSignal::None);
                        }
                    }
                }
                let val = self.eval_expr(init, vars)?;
                vars.insert(name.clone(), val);
                Ok(FlowSignal::None)
            }
            Stmt::Assign { target, value, .. } => {
                // Fast-path 1: In-place CoW `s = append(s, elem...)` in O(1) amortized time!
                if let Expr::Ident(tname, _) = target {
                    if let Expr::Call { callee, args, .. } = value {
                        if callee == "append" && !args.is_empty() {
                            if let Expr::Ident(aname, _) = &args[0] {
                                if aname == tname && matches!(vars.get(tname), Some(VmVal::Slice(_))) {
                                    let mut new_elems = Vec::with_capacity(args.len() - 1);
                                    for a in &args[1..] {
                                        new_elems.push(self.eval_expr(a, vars)?);
                                    }
                                    if let Some(VmVal::Slice(mut slice_arc)) = vars.remove(tname) {
                                        let is_unique = Arc::strong_count(&slice_arc) == 1;
                                        if is_unique {
                                            let slice_obj = Arc::make_mut(&mut slice_arc);
                                            let gc_h = slice_obj.gc;
                                            for elem in new_elems {
                                                let ch = self.elem_gc_handle(&elem);
                                                if let Some(h) = gc_h {
                                                    self.gc.push_slice_child(h, ch);
                                                }
                                                slice_obj.elems.push(elem);
                                            }
                                            vars.insert(tname.clone(), VmVal::Slice(slice_arc));
                                        } else {
                                            let mut v = slice_arc.elems.clone();
                                            v.extend(new_elems);
                                            let next = self.alloc_slice_val(v);
                                            vars.insert(tname.clone(), next);
                                        }
                                        return Ok(FlowSignal::None);
                                    }
                                }
                            }
                        }
                    }
                    // Fast-path 2: In-place CoW `s = s + rhs` string append in O(1) amortized time!
                    if let Expr::Binary {
                        op: BinOp::Add,
                        lhs,
                        rhs,
                        ..
                    } = value
                    {
                        if let Expr::Ident(lname, _) = lhs.as_ref() {
                            if lname == tname && matches!(vars.get(tname), Some(VmVal::Str(_))) {
                                let rval = self.eval_expr(rhs, vars)?;
                                if let VmVal::Str(r_arc) = rval {
                                    if let Some(VmVal::Str(mut l_arc)) = vars.remove(tname) {
                                        Arc::make_mut(&mut l_arc).push_str(r_arc.as_str());
                                        vars.insert(tname.clone(), VmVal::Str(l_arc));
                                        return Ok(FlowSignal::None);
                                    }
                                } else {
                                    let lval = vars.get(tname).cloned().unwrap_or(VmVal::Void);
                                    let li = lval.as_int();
                                    let ri = rval.as_int();
                                    vars.insert(tname.clone(), VmVal::Int(li.wrapping_add(ri)));
                                    return Ok(FlowSignal::None);
                                }
                            }
                        }
                    }
                    // Check for quantum in-place arithmetic `b += a`, `b -= a`, `b ^= a`
                    if let Some(VmVal::QReg { .. }) = vars.get(tname) {
                        if let Expr::Binary { op, lhs, rhs, .. } = value {
                            let other_expr = match (lhs.as_ref(), rhs.as_ref()) {
                                (Expr::Ident(l, _), other) if l == tname => Some(other),
                                (other, Expr::Ident(r, _)) if r == tname => Some(other),
                                _ => None,
                            };
                            if let Some(other) = other_expr {
                                let rhs_q = vars.get(tname).cloned().unwrap();
                                let lhs_q = self.eval_expr(other, vars)?;
                                self.exec_quantum_inplace_arith(*op, &lhs_q, &rhs_q);
                                return Ok(FlowSignal::None);
                            }
                        }
                    }
                }
                let rhs_val = self.eval_expr(value, vars)?;
                self.assign_lvalue(target, rhs_val, vars)?;
                Ok(FlowSignal::None)
            }
            Stmt::MultiDecl { names, init, .. } => {
                let val = self.eval_expr(init, vars)?;
                let elems: Vec<VmVal> = match val {
                    VmVal::Tuple(v) => v.as_ref().clone(),
                    other => vec![other],
                };
                for (i, name) in names.iter().enumerate() {
                    if name == "_" {
                        continue;
                    }
                    let v = elems.get(i).cloned().unwrap_or(VmVal::Void);
                    vars.insert(name.clone(), v);
                }
                Ok(FlowSignal::None)
            }
            Stmt::MultiAssign { targets, value, .. } => {
                let val = self.eval_expr(value, vars)?;
                let elems: Vec<VmVal> = match val {
                    VmVal::Tuple(v) => v.as_ref().clone(),
                    other => vec![other],
                };
                for (i, target) in targets.iter().enumerate() {
                    if matches!(target, Expr::Ident(n, _) if n == "_") {
                        continue;
                    }
                    let v = elems.get(i).cloned().unwrap_or(VmVal::Void);
                    self.assign_lvalue(target, v, vars)?;
                }
                Ok(FlowSignal::None)
            }
            Stmt::DeferAdj { .. } => Ok(FlowSignal::None),
            Stmt::DeferCall { call, .. } => {
                if let Some(frame_defers) = self.defer_stack.last_mut() {
                    frame_defers.push(call.clone());
                }
                Ok(FlowSignal::None)
            }
            Stmt::Go { call, .. } => {
                let (callee_name, eval_args, closure_opt) = match call {
                    Expr::Call { callee, args, .. } => {
                        let mut ea = Vec::with_capacity(args.len());
                        for a in args {
                            ea.push(self.eval_expr(a, vars)?);
                        }
                        let clos = vars.get(callee).cloned();
                        (callee.clone(), ea, clos)
                    }
                    Expr::MethodCall {
                        receiver,
                        method,
                        args,
                        ..
                    } => {
                        let recv = self.eval_expr(receiver, vars)?;
                        let mut ea = vec![recv.clone()];
                        for a in args {
                            ea.push(self.eval_expr(a, vars)?);
                        }
                        let fname = if let VmVal::Struct(st) = &recv {
                            format!("{}__{}", st.layout.name, method)
                        } else {
                            method.clone()
                        };
                        (fname, ea, None)
                    }
                    _ => return Ok(FlowSignal::None),
                };

                let mut child_vm = QGoVM {
                    consts: self.consts.clone(),
                    const_uints: self.const_uints.clone(),
                    structs: self.structs.clone(),
                    struct_layouts: self.struct_layouts.clone(),
                    funcs: self.funcs.clone(),
                    sim: StatevectorSim::new(),
                    stab_sim: None,
                    clifford_allocs: Vec::new(),
                    clifford_log: Vec::new(),
                    gc: ClassicalHeapGC::new(),
                    net: Arc::clone(&self.net),
                    call_frame_stack: Vec::new(),
                    synth_mode: self.synth_mode,
                    stdout: String::new(),
                    cli_args: self.cli_args.clone(),
                    active_panic: None,
                    next_qreg_id: 0,
                    recording_stack: Vec::new(),
                    active_ctrl_mask: 0,
                    defer_stack: Vec::new(),
                    bytecode: Arc::clone(&self.bytecode),
                    bc_stack: Vec::with_capacity(128),
                    use_bytecode: self.use_bytecode,
                };
                thread::spawn(move || {
                    if let Some(VmVal::Closure(clos)) = closure_opt {
                        let mut env = clos.env.clone();
                        for (p, v) in clos.params.iter().zip(eval_args.into_iter()) {
                            env.insert(p.clone(), v);
                        }
                        let _ = child_vm.exec_block(&clos.body, &mut env);
                    } else {
                        let _ = child_vm.call_function(&callee_name, eval_args);
                    }
                });
                Ok(FlowSignal::None)
            }
            Stmt::ChanSend { chan, value, .. } => {
                let ch = self.eval_expr(chan, vars)?;
                let val = self.eval_expr(value, vars)?;
                if let VmVal::Chan(c) = ch {
                    c.send(val)?;
                    Ok(FlowSignal::None)
                } else {
                    Err("cannot send on non-channel value".to_string())
                }
            }
            Stmt::Select {
                cases,
                default_block,
                ..
            } => {
                loop {
                    for c in cases {
                        match &c.kind {
                            qgo_syntax::SelectCaseKind::Recv { var, chan } => {
                                if let VmVal::Chan(ch) = self.eval_expr(chan, vars)? {
                                    if let Some(opt_val) = ch.try_recv() {
                                        if let Some(vn) = var {
                                            if vn != "_" {
                                                vars.insert(
                                                    vn.clone(),
                                                    opt_val.unwrap_or(VmVal::Void),
                                                );
                                            }
                                        }
                                        for s in &c.body {
                                            let sig = self.exec_stmt(s, vars)?;
                                            if !matches!(sig, FlowSignal::None) {
                                                return Ok(sig);
                                            }
                                        }
                                        return Ok(FlowSignal::None);
                                    }
                                }
                            }
                            qgo_syntax::SelectCaseKind::Send { chan, value } => {
                                if let VmVal::Chan(ch) = self.eval_expr(chan, vars)? {
                                    let val = self.eval_expr(value, vars)?;
                                    if ch.try_send(val)? {
                                        for s in &c.body {
                                            let sig = self.exec_stmt(s, vars)?;
                                            if !matches!(sig, FlowSignal::None) {
                                                return Ok(sig);
                                            }
                                        }
                                        return Ok(FlowSignal::None);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(def) = default_block {
                        for s in def {
                            let sig = self.exec_stmt(s, vars)?;
                            if !matches!(sig, FlowSignal::None) {
                                return Ok(sig);
                            }
                        }
                        return Ok(FlowSignal::None);
                    }
                    thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            Stmt::Switch {
                tag,
                cases,
                default_block,
                ..
            } => {
                let tag_val = match tag {
                    Some(t) => Some(self.eval_expr(t, vars)?),
                    None => None,
                };
                let mut matched = false;
                for c in cases {
                    let mut hit = false;
                    for vexpr in &c.values {
                        let cv = self.eval_expr(vexpr, vars)?;
                        if let Some(ref tv) = tag_val {
                            if *tv == cv {
                                hit = true;
                                break;
                            }
                        } else if cv.as_bool() {
                            hit = true;
                            break;
                        }
                    }
                    if hit {
                        matched = true;
                        let blk = Block {
                            stmts: c.body.clone(),
                            span: c.span,
                        };
                        let sig = self.exec_block(&blk, vars)?;
                        if matches!(sig, FlowSignal::Break) {
                            return Ok(FlowSignal::None);
                        }
                        if !matches!(sig, FlowSignal::None) {
                            return Ok(sig);
                        }
                        break;
                    }
                }
                if !matched {
                    if let Some(def) = default_block {
                        let blk = Block {
                            stmts: def.clone(),
                            span: qgo_span::Span::dummy(),
                        };
                        let sig = self.exec_block(&blk, vars)?;
                        if matches!(sig, FlowSignal::Break) {
                            return Ok(FlowSignal::None);
                        }
                        if !matches!(sig, FlowSignal::None) {
                            return Ok(sig);
                        }
                    }
                }
                Ok(FlowSignal::None)
            }
            Stmt::ForRange {
                key,
                val,
                iter,
                body,
                ..
            } => {
                let iter_val = self.eval_expr(iter, vars)?;
                let pairs: Vec<(VmVal, VmVal)> = match iter_val {
                    VmVal::Slice(s) => s
                        .elems
                        .iter()
                        .enumerate()
                        .map(|(i, v)| (VmVal::Int(i as i64), v.clone()))
                        .collect(),
                    VmVal::Map(entries) => {
                        let mut kvs: Vec<_> = entries.iter().collect();
                        kvs.sort_by(|(a, _), (b, _)| a.cmp(b));
                        kvs.into_iter()
                            .map(|(k, v)| (VmVal::str_val(k.clone()), v.clone()))
                            .collect()
                    }
                    VmVal::Str(s) => s
                        .chars()
                        .enumerate()
                        .map(|(i, ch)| (VmVal::Int(i as i64), VmVal::Int(ch as i64)))
                        .collect(),
                    VmVal::QReg {
                        reg,
                        offset,
                        width,
                        phys_base,
                    } => (0..width)
                        .map(|i| {
                            (
                                VmVal::Int(i as i64),
                                VmVal::QReg {
                                    reg: Arc::clone(&reg),
                                    offset: offset + i,
                                    width: 1,
                                    phys_base: if phys_base != PHYS_UNMAPPED {
                                        phys_base + i
                                    } else {
                                        PHYS_UNMAPPED
                                    },
                                },
                            )
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                for (k, v) in pairs {
                    if key != "_" {
                        vars.insert(key.clone(), k);
                    }
                    if let Some(vname) = val {
                        if vname != "_" {
                            vars.insert(vname.clone(), v);
                        }
                    }
                    let sig = self.exec_block(body, vars)?;
                    match sig {
                        FlowSignal::None | FlowSignal::Continue => {}
                        FlowSignal::Break => break,
                        FlowSignal::Return(rv) => return Ok(FlowSignal::Return(rv)),
                    }
                }
                Ok(FlowSignal::None)
            }
            Stmt::QuantumMod { kind, body, .. } => {
                self.recording_stack.push(Vec::new());
                let res = self.exec_stmt(body, vars);
                let recorded = self.recording_stack.pop().unwrap_or_default();
                let res_check = res?;
                let transformed = match kind {
                    ModKind::Adj => invert_stmts(&recorded),
                    ModKind::Ctrl(ctrl_exprs) => {
                        let mut ctrls = Vec::new();
                        let mut neg_wires = Vec::new();
                        for ce in ctrl_exprs {
                            if let Expr::Unary { op: UnOp::Not, expr: inner_c, .. } = ce {
                                let cv = self.eval_expr(inner_c, vars)?;
                                let ws = cv.wires();
                                neg_wires.extend(ws.clone());
                                ctrls.extend(ws);
                            } else {
                                let cv = self.eval_expr(ce, vars)?;
                                ctrls.extend(cv.wires());
                            }
                        }
                        let controlled: Vec<MirStmt> = recorded
                            .into_iter()
                            .map(|s| apply_controls_to_stmt(s, &ctrls))
                            .collect();
                        if neg_wires.is_empty() {
                            controlled
                        } else {
                            let flip_x: Vec<MirStmt> = neg_wires
                                .into_iter()
                                .map(|w| MirStmt::Gate {
                                    kind: MirGateKind::X,
                                    controls: vec![],
                                    targets: vec![w],
                                })
                                .collect();
                            vec![MirStmt::Conjugate {
                                compute: flip_x,
                                action: controlled,
                                target: None,
                            }]
                        }
                    }
                };
                self.emit_or_exec_mir(transformed);
                Ok(res_check)
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                // Check if `cond` is a quantum conditional expression (referencing a QReg variable)
                if self.expr_is_quantum(cond, vars) {
                    self.exec_quantum_if(cond, then_block, vars)?;
                    return Ok(FlowSignal::None);
                }
                let cval = self.eval_expr(cond, vars)?;
                if cval.as_bool() {
                    self.exec_block(then_block, vars)
                } else if let Some(eb) = else_block {
                    self.exec_block(eb, vars)
                } else {
                    Ok(FlowSignal::None)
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
                    let _ = self.exec_stmt(init_s, vars)?;
                }
                loop {
                    if let Some(cond_e) = cond {
                        let cv = self.eval_expr(cond_e, vars)?;
                        if !cv.as_bool() {
                            break;
                        }
                    }
                    let sig = self.exec_block(body, vars)?;
                    match sig {
                        FlowSignal::None => {}
                        FlowSignal::Continue => {}
                        FlowSignal::Break => break,
                        FlowSignal::Return(v) => return Ok(FlowSignal::Return(v)),
                    }
                    if let Some(post_s) = post {
                        let _ = self.exec_stmt(post_s, vars)?;
                    }
                }
                Ok(FlowSignal::None)
            }
            Stmt::Return { value, .. } => {
                let v = if let Some(e) = value {
                    self.eval_expr(e, vars)?
                } else {
                    VmVal::Void
                };
                Ok(FlowSignal::Return(v))
            }
            Stmt::Break(_) => Ok(FlowSignal::Break),
            Stmt::Continue(_) => Ok(FlowSignal::Continue),
            Stmt::Block(b) => self.exec_block(b, vars),
            Stmt::Expr { expr, .. } => {
                let _ = self.eval_expr(expr, vars)?;
                Ok(FlowSignal::None)
            }
        }
    }

    fn assign_lvalue(
        &mut self,
        target: &Expr,
        new_val: VmVal,
        vars: &mut HashMap<String, VmVal>,
    ) -> Result<(), String> {
        match target {
            Expr::Ident(name, _) => {
                vars.insert(name.clone(), new_val);
                Ok(())
            }
            Expr::FieldAccess { base, field, .. } => {
                // Fast-path: mutate local struct variable in-place when uniquely owned!
                if let Expr::Ident(bname, _) = base.as_ref() {
                    if let Some(VmVal::Struct(mut st_arc)) = vars.remove(bname) {
                        let st = Arc::make_mut(&mut st_arc);
                        if let Some(&fidx) = st.layout.field_index.get(field) {
                            if let Some(h) = st.gc {
                                self.gc.set_struct_field_idx(h, fidx, new_val.gc_handle());
                            }
                            if fidx < st.fields.len() {
                                st.fields[fidx] = new_val;
                            }
                        } else {
                            // Dynamic field extension
                            let mut names = st.layout.field_names.clone();
                            names.push(field.clone());
                            let new_layout = StructLayout::new(Arc::clone(&st.layout.name), names);
                            let fidx = st.fields.len();
                            if let Some(h) = st.gc {
                                self.gc.set_struct_field_idx(h, fidx, new_val.gc_handle());
                            }
                            st.layout = new_layout;
                            st.fields.push(new_val);
                        }
                        vars.insert(bname.clone(), VmVal::Struct(st_arc));
                        return Ok(());
                    }
                }
                let mut base_val = self.eval_expr(base, vars)?;
                if let VmVal::Struct(ref mut st_arc) = base_val {
                    let st = Arc::make_mut(st_arc);
                    if let Some(&fidx) = st.layout.field_index.get(field) {
                        if let Some(h) = st.gc {
                            self.gc.set_struct_field_idx(h, fidx, new_val.gc_handle());
                        }
                        if fidx < st.fields.len() {
                            st.fields[fidx] = new_val;
                        }
                    } else {
                        let mut names = st.layout.field_names.clone();
                        names.push(field.clone());
                        let new_layout = StructLayout::new(Arc::clone(&st.layout.name), names);
                        let fidx = st.fields.len();
                        if let Some(h) = st.gc {
                            self.gc.set_struct_field_idx(h, fidx, new_val.gc_handle());
                        }
                        st.layout = new_layout;
                        st.fields.push(new_val);
                    }
                }
                self.assign_lvalue(base, base_val, vars)
            }
            Expr::Index { base, index, .. } => {
                let idx_val = self.eval_expr(index, vars)?;
                // Fast-path: mutate local slice/map variable in-place when uniquely owned!
                if let Expr::Ident(bname, _) = base.as_ref() {
                    if let Some(mut base_val) = vars.remove(bname) {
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
                        vars.insert(bname.clone(), base_val);
                        return Ok(());
                    }
                }
                let mut base_val = self.eval_expr(base, vars)?;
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
                self.assign_lvalue(base, base_val, vars)
            }
            _ => Err("invalid assignment target".to_owned()),
        }
    }

    fn expr_is_quantum(&self, expr: &Expr, vars: &HashMap<String, VmVal>) -> bool {
        match expr {
            Expr::Ident(name, _) => matches!(vars.get(name), Some(VmVal::QReg { .. })),
            Expr::Index { base, .. } | Expr::Slice { base, .. } => self.expr_is_quantum(base, vars),
            Expr::Binary { lhs, rhs, .. } => {
                self.expr_is_quantum(lhs, vars) || self.expr_is_quantum(rhs, vars)
            }
            Expr::Unary { expr: inner, .. } => self.expr_is_quantum(inner, vars),
            _ => false,
        }
    }

    fn exec_quantum_inplace_arith(&mut self, op: BinOp, lhs: &VmVal, rhs: &VmVal) {
        let (
            VmVal::QReg {
                reg: a_reg,
                width: w_a,
                ..
            },
            VmVal::QReg {
                reg: b_reg,
                width: w_b,
                ..
            },
        ) = (lhs, rhs)
        else {
            return;
        };
        let w = (*w_a as usize).min(*w_b as usize).max(1);
        let stmts = match op {
            BinOp::Add => match self.synth_mode {
                SynthMode::Width => synthesize_cuccaro_adder(a_reg, b_reg, w),
                SynthMode::Depth => synthesize_draper_qft_adder(a_reg, b_reg, w),
            },
            BinOp::Sub => {
                let add = match self.synth_mode {
                    SynthMode::Width => synthesize_cuccaro_adder(a_reg, b_reg, w),
                    SynthMode::Depth => synthesize_draper_qft_adder(a_reg, b_reg, w),
                };
                invert_stmts(&add)
            }
            BinOp::BitXor => (0..w)
                .map(|bit| MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![QubitWire::new(a_reg.as_ref().clone(), bit)],
                    targets: vec![QubitWire::new(b_reg.as_ref().clone(), bit)],
                })
                .collect(),
            _ => Vec::new(),
        };
        self.emit_or_exec_mir(stmts);
    }

    fn exec_quantum_if(
        &mut self,
        cond: &Expr,
        then_block: &Block,
        vars: &mut HashMap<String, VmVal>,
    ) -> Result<(), String> {
        let Expr::Binary { op, lhs, rhs, .. } = cond else {
            return Ok(());
        };
        let (lhs_q, add_q) = match lhs.as_ref() {
            Expr::Ident(_, _) => (self.eval_expr(lhs, vars)?, None),
            Expr::Binary {
                op: BinOp::Add,
                lhs: l,
                rhs: r,
                ..
            } => (self.eval_expr(l, vars)?, Some(self.eval_expr(r, vars)?)),
            _ => return Ok(()),
        };
        let VmVal::QReg {
            reg: lhs_reg,
            width: width_u32,
            ..
        } = lhs_q
        else {
            return Ok(());
        };
        let width = width_u32 as usize;
        let rhs_val = self.eval_expr(rhs, vars)?;

        let flag_q = self.alloc_quantum_reg("__qif_flag", 1, true);
        let flag_wire = flag_q.wires()[0].clone();

        let mut compute = Vec::new();
        if let Some(VmVal::QReg { reg: add_reg, .. }) = add_q {
            match self.synth_mode {
                SynthMode::Width => {
                    compute.extend(synthesize_cuccaro_adder(&add_reg, &lhs_reg, width))
                }
                SynthMode::Depth => {
                    compute.extend(synthesize_draper_qft_adder(&add_reg, &lhs_reg, width))
                }
            }
        } else if let VmVal::QReg { ref reg, .. } = rhs_val {
            for bit in 0..width {
                compute.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![QubitWire::new(reg.as_ref().clone(), bit)],
                    targets: vec![QubitWire::new(lhs_reg.as_ref().clone(), bit)],
                });
            }
        }

        let effective_const = match rhs_val {
            VmVal::Int(n) => n,
            _ => 0,
        };
        let max_basis = 1i64 << width.min(8);
        let matching: Vec<i64> = (0..max_basis)
            .filter(|&v| match op {
                BinOp::Eq => v == effective_const,
                BinOp::Lt => v < effective_const,
                BinOp::Gt => v > effective_const,
                _ => v == effective_const,
            })
            .collect();

        for val in matching {
            for bit in 0..width {
                if ((val >> bit) & 1) == 0 {
                    compute.push(MirStmt::Gate {
                        kind: MirGateKind::X,
                        controls: vec![],
                        targets: vec![QubitWire::new(lhs_reg.as_ref().clone(), bit)],
                    });
                }
            }
            let ctrls: Vec<QubitWire> = (0..width)
                .map(|b| QubitWire::new(lhs_reg.as_ref().clone(), b))
                .collect();
            compute.push(MirStmt::Gate {
                kind: MirGateKind::X,
                controls: ctrls,
                targets: vec![flag_wire.clone()],
            });
            for bit in (0..width).rev() {
                if ((val >> bit) & 1) == 0 {
                    compute.push(MirStmt::Gate {
                        kind: MirGateKind::X,
                        controls: vec![],
                        targets: vec![QubitWire::new(lhs_reg.as_ref().clone(), bit)],
                    });
                }
            }
        }

        // Record `then_block` gates
        self.recording_stack.push(Vec::new());
        let _ = self.exec_block(then_block, vars)?;
        let recorded_then = self.recording_stack.pop().unwrap_or_default();
        let controlled_action: Vec<MirStmt> = recorded_then
            .into_iter()
            .map(|s| apply_controls_to_stmt(s, std::slice::from_ref(&flag_wire)))
            .collect();

        let conj = MirStmt::Conjugate {
            compute,
            action: controlled_action,
            target: Some(flag_wire.reg.clone()),
        };
        let free_stmt = MirStmt::QFree {
            reg: flag_wire.reg.clone(),
            size: 1,
        };
        self.emit_or_exec_mir(vec![conj, free_stmt]);
        Ok(())
    }

    pub fn eval_expr(
        &mut self,
        expr: &Expr,
        vars: &mut HashMap<String, VmVal>,
    ) -> Result<VmVal, String> {
        match expr {
            Expr::Ident(name, _) => {
                if let Some(v) = vars.get(name) {
                    Ok(v.clone())
                } else if let Some(c) = self.consts.get(name) {
                    Ok(c.clone())
                } else if let Some(f) = self.funcs.get(name) {
                    Ok(VmVal::Closure(Arc::new(ClosureObj {
                        params: f.params.iter().map(|p| p.name.clone()).collect(),
                        body: f.body.clone(),
                        env: HashMap::new(),
                    })))
                } else {
                    Err(format!("undefined variable `{}`", name))
                }
            }
            Expr::IntLit(n, _) => Ok(VmVal::Int(*n)),
            Expr::FloatLit(s, _) => Ok(VmVal::Float(s.parse::<f64>().unwrap_or(0.0))),
            Expr::BoolLit(b, _) => Ok(VmVal::Bool(*b)),
            Expr::StringLit(s, _) => Ok(VmVal::str_val(s.clone())),
            Expr::NilLit(_) => Ok(VmVal::Void),
            Expr::MapLit { entries, .. } => {
                let mut m = HashMap::with_capacity(entries.len());
                for (k, v) in entries {
                    let kv = self.eval_expr(k, vars)?.as_str();
                    let vv = self.eval_expr(v, vars)?;
                    m.insert(kv, vv);
                }
                Ok(VmVal::Map(Arc::new(m)))
            }
            Expr::TupleLit { elems, .. } => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(self.eval_expr(e, vars)?);
                }
                Ok(VmVal::Tuple(Arc::new(out)))
            }
            Expr::FuncLit { params, body, .. } => Ok(VmVal::Closure(Arc::new(ClosureObj {
                params: params.iter().map(|p| p.name.clone()).collect(),
                body: body.clone(),
                env: vars.clone(),
            }))),
            Expr::StructLit { name, fields, .. } => {
                if let Some(decl_fields) = self.structs.get(name).cloned() {
                    let layout = self
                        .struct_layouts
                        .get(name)
                        .cloned()
                        .unwrap_or_else(|| {
                            StructLayout::new(
                                Arc::<str>::from(name.as_str()),
                                decl_fields.iter().map(|(n, _)| n.clone()).collect(),
                            )
                        });
                    let mut vals = Vec::with_capacity(decl_fields.len());
                    for (_, fty) in &decl_fields {
                        vals.push(self.default_val_for_type(fty));
                    }
                    for (k, vexpr) in fields {
                        let val = self.eval_expr(vexpr, vars)?;
                        if let Some(pos_idx) =
                            k.strip_prefix('_').and_then(|s| s.parse::<usize>().ok())
                        {
                            if pos_idx < vals.len() {
                                vals[pos_idx] = val;
                                continue;
                            }
                        }
                        if let Some(&fidx) = layout.field_index.get(k) {
                            vals[fidx] = val;
                        }
                    }
                    Ok(self.alloc_struct_val_indexed(layout, vals))
                } else {
                    let mut names = Vec::with_capacity(fields.len());
                    let mut vals = Vec::with_capacity(fields.len());
                    for (k, vexpr) in fields {
                        names.push(k.clone());
                        vals.push(self.eval_expr(vexpr, vars)?);
                    }
                    let layout = StructLayout::new(Arc::<str>::from(name.as_str()), names);
                    Ok(self.alloc_struct_val_indexed(layout, vals))
                }
            }
            Expr::SliceLit { elems, .. } => {
                let mut out = Vec::with_capacity(elems.len());
                for e in elems {
                    out.push(self.eval_expr(e, vars)?);
                }
                Ok(self.alloc_slice_val(out))
            }
            Expr::QAlloc {
                size, ty_override, ..
            } => {
                let w = if let Some(t) = ty_override {
                    self.type_qubit_width(t)
                } else if let Some(c) = size {
                    self.resolve_const_expr(c, vars)
                } else {
                    1
                };
                Ok(self.alloc_quantum_reg("qalloc", w, true))
            }
            Expr::Measure { arg, .. } => {
                let qval = self.eval_expr(arg, vars)?;
                let wires = qval.wires();
                let mut acc = 0i64;
                for (bit, w) in wires.iter().enumerate() {
                    let b = self.q_measure_wire(w);
                    if b != 0 {
                        acc |= 1i64 << bit;
                    }
                }
                Ok(VmVal::Int(acc))
            }
            Expr::Index { base, index, .. } => {
                let bval = self.eval_expr(base, vars)?;
                let idx_val = self.eval_expr(index, vars)?;
                match bval {
                    VmVal::Map(entries) => {
                        let v = if let Some(ks) = idx_val.as_str_ref() {
                            entries.get(ks).cloned()
                        } else {
                            entries.get(&idx_val.as_str()).cloned()
                        };
                        Ok(v.unwrap_or(VmVal::Void))
                    }
                    VmVal::Slice(s) => {
                        let idx = idx_val.as_int().max(0) as usize;
                        Ok(s.elems.get(idx).cloned().unwrap_or(VmVal::Void))
                    }
                    VmVal::Str(s) => {
                        let idx = idx_val.as_int().max(0) as usize;
                        let b = s.as_bytes().get(idx).copied().unwrap_or(0);
                        Ok(VmVal::Int(b as i64))
                    }
                    VmVal::QReg {
                        reg,
                        offset,
                        phys_base,
                        ..
                    } => {
                        let idx = idx_val.as_int().max(0) as u32;
                        Ok(VmVal::QReg {
                            reg,
                            offset: offset + idx,
                            width: 1,
                            phys_base: if phys_base != PHYS_UNMAPPED {
                                phys_base + idx
                            } else {
                                PHYS_UNMAPPED
                            },
                        })
                    }
                    _ => Ok(VmVal::Void),
                }
            }
            Expr::Slice {
                base, start, end, ..
            } => {
                let bval = self.eval_expr(base, vars)?;
                let s_idx = match start {
                    Some(se) => self.eval_expr(se, vars)?.as_int().max(0) as usize,
                    None => 0,
                };
                match bval {
                    VmVal::Slice(sl) => {
                        let items = &sl.elems;
                        let e_idx = match end {
                            Some(ee) => self.eval_expr(ee, vars)?.as_int().max(0) as usize,
                            None => items.len(),
                        };
                        let s = s_idx.min(items.len());
                        let e = e_idx.min(items.len()).max(s);
                        Ok(self.alloc_slice_val(items[s..e].to_vec()))
                    }
                    VmVal::Str(st) => {
                        let e_idx = match end {
                            Some(ee) => self.eval_expr(ee, vars)?.as_int().max(0) as usize,
                            None => st.len(),
                        };
                        let s = s_idx.min(st.len());
                        let e = e_idx.min(st.len()).max(s);
                        Ok(VmVal::str_val(&st[s..e]))
                    }
                    VmVal::QReg {
                        reg,
                        offset,
                        width,
                        phys_base,
                    } => {
                        let w = width as usize;
                        let e_idx = match end {
                            Some(ee) => self.eval_expr(ee, vars)?.as_int().max(0) as usize,
                            None => w,
                        };
                        let s = s_idx.min(w);
                        let e = e_idx.min(w).max(s);
                        Ok(VmVal::QReg {
                            reg,
                            offset: offset + s as u32,
                            width: (e - s) as u32,
                            phys_base: if phys_base != PHYS_UNMAPPED {
                                phys_base + s as u32
                            } else {
                                PHYS_UNMAPPED
                            },
                        })
                    }
                    other => Ok(other),
                }
            }
            Expr::FieldAccess { base, field, .. } => {
                let bval = self.eval_expr(base, vars)?;
                if let VmVal::Struct(st) = bval {
                    if let Some(&fidx) = st.layout.field_index.get(field) {
                        return Ok(st.fields.get(fidx).cloned().unwrap_or(VmVal::Void));
                    }
                }
                Ok(VmVal::Void)
            }
            Expr::ChanRecv { chan, .. } => {
                let cv = self.eval_expr(chan, vars)?;
                if let VmVal::Chan(c) = cv {
                    Ok(c.recv().unwrap_or(VmVal::Void))
                } else {
                    Err("cannot receive from non-channel value".to_string())
                }
            }
            Expr::MakeChan { cap, .. } => {
                let capacity = match cap {
                    Some(ce) => self.eval_expr(ce, vars)?.as_int().max(1) as usize,
                    None => 1,
                };
                Ok(VmVal::Chan(QgoChannel::new(capacity)))
            }
            Expr::Unary { op, expr: inner, .. } => {
                let v = self.eval_expr(inner, vars)?;
                match op {
                    UnOp::Neg => match v {
                        VmVal::Float(f) => Ok(VmVal::Float(-f)),
                        other => Ok(VmVal::Int(-other.as_int())),
                    },
                    UnOp::Not => Ok(VmVal::Bool(!v.as_bool())),
                    UnOp::BitNot => Ok(VmVal::Int(!v.as_int())),
                }
            }
            Expr::Binary { op, lhs, rhs, .. } => {
                // Short-circuit logical && and ||
                if *op == BinOp::And {
                    let l = self.eval_expr(lhs, vars)?;
                    if !l.as_bool() {
                        return Ok(VmVal::Bool(false));
                    }
                    let r = self.eval_expr(rhs, vars)?;
                    return Ok(VmVal::Bool(r.as_bool()));
                }
                if *op == BinOp::Or {
                    let l = self.eval_expr(lhs, vars)?;
                    if l.as_bool() {
                        return Ok(VmVal::Bool(true));
                    }
                    let r = self.eval_expr(rhs, vars)?;
                    return Ok(VmVal::Bool(r.as_bool()));
                }

                let l = self.eval_expr(lhs, vars)?;
                let r = self.eval_expr(rhs, vars)?;

                match (&l, &r, op) {
                    (VmVal::Str(s1), VmVal::Str(s2), BinOp::Add) => {
                        let mut out = String::with_capacity(s1.len() + s2.len());
                        out.push_str(s1.as_str());
                        out.push_str(s2.as_str());
                        return Ok(VmVal::str_val(out));
                    }
                    (VmVal::Str(s1), VmVal::Str(s2), BinOp::Eq) => {
                        return Ok(VmVal::Bool(Arc::ptr_eq(s1, s2) || s1 == s2));
                    }
                    (VmVal::Str(s1), VmVal::Str(s2), BinOp::NotEq) => {
                        return Ok(VmVal::Bool(!Arc::ptr_eq(s1, s2) && s1 != s2));
                    }
                    (VmVal::Complex(ar, ai), VmVal::Complex(br, bi), _) => {
                        return Ok(match op {
                            BinOp::Add => VmVal::Complex(ar + br, ai + bi),
                            BinOp::Sub => VmVal::Complex(ar - br, ai - bi),
                            BinOp::Mul => VmVal::Complex(ar * br - ai * bi, ar * bi + ai * br),
                            BinOp::Div => {
                                let d = br * br + bi * bi;
                                if d > 1e-18 {
                                    VmVal::Complex((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
                                } else {
                                    VmVal::Complex(0.0, 0.0)
                                }
                            }
                            BinOp::Eq => VmVal::Bool((ar - br).abs() < 1e-12 && (ai - bi).abs() < 1e-12),
                            BinOp::NotEq => VmVal::Bool((ar - br).abs() >= 1e-12 || (ai - bi).abs() >= 1e-12),
                            _ => VmVal::Complex(0.0, 0.0),
                        });
                    }
                    (VmVal::Float(_), _, _) | (_, VmVal::Float(_), _) => {
                        let lf = l.as_float();
                        let rf = r.as_float();
                        return Ok(match op {
                            BinOp::Add => VmVal::Float(lf + rf),
                            BinOp::Sub => VmVal::Float(lf - rf),
                            BinOp::Mul => VmVal::Float(lf * rf),
                            BinOp::Div => VmVal::Float(if rf.abs() > 1e-15 { lf / rf } else { 0.0 }),
                            BinOp::Eq => VmVal::Bool((lf - rf).abs() < 1e-12),
                            BinOp::NotEq => VmVal::Bool((lf - rf).abs() >= 1e-12),
                            BinOp::Lt => VmVal::Bool(lf < rf),
                            BinOp::LtEq => VmVal::Bool(lf <= rf),
                            BinOp::Gt => VmVal::Bool(lf > rf),
                            BinOp::GtEq => VmVal::Bool(lf >= rf),
                            _ => VmVal::Float(0.0),
                        });
                    }
                    _ => {}
                }

                let li = l.as_int();
                let ri = r.as_int();
                Ok(match op {
                    BinOp::Add => VmVal::Int(li.wrapping_add(ri)),
                    BinOp::Sub => VmVal::Int(li.wrapping_sub(ri)),
                    BinOp::Mul => VmVal::Int(li.wrapping_mul(ri)),
                    BinOp::Div => VmVal::Int(if ri != 0 { li / ri } else { 0 }),
                    BinOp::Rem => VmVal::Int(if ri != 0 { li % ri } else { 0 }),
                    BinOp::BitXor => VmVal::Int(li ^ ri),
                    BinOp::BitAnd => VmVal::Int(li & ri),
                    BinOp::BitOr => VmVal::Int(li | ri),
                    BinOp::Shl => VmVal::Int(li.wrapping_shl(ri as u32)),
                    BinOp::Shr => VmVal::Int(li.wrapping_shr(ri as u32)),
                    BinOp::Eq => VmVal::Bool(l == r),
                    BinOp::NotEq => VmVal::Bool(l != r),
                    BinOp::Lt => VmVal::Bool(li < ri),
                    BinOp::LtEq => VmVal::Bool(li <= ri),
                    BinOp::Gt => VmVal::Bool(li > ri),
                    BinOp::GtEq => VmVal::Bool(li >= ri),
                    BinOp::And => VmVal::Bool((li != 0) && (ri != 0)),
                    BinOp::Or => VmVal::Bool((li != 0) || (ri != 0)),
                })
            }
            Expr::QuantumMod { kind, expr: inner, .. } => {
                // Zero-allocation fast path for positive `ctrl(q...) BuiltinGate(...)` when not recording!
                if self.recording_stack.is_empty() {
                    let is_direct_gate_call = matches!(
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
                                    | "CP"
                                    | "CRz"
                                    | "Swap"
                                    | "SWAP"
                            )
                    );
                    if is_direct_gate_call {
                        if let ModKind::Ctrl(ctrl_exprs) = kind {
                            let has_neg = ctrl_exprs
                                .iter()
                                .any(|ce| matches!(ce, Expr::Unary { op: UnOp::Not, .. }));
                            if !has_neg {
                                let mut add_mask = 0usize;
                                let mut all_mapped = true;
                                for ce in ctrl_exprs {
                                    let cv = self.eval_expr(ce, vars)?;
                                    if let VmVal::QReg {
                                        width, phys_base, ..
                                    } = cv
                                    {
                                        if phys_base != PHYS_UNMAPPED {
                                            for b in 0..(width as usize) {
                                                add_mask |= 1usize << (phys_base as usize + b);
                                            }
                                        } else {
                                            all_mapped = false;
                                            break;
                                        }
                                    } else {
                                        all_mapped = false;
                                        break;
                                    }
                                }
                                if all_mapped {
                                    let prev_mask = self.active_ctrl_mask;
                                    self.active_ctrl_mask = prev_mask | add_mask;
                                    let res = self.eval_expr(inner, vars);
                                    self.active_ctrl_mask = prev_mask;
                                    return res;
                                }
                            }
                        }
                    }
                }
                self.recording_stack.push(Vec::new());
                let res = self.eval_expr(inner, vars);
                let recorded = self.recording_stack.pop().unwrap_or_default();
                let val = res?;
                let transformed = match kind {
                    ModKind::Adj => invert_stmts(&recorded),
                    ModKind::Ctrl(ctrl_exprs) => {
                        let mut ctrls = Vec::new();
                        let mut neg_wires = Vec::new();
                        for ce in ctrl_exprs {
                            if let Expr::Unary { op: UnOp::Not, expr: inner_c, .. } = ce {
                                let cv = self.eval_expr(inner_c, vars)?;
                                let ws = cv.wires();
                                neg_wires.extend(ws.clone());
                                ctrls.extend(ws);
                            } else {
                                let cv = self.eval_expr(ce, vars)?;
                                ctrls.extend(cv.wires());
                            }
                        }
                        let controlled: Vec<MirStmt> = recorded
                            .into_iter()
                            .map(|s| apply_controls_to_stmt(s, &ctrls))
                            .collect();
                        if neg_wires.is_empty() {
                            controlled
                        } else {
                            let flip_x: Vec<MirStmt> = neg_wires
                                .into_iter()
                                .map(|w| MirStmt::Gate {
                                    kind: MirGateKind::X,
                                    controls: vec![],
                                    targets: vec![w],
                                })
                                .collect();
                            vec![MirStmt::Conjugate {
                                compute: flip_x,
                                action: controlled,
                                target: None,
                            }]
                        }
                    }
                };
                self.emit_or_exec_mir(transformed);
                Ok(val)
            }
            Expr::Call { callee, args, .. } | Expr::GenericCall { callee, args, .. } => {
                // Handle `delete(m, key)` mutating map in-place
                if callee == "delete" && args.len() == 2 {
                    let key_val = self.eval_expr(&args[1], vars)?;
                    let key_s = key_val
                        .as_str_ref()
                        .map(|s| s.to_owned())
                        .unwrap_or_else(|| key_val.as_str());
                    if let Expr::Ident(mname, _) = &args[0] {
                        if let Some(VmVal::Map(mut m_arc)) = vars.remove(mname) {
                            Arc::make_mut(&mut m_arc).remove(&key_s);
                            vars.insert(mname.clone(), VmVal::Map(m_arc));
                        }
                    }
                    return Ok(VmVal::Void);
                }
                let mut eval_args = Vec::with_capacity(args.len());
                for a in args {
                    eval_args.push(self.eval_expr(a, vars)?);
                }
                // Check if `callee` is a local closure variable
                if let Some(VmVal::Closure(clos)) = vars.get(callee).cloned() {
                    let mut env = clos.env.clone();
                    for (p, v) in clos.params.iter().zip(eval_args.into_iter()) {
                        env.insert(p.clone(), v);
                    }
                    let sig = self.exec_block(&clos.body, &mut env)?;
                    return Ok(match sig {
                        FlowSignal::Return(v) => v,
                        _ => VmVal::Void,
                    });
                }
                self.eval_call(callee, eval_args, vars)
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
                ..
            } => {
                let mut eval_args = Vec::with_capacity(args.len());
                for a in args {
                    eval_args.push(self.eval_expr(a, vars)?);
                }
                if let Expr::Ident(pkg_or_var, _) = receiver.as_ref() {
                    if !vars.contains_key(pkg_or_var) {
                        let qualified = format!("{}__{}", pkg_or_var, method);
                        if self.funcs.contains_key(&qualified) {
                            return self.eval_call(&qualified, eval_args, vars);
                        }
                        return self.eval_call(method, eval_args, vars);
                    }
                }
                let rval = self.eval_expr(receiver, vars)?;
                if let VmVal::Struct(st) = &rval {
                    let mangled = format!("{}__{}", st.layout.name, method);
                    if self.funcs.contains_key(&mangled) {
                        let mut full_args = vec![rval];
                        full_args.extend(eval_args);
                        return self.eval_call(&mangled, full_args, vars);
                    }
                }
                self.eval_call(method, eval_args, vars)
            }
        }
    }

    fn resolve_const_expr(&self, c: &ConstExpr, vars: &HashMap<String, VmVal>) -> usize {
        match c {
            ConstExpr::Int(n) => *n,
            ConstExpr::Ident(s) => vars
                .get(s)
                .map(|v| v.as_int().max(0) as usize)
                .or_else(|| self.const_uints.get(s).copied())
                .unwrap_or(1),
            ConstExpr::BinOp(op, l, r) => {
                let lv = self.resolve_const_expr(l, vars);
                let rv = self.resolve_const_expr(r, vars);
                match op {
                    BinOp::Add => lv.saturating_add(rv),
                    BinOp::Sub => lv.saturating_sub(rv),
                    BinOp::Mul => lv.saturating_mul(rv),
                    BinOp::Div => if rv != 0 { lv / rv } else { 1 },
                    BinOp::Shl => lv.wrapping_shl(rv as u32),
                    BinOp::Shr => lv.wrapping_shr(rv as u32),
                    _ => lv,
                }
            }
        }
    }

    pub(crate) fn eval_call(
        &mut self,
        callee: &str,
        args: Vec<VmVal>,
        vars: &HashMap<String, VmVal>,
    ) -> Result<VmVal, String> {
        // 1. Built-in 1-qubit quantum gates (with direct physical-index fast path)
        let one_q = match callee {
            "X" | "NOT" => Some(MirGateKind::X),
            "Y" => Some(MirGateKind::Y),
            "Z" => Some(MirGateKind::Z),
            "H" => Some(MirGateKind::H),
            "S" => Some(MirGateKind::S),
            "Sdg" => Some(MirGateKind::Sdg),
            "T" => Some(MirGateKind::T),
            "Tdg" => Some(MirGateKind::Tdg),
            _ => None,
        };
        if let Some(kind) = one_q {
            if let Some(q) = args.first() {
                if self.recording_stack.is_empty() {
                    if let VmVal::QReg {
                        width, phys_base, ..
                    } = q
                    {
                        if *phys_base != PHYS_UNMAPPED {
                            let base = *phys_base as usize;
                            let w = *width as usize;
                            let cm = self.active_ctrl_mask;
                            for b in 0..w {
                                self.q_apply_gate_idx(&kind, cm, base + b);
                            }
                            return Ok(VmVal::Void);
                        }
                    }
                }
                let stmts: Vec<MirStmt> = q
                    .wires()
                    .into_iter()
                    .map(|w| MirStmt::Gate {
                        kind: kind.clone(),
                        controls: vec![],
                        targets: vec![w],
                    })
                    .collect();
                self.emit_or_exec_mir(stmts);
            }
            return Ok(VmVal::Void);
        }

        // 2. Parameterized rotations Rx, Ry, Rz, Phase, P
        if matches!(callee, "Rx" | "Ry" | "Rz" | "Phase" | "P") && args.len() == 2 {
            let theta = args[0].as_float();
            let kind = match callee {
                "Rx" => MirGateKind::Rx(theta),
                "Ry" => MirGateKind::Ry(theta),
                "Rz" => MirGateKind::Rz(theta),
                _ => MirGateKind::Phase(theta),
            };
            if self.recording_stack.is_empty() {
                if let VmVal::QReg {
                    width, phys_base, ..
                } = &args[1]
                {
                    if *phys_base != PHYS_UNMAPPED {
                        let base = *phys_base as usize;
                        let w = *width as usize;
                        let cm = self.active_ctrl_mask;
                        for b in 0..w {
                            self.q_apply_gate_idx(&kind, cm, base + b);
                        }
                        return Ok(VmVal::Void);
                    }
                }
            }
            let stmts: Vec<MirStmt> = args[1]
                .wires()
                .into_iter()
                .map(|w| MirStmt::Gate {
                    kind: kind.clone(),
                    controls: vec![],
                    targets: vec![w],
                })
                .collect();
            self.emit_or_exec_mir(stmts);
            return Ok(VmVal::Void);
        }

        // 3. Controlled phase CP, CRz
        if matches!(callee, "CP" | "CRz") && args.len() == 3 {
            let theta = args[0].as_float();
            let kind = if callee == "CRz" {
                MirGateKind::Rz(theta)
            } else {
                MirGateKind::Phase(theta)
            };
            if self.recording_stack.is_empty() {
                if let (
                    VmVal::QReg {
                        width: cw,
                        phys_base: cb,
                        ..
                    },
                    VmVal::QReg {
                        width: tw,
                        phys_base: tb,
                        ..
                    },
                ) = (&args[1], &args[2])
                {
                    if *cb != PHYS_UNMAPPED && *tb != PHYS_UNMAPPED {
                        let mut cm = self.active_ctrl_mask;
                        for b in 0..(*cw as usize) {
                            cm |= 1usize << (*cb as usize + b);
                        }
                        for b in 0..(*tw as usize) {
                            self.q_apply_gate_idx(&kind, cm, *tb as usize + b);
                        }
                        return Ok(VmVal::Void);
                    }
                }
            }
            let ctrls = args[1].wires();
            let stmts: Vec<MirStmt> = args[2]
                .wires()
                .into_iter()
                .map(|t| MirStmt::Gate {
                    kind: kind.clone(),
                    controls: ctrls.clone(),
                    targets: vec![t],
                })
                .collect();
            self.emit_or_exec_mir(stmts);
            return Ok(VmVal::Void);
        }

        // 4. CX / CNOT
        if matches!(callee, "CX" | "CNOT") && args.len() == 2 {
            if self.recording_stack.is_empty() {
                if let (
                    VmVal::QReg {
                        width: cw,
                        phys_base: cb,
                        ..
                    },
                    VmVal::QReg {
                        width: tw,
                        phys_base: tb,
                        ..
                    },
                ) = (&args[0], &args[1])
                {
                    if *cb != PHYS_UNMAPPED && *tb != PHYS_UNMAPPED {
                        let n = (*cw).min(*tw) as usize;
                        let base_cm = self.active_ctrl_mask;
                        for b in 0..n {
                            self.q_apply_2q_ctrl_idx(
                                &MirGateKind::X,
                                base_cm,
                                *cb as usize + b,
                                *tb as usize + b,
                            );
                        }
                        return Ok(VmVal::Void);
                    }
                }
            }
            let cw = args[0].wires();
            let tw = args[1].wires();
            let stmts: Vec<MirStmt> = cw
                .into_iter()
                .zip(tw)
                .map(|(c, t)| MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![c],
                    targets: vec![t],
                })
                .collect();
            self.emit_or_exec_mir(stmts);
            return Ok(VmVal::Void);
        }

        // 4b. CZ
        if callee == "CZ" && args.len() == 2 {
            if self.recording_stack.is_empty() {
                if let (
                    VmVal::QReg {
                        width: cw,
                        phys_base: cb,
                        ..
                    },
                    VmVal::QReg {
                        width: tw,
                        phys_base: tb,
                        ..
                    },
                ) = (&args[0], &args[1])
                {
                    if *cb != PHYS_UNMAPPED && *tb != PHYS_UNMAPPED {
                        let n = (*cw).min(*tw) as usize;
                        let base_cm = self.active_ctrl_mask;
                        for b in 0..n {
                            self.q_apply_2q_ctrl_idx(
                                &MirGateKind::Z,
                                base_cm,
                                *cb as usize + b,
                                *tb as usize + b,
                            );
                        }
                        return Ok(VmVal::Void);
                    }
                }
            }
            let cw = args[0].wires();
            let tw = args[1].wires();
            let stmts: Vec<MirStmt> = cw
                .into_iter()
                .zip(tw)
                .map(|(c, t)| MirStmt::Gate {
                    kind: MirGateKind::Z,
                    controls: vec![c],
                    targets: vec![t],
                })
                .collect();
            self.emit_or_exec_mir(stmts);
            return Ok(VmVal::Void);
        }

        // 5. CCX / Toffoli
        if matches!(callee, "CCX" | "Toffoli") && args.len() == 3 {
            if self.recording_stack.is_empty() {
                if let (Some(c0), Some(c1), Some(t)) = (
                    args[0].phys_qubit_idx(0),
                    args[1].phys_qubit_idx(0),
                    args[2].phys_qubit_idx(0),
                ) {
                    let cm = self.active_ctrl_mask | (1usize << c0) | (1usize << c1);
                    self.q_apply_gate_idx(&MirGateKind::X, cm, t);
                    return Ok(VmVal::Void);
                }
            }
            let c0 = args[0].wires();
            let c1 = args[1].wires();
            let t = args[2].wires();
            if let (Some(w0), Some(w1), Some(wt)) = (c0.first(), c1.first(), t.first()) {
                self.emit_or_exec_mir(vec![MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![w0.clone(), w1.clone()],
                    targets: vec![wt.clone()],
                }]);
            }
            return Ok(VmVal::Void);
        }

        // 6. Swap / SWAP
        if matches!(callee, "Swap" | "SWAP") && args.len() == 2 {
            if self.recording_stack.is_empty() {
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
                ) = (&args[0], &args[1])
                {
                    if *b0 != PHYS_UNMAPPED && *b1 != PHYS_UNMAPPED {
                        let n = (*w0).min(*w1) as usize;
                        let cm = self.active_ctrl_mask;
                        for b in 0..n {
                            self.q_apply_swap_idx(cm, *b0 as usize + b, *b1 as usize + b);
                        }
                        return Ok(VmVal::Void);
                    }
                }
            }
            let w0 = args[0].wires();
            let w1 = args[1].wires();
            let stmts: Vec<MirStmt> = w0
                .into_iter()
                .zip(w1)
                .map(|(a, b)| MirStmt::Gate {
                    kind: MirGateKind::Swap,
                    controls: vec![],
                    targets: vec![a, b],
                })
                .collect();
            self.emit_or_exec_mir(stmts);
            return Ok(VmVal::Void);
        }

        // 7. CuccaroAdd, CuccaroSub, DraperAdd, DraperSub
        if matches!(
            callee,
            "CuccaroAdd" | "CuccaroSub" | "DraperAdd" | "DraperSub"
        ) && args.len() == 2
        {
            let op = if callee.ends_with("Sub") {
                BinOp::Sub
            } else {
                BinOp::Add
            };
            self.exec_quantum_inplace_arith(op, &args[0], &args[1]);
            return Ok(VmVal::Void);
        }

        // 8. reset(q)
        if callee == "reset" && args.len() == 1 {
            let stmts: Vec<MirStmt> = args[0]
                .wires()
                .into_iter()
                .map(|qubit| MirStmt::Reset { qubit })
                .collect();
            self.emit_or_exec_mir(stmts);
            return Ok(VmVal::Void);
        }

        // 9. Classical & Hybrid Built-ins
        match callee {
            "len" => {
                let n = match args.first() {
                    Some(VmVal::Str(s)) => s.len() as i64,
                    Some(VmVal::Slice(s)) => s.elems.len() as i64,
                    Some(VmVal::Map(m)) => m.len() as i64,
                    Some(VmVal::QReg { width, .. }) => *width as i64,
                    _ => 0,
                };
                return Ok(VmVal::Int(n));
            }
            "int" | "int32" | "int64" | "uint" | "uint64" | "byte" | "rune" => {
                return Ok(VmVal::Int(args.first().map(|v| v.as_int()).unwrap_or(0)));
            }
            "float32" | "float64" => {
                return Ok(VmVal::Float(args.first().map(|v| v.as_float()).unwrap_or(0.0)));
            }
            "string" => {
                if let Some(VmVal::Str(s)) = args.first() {
                    return Ok(VmVal::Str(Arc::clone(s)));
                }
                return Ok(VmVal::str_val(
                    args.first().map(|v| v.as_str()).unwrap_or_default(),
                ));
            }
            "bool" => {
                return Ok(VmVal::Bool(args.first().map(|v| v.as_bool()).unwrap_or(false)));
            }
            "complex" => {
                let re = args.first().map(|v| v.as_float()).unwrap_or(0.0);
                let im = args.get(1).map(|v| v.as_float()).unwrap_or(0.0);
                return Ok(VmVal::Complex(re, im));
            }
            "real" => {
                let re = match args.first() {
                    Some(VmVal::Complex(r, _)) => *r,
                    Some(other) => other.as_float(),
                    None => 0.0,
                };
                return Ok(VmVal::Float(re));
            }
            "imag" => {
                let im = match args.first() {
                    Some(VmVal::Complex(_, i)) => *i,
                    _ => 0.0,
                };
                return Ok(VmVal::Float(im));
            }
            "sin" => return Ok(VmVal::Float(args.first().map(|v| v.as_float().sin()).unwrap_or(0.0))),
            "cos" => return Ok(VmVal::Float(args.first().map(|v| v.as_float().cos()).unwrap_or(0.0))),
            "tan" => return Ok(VmVal::Float(args.first().map(|v| v.as_float().tan()).unwrap_or(0.0))),
            "sqrt" => return Ok(VmVal::Float(args.first().map(|v| v.as_float().sqrt()).unwrap_or(0.0))),
            "abs" => return Ok(VmVal::Float(args.first().map(|v| v.as_float().abs()).unwrap_or(0.0))),
            "exp" => return Ok(VmVal::Float(args.first().map(|v| v.as_float().exp()).unwrap_or(1.0))),
            "log" => return Ok(VmVal::Float(args.first().map(|v| v.as_float().ln()).unwrap_or(0.0))),
            "floor" => return Ok(VmVal::Float(args.first().map(|v| v.as_float().floor()).unwrap_or(0.0))),
            "ceil" => return Ok(VmVal::Float(args.first().map(|v| v.as_float().ceil()).unwrap_or(0.0))),
            "pow" => {
                let a = args.first().map(|v| v.as_float()).unwrap_or(0.0);
                let b = args.get(1).map(|v| v.as_float()).unwrap_or(1.0);
                return Ok(VmVal::Float(a.powf(b)));
            }
            "atan2" => {
                let y = args.first().map(|v| v.as_float()).unwrap_or(0.0);
                let x = args.get(1).map(|v| v.as_float()).unwrap_or(1.0);
                return Ok(VmVal::Float(y.atan2(x)));
            }
            "append" => {
                let mut iter = args.into_iter();
                if let Some(VmVal::Slice(mut slice_arc)) = iter.next() {
                    if Arc::strong_count(&slice_arc) == 1 {
                        let slice_obj = Arc::make_mut(&mut slice_arc);
                        let gc_h = slice_obj.gc;
                        for elem in iter {
                            let ch = self.elem_gc_handle(&elem);
                            if let Some(h) = gc_h {
                                self.gc.push_slice_child(h, ch);
                            }
                            slice_obj.elems.push(elem);
                        }
                        return Ok(VmVal::Slice(slice_arc));
                    }
                    let mut v = Vec::with_capacity(slice_arc.elems.len() + iter.len());
                    v.extend(slice_arc.elems.iter().cloned());
                    v.extend(iter);
                    return Ok(self.alloc_slice_val(v));
                }
                return Ok(self.alloc_slice_val(Vec::new()));
            }
            "int_to_str" => {
                let n = args.first().map(|v| v.as_int()).unwrap_or(0);
                return Ok(VmVal::str_val(n.to_string()));
            }
            "float_to_str" => {
                let f = args.first().map(|v| v.as_float()).unwrap_or(0.0);
                return Ok(VmVal::str_val(format!("{:.8}", f)));
            }
            "str_to_int" => {
                let n = if let Some(s) = args.first().and_then(|v| v.as_str_ref()) {
                    s.trim().parse::<i64>().unwrap_or(0)
                } else {
                    let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                    s.trim().parse::<i64>().unwrap_or(0)
                };
                return Ok(VmVal::Int(n));
            }
            "char_at" => {
                let idx = args.get(1).map(|v| v.as_int().max(0) as usize).unwrap_or(0);
                let b = if let Some(s) = args.first().and_then(|v| v.as_str_ref()) {
                    s.as_bytes().get(idx).copied()
                } else {
                    let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                    s.as_bytes().get(idx).copied()
                };
                let ch = b.map(|c| (c as char).to_string()).unwrap_or_default();
                return Ok(VmVal::str_val(ch));
            }
            "byte_at" => {
                let idx = args.get(1).map(|v| v.as_int().max(0) as usize).unwrap_or(0);
                let b = if let Some(s) = args.first().and_then(|v| v.as_str_ref()) {
                    s.as_bytes().get(idx).copied().unwrap_or(0) as i64
                } else {
                    let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                    s.as_bytes().get(idx).copied().unwrap_or(0) as i64
                };
                return Ok(VmVal::Int(b));
            }
            "from_byte" => {
                let b = args.first().map(|v| v.as_int() as u8).unwrap_or(0);
                return Ok(VmVal::str_val((b as char).to_string()));
            }
            "ord" => {
                let b = if let Some(s) = args.first().and_then(|v| v.as_str_ref()) {
                    s.as_bytes().first().copied().unwrap_or(0) as i64
                } else {
                    let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                    s.as_bytes().first().copied().unwrap_or(0) as i64
                };
                return Ok(VmVal::Int(b));
            }
            "substr" => {
                let start = args.get(1).map(|v| v.as_int().max(0) as usize).unwrap_or(0);
                if let Some(s) = args.first().and_then(|v| v.as_str_ref()) {
                    let end = args
                        .get(2)
                        .map(|v| v.as_int().max(0) as usize)
                        .unwrap_or(s.len());
                    let st = start.min(s.len());
                    let en = end.min(s.len()).max(st);
                    return Ok(VmVal::str_val(&s[st..en]));
                }
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                let end = args
                    .get(2)
                    .map(|v| v.as_int().max(0) as usize)
                    .unwrap_or(s.len());
                let st = start.min(s.len());
                let en = end.min(s.len()).max(st);
                return Ok(VmVal::str_val(&s[st..en]));
            }
            "contains" => {
                if let (Some(s), Some(sub)) = (
                    args.first().and_then(|v| v.as_str_ref()),
                    args.get(1).and_then(|v| v.as_str_ref()),
                ) {
                    return Ok(VmVal::Bool(s.contains(sub)));
                }
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                let sub = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Bool(s.contains(&sub)));
            }
            "starts_with" => {
                if let (Some(s), Some(p)) = (
                    args.first().and_then(|v| v.as_str_ref()),
                    args.get(1).and_then(|v| v.as_str_ref()),
                ) {
                    return Ok(VmVal::Bool(s.starts_with(p)));
                }
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                let p = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Bool(s.starts_with(&p)));
            }
            "ends_with" => {
                if let (Some(s), Some(p)) = (
                    args.first().and_then(|v| v.as_str_ref()),
                    args.get(1).and_then(|v| v.as_str_ref()),
                ) {
                    return Ok(VmVal::Bool(s.ends_with(p)));
                }
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                let p = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Bool(s.ends_with(&p)));
            }
            "trim" => {
                if let Some(s) = args.first().and_then(|v| v.as_str_ref()) {
                    return Ok(VmVal::str_val(s.trim()));
                }
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::str_val(s.trim()));
            }
            "split" => {
                let parts: Vec<VmVal> = if let (Some(s), Some(sep)) = (
                    args.first().and_then(|v| v.as_str_ref()),
                    args.get(1).and_then(|v| v.as_str_ref()),
                ) {
                    s.split(sep).map(VmVal::str_val).collect()
                } else {
                    let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                    let sep = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                    s.split(&sep).map(VmVal::str_val).collect()
                };
                return Ok(self.alloc_slice_val(parts));
            }
            "join" => {
                let sep = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                if let Some(VmVal::Slice(s)) = args.first() {
                    let strs: Vec<String> = s.elems.iter().map(|v| v.as_str()).collect();
                    return Ok(VmVal::str_val(strs.join(&sep)));
                }
                return Ok(VmVal::str_val(""));
            }
            "replace" => {
                if let (Some(s), Some(from), Some(to)) = (
                    args.first().and_then(|v| v.as_str_ref()),
                    args.get(1).and_then(|v| v.as_str_ref()),
                    args.get(2).and_then(|v| v.as_str_ref()),
                ) {
                    return Ok(VmVal::str_val(s.replace(from, to)));
                }
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                let from = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                let to = args.get(2).map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::str_val(s.replace(&from, &to)));
            }
            "print" => {
                let text: Vec<String> = args.iter().map(|v| v.as_str()).collect();
                self.stdout.push_str(&text.join(" "));
                return Ok(VmVal::Void);
            }
            "println" => {
                let text: Vec<String> = args.iter().map(|v| v.as_str()).collect();
                self.stdout.push_str(&text.join(" "));
                self.stdout.push('\n');
                return Ok(VmVal::Void);
            }
            "eprintln" => {
                let text: Vec<String> = args.iter().map(|v| v.as_str()).collect();
                eprintln!("{}", text.join(" "));
                return Ok(VmVal::Void);
            }
            "format" => {
                let text: Vec<String> = args.iter().map(|v| v.as_str()).collect();
                return Ok(VmVal::str_val(text.join("")));
            }
            "read_file" => {
                let path = args.first().map(|v| v.as_str()).unwrap_or_default();
                let content = fs::read_to_string(&path)
                    .map_err(|e| format!("read_file(`{}`) failed: {}", path, e))?;
                return Ok(VmVal::str_val(content));
            }
            "write_file" => {
                let path = args.first().map(|v| v.as_str()).unwrap_or_default();
                let content = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                let ok = fs::write(&path, content).is_ok();
                return Ok(VmVal::Bool(ok));
            }
            "net_dial" => {
                let addr = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Int(self.net.lock().unwrap().dial(&addr)));
            }
            "net_dial_tls" => {
                let host = args.first().map(|v| v.as_str()).unwrap_or_default();
                let port = args.get(1).map(|v| v.as_int()).unwrap_or(443);
                let insecure = args.get(2).map(|v| v.as_bool()).unwrap_or(false);
                return Ok(VmVal::Int(
                    self.net.lock().unwrap().dial_tls(&host, port, insecure),
                ));
            }
            "net_listen" => {
                let addr = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Int(self.net.lock().unwrap().listen(&addr)));
            }
            "net_listen_tls" => {
                let addr = args.first().map(|v| v.as_str()).unwrap_or_default();
                let cert = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                let key = args.get(2).map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Int(
                    self.net.lock().unwrap().listen_tls(&addr, &cert, &key),
                ));
            }
            "net_local_addr" => {
                let id = args.first().map(|v| v.as_int()).unwrap_or(-1);
                return Ok(VmVal::str_val(self.net.lock().unwrap().local_addr(id)));
            }
            "net_accept" => {
                let id = args.first().map(|v| v.as_int()).unwrap_or(-1);
                return Ok(VmVal::Int(self.net.lock().unwrap().accept(id)));
            }
            "net_read" => {
                let id = args.first().map(|v| v.as_int()).unwrap_or(-1);
                let max_b = args.get(1).map(|v| v.as_int().max(1) as usize).unwrap_or(4096);
                return Ok(VmVal::str_val(self.net.lock().unwrap().read(id, max_b)));
            }
            "net_read_all" => {
                let id = args.first().map(|v| v.as_int()).unwrap_or(-1);
                return Ok(VmVal::str_val(self.net.lock().unwrap().read_all(id)));
            }
            "net_write" => {
                let id = args.first().map(|v| v.as_int()).unwrap_or(-1);
                let data = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Int(self.net.lock().unwrap().write(id, &data)));
            }
            "net_close" => {
                let id = args.first().map(|v| v.as_int()).unwrap_or(-1);
                return Ok(VmVal::Bool(self.net.lock().unwrap().close(id)));
            }
            "net_last_error" => {
                return Ok(VmVal::str_val(self.net.lock().unwrap().last_error.clone()));
            }
            "http_request_raw" => {
                let method = args.first().map(|v| v.as_str()).unwrap_or_else(|| "GET".into());
                let url = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                let headers = args.get(2).map(|v| v.as_str()).unwrap_or_default();
                let body = args.get(3).map(|v| v.as_str()).unwrap_or_default();
                let insecure = args.get(4).map(|v| v.as_bool()).unwrap_or(false);
                let res = self
                    .net
                    .lock()
                    .unwrap()
                    .http_request_raw(&method, &url, &headers, &body, insecure);
                let items = res.into_iter().map(VmVal::str_val).collect();
                return Ok(self.alloc_slice_val(items));
            }
            "close" => {
                if let Some(VmVal::Chan(ch)) = args.first() {
                    ch.close();
                }
                return Ok(VmVal::Void);
            }
            "panic" => {
                let msg = args
                    .first()
                    .map(|v| v.as_str())
                    .unwrap_or_else(|| "panic".to_string());
                self.active_panic = Some(msg.clone());
                return Err(format!("__QGO_PANIC__:{}", msg));
            }
            "recover" => {
                let msg = self.active_panic.take().unwrap_or_default();
                return Ok(VmVal::str_val(msg));
            }
            "os_getenv" => {
                let k = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::str_val(crate::sys_rt::os_getenv(&k)));
            }
            "os_setenv" => {
                let k = args.first().map(|v| v.as_str()).unwrap_or_default();
                let v = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Bool(crate::sys_rt::os_setenv(&k, &v)));
            }
            "os_cwd" => return Ok(VmVal::str_val(crate::sys_rt::os_cwd())),
            "os_mkdir_all" => {
                let p = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Bool(crate::sys_rt::os_mkdir_all(&p)));
            }
            "os_remove" => {
                let p = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Bool(crate::sys_rt::os_remove(&p)));
            }
            "os_file_exists" => {
                let p = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Bool(crate::sys_rt::os_file_exists(&p)));
            }
            "os_read_dir" => {
                let p = args.first().map(|v| v.as_str()).unwrap_or_default();
                let items = crate::sys_rt::os_read_dir(&p)
                    .into_iter()
                    .map(VmVal::str_val)
                    .collect();
                return Ok(self.alloc_slice_val(items));
            }
            "os_exec" => {
                let cmd = args.first().map(|v| v.as_str()).unwrap_or_default();
                let argv: Vec<String> = match args.get(1) {
                    Some(VmVal::Slice(vs)) => vs.elems.iter().map(|v| v.as_str()).collect(),
                    _ => Vec::new(),
                };
                let items = crate::sys_rt::os_exec(&cmd, &argv)
                    .into_iter()
                    .map(VmVal::str_val)
                    .collect();
                return Ok(self.alloc_slice_val(items));
            }
            "time_now_ms" => return Ok(VmVal::Int(crate::sys_rt::time_now_ms())),
            "time_now_ns" => return Ok(VmVal::Int(crate::sys_rt::time_now_ns())),
            "time_sleep_ms" => {
                let ms = args.first().map(|v| v.as_int()).unwrap_or(0);
                crate::sys_rt::time_sleep_ms(ms);
                return Ok(VmVal::Void);
            }
            "crypto_sha256" => {
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::str_val(crate::sys_rt::sha256_hex(&s)));
            }
            "crypto_hmac_sha256" => {
                let k = args.first().map(|v| v.as_str()).unwrap_or_default();
                let d = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::str_val(crate::sys_rt::hmac_sha256_hex(&k, &d)));
            }
            "crypto_base64_encode" => {
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::str_val(crate::sys_rt::base64_encode(&s)));
            }
            "crypto_base64_decode" => {
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::str_val(crate::sys_rt::base64_decode(&s)));
            }
            "crypto_random_hex" => {
                let n = args.first().map(|v| v.as_int().max(0) as usize).unwrap_or(16);
                return Ok(VmVal::str_val(crate::sys_rt::random_hex(n)));
            }
            "str_to_lower" => {
                if let Some(s) = args.first().and_then(|v| v.as_str_ref()) {
                    return Ok(VmVal::str_val(s.to_lowercase()));
                }
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::str_val(s.to_lowercase()));
            }
            "str_to_upper" => {
                if let Some(s) = args.first().and_then(|v| v.as_str_ref()) {
                    return Ok(VmVal::str_val(s.to_uppercase()));
                }
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::str_val(s.to_uppercase()));
            }
            "str_index_of" => {
                if let (Some(s), Some(sub)) = (
                    args.first().and_then(|v| v.as_str_ref()),
                    args.get(1).and_then(|v| v.as_str_ref()),
                ) {
                    return Ok(VmVal::Int(crate::sys_rt::str_index_of(s, sub)));
                }
                let s = args.first().map(|v| v.as_str()).unwrap_or_default();
                let sub = args.get(1).map(|v| v.as_str()).unwrap_or_default();
                return Ok(VmVal::Int(crate::sys_rt::str_index_of(&s, &sub)));
            }
            "args" => {
                let items = self
                    .cli_args
                    .iter()
                    .map(|s| VmVal::str_val(s.clone()))
                    .collect();
                return Ok(self.alloc_slice_val(items));
            }
            "assert" => {
                let cond = args.first().map(|v| v.as_bool()).unwrap_or(false);
                if !cond {
                    let msg = args
                        .get(1)
                        .map(|v| v.as_str())
                        .unwrap_or_else(|| "assertion failed".to_owned());
                    return Err(format!("AssertionFailed: {}", msg));
                }
                return Ok(VmVal::Void);
            }
            "assert_eq" => {
                let a = args.first().cloned().unwrap_or(VmVal::Void);
                let b = args.get(1).cloned().unwrap_or(VmVal::Void);
                if a != b {
                    return Err(format!(
                        "AssertionEqualFailed: left = `{}`, right = `{}`",
                        a.as_str(),
                        b.as_str()
                    ));
                }
                return Ok(VmVal::Void);
            }
            "prob_zero" => {
                if let Some(q) = args.first() {
                    if let Some(idx) = q.phys_qubit_idx(0) {
                        return Ok(VmVal::Float(self.q_prob_zero_idx(idx)));
                    }
                    if let Some(w) = q.wires().first() {
                        if let Some(ref stab) = self.stab_sim {
                            return Ok(VmVal::Float(stab.prob_zero(w)));
                        }
                        self.sim.flush_all_1q();
                        return Ok(VmVal::Float(self.sim.prob_zero(w)));
                    }
                }
                return Ok(VmVal::Float(1.0));
            }
            "prob_basis" => {
                self.promote_to_statevector();
                self.sim.flush_all_1q();
                if let (Some(q), Some(expected)) = (args.first(), args.get(1)) {
                    let wires = q.wires();
                    let val = expected.as_int().max(0) as usize;
                    return Ok(VmVal::Float(self.sim.prob_wires_basis(&wires, val)));
                }
                return Ok(VmVal::Float(0.0));
            }
            "peek_uint" => {
                self.promote_to_statevector();
                self.sim.flush_all_1q();
                if let Some(q) = args.first() {
                    let wires = q.wires();
                    return Ok(VmVal::Int(self.sim.peek_wires_uint(&wires) as i64));
                }
                return Ok(VmVal::Int(0));
            }
            "gc_collect" => {
                let swept = self.collect_gc_roots_and_sweep(vars, None);
                return Ok(VmVal::Int(swept as i64));
            }
            "gc_live_objects" => {
                return Ok(VmVal::Int(self.gc.live_objects as i64));
            }
            "gc_total_swept" => {
                return Ok(VmVal::Int(self.gc.total_swept_objects as i64));
            }
            "gc_live_bytes" => {
                return Ok(VmVal::Int(self.gc.live_bytes as i64));
            }
            "qpool_recycled_count" => {
                return Ok(VmVal::Int(self.sim.recycled_qubit_count as i64));
            }
            "qpool_peak_qubits" => {
                return Ok(VmVal::Int(self.sim.num_qubits as i64));
            }
            _ => {}
        }

        // 10. User-defined function call (preserve outer frame roots across GC)
        self.call_frame_stack.push(vars.clone());
        let res = self.call_function(callee, args);
        self.call_frame_stack.pop();
        res
    }
}

fn stmt_touches_ident(stmt: &Stmt, var: &str) -> bool {
    match stmt {
        Stmt::Decl { name, init, .. } => name == var || expr_touches_ident(init, var),
        Stmt::Assign { target, value, .. } => {
            expr_touches_ident(target, var) || expr_touches_ident(value, var)
        }
        Stmt::DeferAdj { call, target, .. } => {
            target.as_deref() == Some(var) || expr_touches_ident(call, var)
        }
        Stmt::QuantumMod { kind, body, .. } => {
            let c_touch = match kind {
                ModKind::Adj => false,
                ModKind::Ctrl(cs) => cs.iter().any(|e| expr_touches_ident(e, var)),
            };
            c_touch || stmt_touches_ident(body, var)
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            ..
        } => {
            expr_touches_ident(cond, var)
                || then_block.stmts.iter().any(|s| stmt_touches_ident(s, var))
                || else_block
                    .as_ref()
                    .map(|b| b.stmts.iter().any(|s| stmt_touches_ident(s, var)))
                    .unwrap_or(false)
        }
        Stmt::For {
            init,
            cond,
            post,
            body,
            ..
        } => {
            init.as_ref().map(|s| stmt_touches_ident(s, var)).unwrap_or(false)
                || cond.as_ref().map(|e| expr_touches_ident(e, var)).unwrap_or(false)
                || post.as_ref().map(|s| stmt_touches_ident(s, var)).unwrap_or(false)
                || body.stmts.iter().any(|s| stmt_touches_ident(s, var))
        }
        Stmt::Return { value, .. } => value
            .as_ref()
            .map(|e| expr_touches_ident(e, var))
            .unwrap_or(false),
        Stmt::MultiDecl { names, init, .. } => {
            names.iter().any(|n| n == var) || expr_touches_ident(init, var)
        }
        Stmt::MultiAssign { targets, value, .. } => {
            targets.iter().any(|t| expr_touches_ident(t, var)) || expr_touches_ident(value, var)
        }
        Stmt::DeferCall { call, .. } => expr_touches_ident(call, var),
        Stmt::Switch {
            tag,
            cases,
            default_block,
            ..
        } => {
            tag.as_ref().map(|e| expr_touches_ident(e, var)).unwrap_or(false)
                || cases.iter().any(|c| {
                    c.values.iter().any(|v| expr_touches_ident(v, var))
                        || c.body.iter().any(|s| stmt_touches_ident(s, var))
                })
                || default_block
                    .as_ref()
                    .map(|bs| bs.iter().any(|s| stmt_touches_ident(s, var)))
                    .unwrap_or(false)
        }
        Stmt::ForRange { iter, body, .. } => {
            expr_touches_ident(iter, var) || body.stmts.iter().any(|s| stmt_touches_ident(s, var))
        }
        Stmt::Break(_) | Stmt::Continue(_) => false,
        Stmt::Block(b) => b.stmts.iter().any(|s| stmt_touches_ident(s, var)),
        Stmt::Expr { expr, .. } | Stmt::Go { call: expr, .. } => expr_touches_ident(expr, var),
        Stmt::ChanSend { chan, value, .. } => {
            expr_touches_ident(chan, var) || expr_touches_ident(value, var)
        }
        Stmt::Select { .. } => false,
    }
}

fn expr_touches_ident(expr: &Expr, var: &str) -> bool {
    match expr {
        Expr::Ident(name, _) => name == var,
        Expr::Measure { arg, .. } => expr_touches_ident(arg, var),
        Expr::Call { callee, args, .. } => {
            if matches!(
                callee.as_str(),
                "prob_zero"
                    | "prob_basis"
                    | "peek_uint"
                    | "assert"
                    | "assert_eq"
                    | "qpool_recycled_count"
                    | "qpool_peak_qubits"
                    | "gc_collect"
                    | "gc_live_objects"
                    | "gc_total_swept"
                    | "gc_live_bytes"
            ) {
                false
            } else {
                args.iter().any(|a| expr_touches_ident(a, var))
            }
        }
        Expr::Index { base, index, .. } => {
            expr_touches_ident(base, var) || expr_touches_ident(index, var)
        }
        Expr::Slice {
            base, start, end, ..
        } => {
            expr_touches_ident(base, var)
                || start.as_ref().map(|e| expr_touches_ident(e, var)).unwrap_or(false)
                || end.as_ref().map(|e| expr_touches_ident(e, var)).unwrap_or(false)
        }
        Expr::Binary { lhs, rhs, .. } => {
            expr_touches_ident(lhs, var) || expr_touches_ident(rhs, var)
        }
        Expr::Unary { expr: inner, .. } => expr_touches_ident(inner, var),
        Expr::QuantumMod { kind, expr: inner, .. } => {
            let c_touch = match kind {
                ModKind::Adj => false,
                ModKind::Ctrl(cs) => cs.iter().any(|e| expr_touches_ident(e, var)),
            };
            c_touch || expr_touches_ident(inner, var)
        }
        Expr::FieldAccess { base, .. } => expr_touches_ident(base, var),
        Expr::StructLit { fields, .. } => fields.iter().any(|(_, e)| expr_touches_ident(e, var)),
        Expr::SliceLit { elems, .. } => elems.iter().any(|e| expr_touches_ident(e, var)),
        _ => false,
    }
}
