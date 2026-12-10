//! Ahead-Of-Time (AOT) Rust & Native Executable Backend (`--target=rs` / `--target=native`).
//! Transpiles a full QGo `SourceFile` AST (classical + hybrid quantum-classical constructs,
//! structs, slices, strings, file I/O, and embedded statevector simulation runtime)
//! into standalone, zero-dependency Rust source code compilable by `rustc`.

use std::collections::HashMap;
use qgo_syntax::{
    BinOp, Block, ConstExpr, Expr, FuncDecl, ModKind, SourceFile, Stmt, TopLevelDecl, TypeExpr,
    UnOp,
};

pub fn emit_rust_aot(ast: &SourceFile) -> String {
    let mut emitter = RustEmitter::new(ast);
    emitter.emit_program()
}

struct RustEmitter<'a> {
    ast: &'a SourceFile,
    consts: HashMap<String, usize>,
    struct_fields: HashMap<String, Vec<(String, TypeExpr)>>,
    func_sigs: HashMap<String, &'a FuncDecl>,
    out: String,
    indent: usize,
}

impl<'a> RustEmitter<'a> {
    fn new(ast: &'a SourceFile) -> Self {
        let mut consts = HashMap::new();
        let mut struct_fields = HashMap::new();
        let mut func_sigs = HashMap::new();
        for item in &ast.items {
            match item {
                TopLevelDecl::Const(c) => {
                    if let Expr::IntLit(n, _) = c.value {
                        consts.insert(c.name.clone(), n.max(0) as usize);
                    }
                }
                TopLevelDecl::Struct(s) => {
                    let fields = s
                        .fields
                        .iter()
                        .map(|f| (f.name.clone(), f.ty.clone()))
                        .collect();
                    struct_fields.insert(s.name.clone(), fields);
                }
                TopLevelDecl::Func(f) => {
                    func_sigs.insert(f.name.clone(), f);
                }
                TopLevelDecl::TypeAlias(_) | TopLevelDecl::Interface(_) => {}
            }
        }
        Self {
            ast,
            consts,
            struct_fields,
            func_sigs,
            out: String::new(),
            indent: 0,
        }
    }

    fn push_indent(&mut self) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
    }

    fn writeln(&mut self, line: &str) {
        self.push_indent();
        self.out.push_str(line);
        self.out.push('\n');
    }

    fn rust_type(&self, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Bool => "bool".to_owned(),
            TypeExpr::Int | TypeExpr::Int32 | TypeExpr::Int64 | TypeExpr::Byte | TypeExpr::Rune => "i64".to_owned(),
            TypeExpr::Uint | TypeExpr::Uint64 => "u64".to_owned(),
            TypeExpr::Float32 | TypeExpr::Float64 => "f64".to_owned(),
            TypeExpr::Complex128 => "(f64, f64)".to_owned(),
            TypeExpr::StringTy => "String".to_owned(),
            TypeExpr::Slice(inner) | TypeExpr::Array(_, inner) => {
                format!("Vec<{}>", self.rust_type(inner))
            }
            TypeExpr::Map(k, v) => {
                format!(
                    "std::collections::HashMap<{}, {}>",
                    self.rust_type(k),
                    self.rust_type(v)
                )
            }
            TypeExpr::Chan(inner) => format!("QgoChan<{}>", self.rust_type(inner)),
            TypeExpr::Tuple(ts) => {
                let ps: Vec<String> = ts.iter().map(|t| self.rust_type(t)).collect();
                format!("({})", ps.join(", "))
            }
            TypeExpr::Func { params, ret_ty, .. } => {
                let ps: Vec<String> = params.iter().map(|t| self.rust_type(t)).collect();
                match ret_ty {
                    Some(r) => format!("fn({}) -> {}", ps.join(", "), self.rust_type(r)),
                    None => format!("fn({})", ps.join(", ")),
                }
            }
            TypeExpr::Named(s) => s.clone(),
            TypeExpr::Qubit | TypeExpr::QReg(_) | TypeExpr::QInt(_) | TypeExpr::QFixed(_, _) => {
                "QRegHandle".to_owned()
            }
        }
    }

    fn default_expr_for_type(&self, ty: &TypeExpr) -> String {
        match ty {
            TypeExpr::Bool => "false".to_owned(),
            TypeExpr::Int | TypeExpr::Int32 | TypeExpr::Int64 | TypeExpr::Byte | TypeExpr::Rune => "0i64".to_owned(),
            TypeExpr::Uint | TypeExpr::Uint64 => "0u64".to_owned(),
            TypeExpr::Float32 | TypeExpr::Float64 => "0.0f64".to_owned(),
            TypeExpr::Complex128 => "(0.0f64, 0.0f64)".to_owned(),
            TypeExpr::StringTy => "String::new()".to_owned(),
            TypeExpr::Slice(_) => "Vec::new()".to_owned(),
            TypeExpr::Map(_, _) => "std::collections::HashMap::new()".to_owned(),
            TypeExpr::Chan(_) => "QgoChan::new(1)".to_owned(),
            TypeExpr::Tuple(ts) => {
                let ps: Vec<String> = ts.iter().map(|t| self.default_expr_for_type(t)).collect();
                format!("({})", ps.join(", "))
            }
            TypeExpr::Func { .. } => "|| {}".to_owned(),
            TypeExpr::Array(c, inner) => {
                let n = c.resolve_static(&self.consts).unwrap_or(0);
                format!("vec![{}; {}]", self.default_expr_for_type(inner), n)
            }
            TypeExpr::Named(s) => format!("{}::default()", s),
            TypeExpr::Qubit => "rt_qalloc(1)".to_owned(),
            TypeExpr::QReg(c) | TypeExpr::QInt(c) | TypeExpr::QFixed(c, _) => {
                let n = c.resolve_static(&self.consts).unwrap_or(1);
                format!("rt_qalloc({})", n)
            }
        }
    }

    fn emit_program(&mut self) -> String {
        self.writeln("// Generated by QGo Ahead-Of-Time (AOT) Rust Backend");
        self.writeln("#![allow(unused_variables, unused_mut, dead_code, non_snake_case, non_camel_case_types, unreachable_code, clippy::all)]");
        self.writeln("");
        self.emit_runtime_prelude();
        self.emit_concurrency_prelude();
        if ast_uses_net(self.ast) {
            self.out.push_str(crate::aot_net_rt::AOT_NET_RUNTIME_SRC);
        }
        if ast_uses_sys(self.ast) {
            self.out.push_str(crate::aot_sys_rt::AOT_SYS_RUNTIME_SRC);
        }
        self.writeln("");

        // Emit constants
        for item in &self.ast.items {
            if let TopLevelDecl::Const(c) = item {
                match &c.value {
                    Expr::IntLit(n, _) => {
                        self.writeln(&format!("pub const {}: i64 = {}i64;", c.name, n));
                    }
                    Expr::FloatLit(f, _) => {
                        let fv = if f.contains('.') {
                            f.clone()
                        } else {
                            format!("{}.0", f)
                        };
                        self.writeln(&format!("pub const {}: f64 = {};", c.name, fv));
                    }
                    Expr::BoolLit(b, _) => {
                        self.writeln(&format!("pub const {}: bool = {};", c.name, b));
                    }
                    Expr::StringLit(s, _) => {
                        self.writeln(&format!("pub const {}: &str = {:?};", c.name, s));
                    }
                    _ => {}
                }
            }
        }
        self.writeln("");

        // Emit structs
        for item in &self.ast.items {
            if let TopLevelDecl::Struct(s) = item {
                self.writeln("#[derive(Debug, Clone, Default, PartialEq)]");
                self.writeln(&format!("pub struct {} {{", s.name));
                self.indent += 1;
                for f in &s.fields {
                    self.writeln(&format!("pub {}: {},", f.name, self.rust_type(&f.ty)));
                }
                self.indent -= 1;
                self.writeln("}");
                self.writeln("");
            }
        }

        // Emit functions
        let mut has_main = false;
        let mut test_funcs = Vec::new();
        for item in &self.ast.items {
            if let TopLevelDecl::Func(f) = item {
                if f.name == "main" {
                    has_main = true;
                } else if f.name.starts_with("Test") && f.params.is_empty() {
                    test_funcs.push(f.name.clone());
                }
                self.emit_func(f);
                self.writeln("");
            }
        }

        // Emit Rust `fn main()` entrypoint
        self.writeln("fn main() {");
        self.indent += 1;
        if has_main {
            self.writeln("qgo_fn_main();");
        } else {
            for tname in &test_funcs {
                self.writeln(&format!("qgo_fn_{}();", tname));
            }
        }
        self.indent -= 1;
        self.writeln("}");

        self.out.clone()
    }

    fn emit_runtime_prelude(&mut self) {
        self.out.push_str(
            r#"use std::cell::RefCell;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct QRegHandle {
    pub qubits: Vec<usize>,
}

impl QRegHandle {
    pub fn index(&self, i: i64) -> QRegHandle {
        let idx = (i.max(0) as usize).min(self.qubits.len().saturating_sub(1));
        QRegHandle {
            qubits: vec![self.qubits[idx]],
        }
    }
    pub fn slice(&self, s: Option<i64>, e: Option<i64>) -> QRegHandle {
        let len = self.qubits.len();
        let start = s.map(|v| v.max(0) as usize).unwrap_or(0).min(len);
        let end = e.map(|v| v.max(0) as usize).unwrap_or(len).min(len).max(start);
        QRegHandle {
            qubits: self.qubits[start..end].to_vec(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GcColor { White, Gray, Black }

#[derive(Debug, Clone)]
pub struct GcArenaObj {
    pub color: GcColor,
    pub bytes: usize,
    pub children: Vec<usize>,
}

pub struct QgoNativeGc {
    pub arena: Vec<Option<GcArenaObj>>,
    pub free_slots: Vec<usize>,
    pub frame_roots: Vec<Vec<usize>>,
    pub live_objects: usize,
    pub live_bytes: usize,
    pub total_swept: usize,
}

impl QgoNativeGc {
    pub fn new() -> Self {
        Self {
            arena: Vec::new(),
            free_slots: Vec::new(),
            frame_roots: vec![Vec::new()],
            live_objects: 0,
            live_bytes: 0,
            total_swept: 0,
        }
    }
    pub fn alloc(&mut self, bytes: usize) -> usize {
        let obj = GcArenaObj { color: GcColor::White, bytes: bytes.max(24), children: Vec::new() };
        let id = if let Some(slot) = self.free_slots.pop() {
            self.arena[slot] = Some(obj);
            slot
        } else {
            let idx = self.arena.len();
            self.arena.push(Some(obj));
            idx
        };
        self.live_objects += 1;
        self.live_bytes += bytes.max(24);
        if let Some(frame) = self.frame_roots.last_mut() {
            frame.push(id);
        }
        id
    }
    pub fn collect(&mut self) -> usize {
        for slot in &mut self.arena {
            if let Some(o) = slot { o.color = GcColor::White; }
        }
        let mut gray = Vec::new();
        for frame in &self.frame_roots {
            for &id in frame {
                if let Some(Some(o)) = self.arena.get_mut(id) {
                    if o.color == GcColor::White {
                        o.color = GcColor::Gray;
                        gray.push(id);
                    }
                }
            }
        }
        while let Some(curr) = gray.pop() {
            let children = if let Some(Some(o)) = self.arena.get_mut(curr) {
                o.color = GcColor::Black;
                o.children.clone()
            } else {
                Vec::new()
            };
            for c in children {
                if let Some(Some(co)) = self.arena.get_mut(c) {
                    if co.color == GcColor::White {
                        co.color = GcColor::Gray;
                        gray.push(c);
                    }
                }
            }
        }
        let mut swept = 0usize;
        for idx in 0..self.arena.len() {
            let dead = matches!(self.arena[idx], Some(GcArenaObj { color: GcColor::White, .. }));
            if dead {
                if let Some(o) = self.arena[idx].take() {
                    swept += 1;
                    self.live_objects = self.live_objects.saturating_sub(1);
                    self.live_bytes = self.live_bytes.saturating_sub(o.bytes);
                    self.free_slots.push(idx);
                }
            }
        }
        self.total_swept += swept;
        swept
    }
}

pub struct GcFrameGuard;
impl GcFrameGuard {
    pub fn enter() -> Self {
        QGO_NATIVE_GC.with(|gc| gc.borrow_mut().frame_roots.push(Vec::new()));
        GcFrameGuard
    }
}
impl Drop for GcFrameGuard {
    fn drop(&mut self) {
        QGO_NATIVE_GC.with(|gc| {
            let mut g = gc.borrow_mut();
            if g.frame_roots.len() > 1 {
                g.frame_roots.pop();
            }
        });
    }
}

thread_local! {
    static QSIM_NUM_QUBITS: RefCell<usize> = const { RefCell::new(0) };
    static QSIM_FREE_POOL: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    static QSIM_RECYCLED_COUNT: RefCell<usize> = const { RefCell::new(0) };
    static QSIM_STATE: RefCell<Vec<(f64, f64)>> = RefCell::new(vec![(1.0, 0.0)]);
    static QGO_NATIVE_GC: RefCell<QgoNativeGc> = RefCell::new(QgoNativeGc::new());
}

pub fn rt_qalloc(width: usize) -> QRegHandle {
    let w = width.max(1);
    let mut qubits = Vec::with_capacity(w);
    for _ in 0..w {
        let reused = QSIM_FREE_POOL.with(|pool| {
            let mut p = pool.borrow_mut();
            if !p.is_empty() {
                Some(p.remove(0))
            } else {
                None
            }
        });
        if let Some(q_idx) = reused {
            QSIM_RECYCLED_COUNT.with(|rc| *rc.borrow_mut() += 1);
            qubits.push(q_idx);
        } else {
            let q_idx = QSIM_NUM_QUBITS.with(|nq| {
                let old = *nq.borrow();
                let new_n = old + 1;
                *nq.borrow_mut() = new_n;
                QSIM_STATE.with(|st| {
                    let mut s = st.borrow_mut();
                    s.resize(1usize << new_n, (0.0, 0.0));
                });
                old
            });
            qubits.push(q_idx);
        }
    }
    QRegHandle { qubits }
}

pub fn rt_qfree(q: &QRegHandle) {
    QSIM_FREE_POOL.with(|pool| {
        let mut p = pool.borrow_mut();
        for &idx in &q.qubits {
            if !p.contains(&idx) {
                p.push(idx);
                p.sort_unstable();
            }
        }
    });
}

pub fn rt_qpool_recycled_count() -> i64 {
    QSIM_RECYCLED_COUNT.with(|rc| *rc.borrow() as i64)
}

pub fn rt_qpool_peak_qubits() -> i64 {
    QSIM_NUM_QUBITS.with(|nq| *nq.borrow() as i64)
}

pub fn rt_gc_track_alloc(bytes: usize) {
    QGO_NATIVE_GC.with(|gc| {
        gc.borrow_mut().alloc(bytes);
    });
}

pub fn rt_gc_collect() -> i64 {
    QGO_NATIVE_GC.with(|gc| gc.borrow_mut().collect() as i64)
}

pub fn rt_gc_live_objects() -> i64 {
    QGO_NATIVE_GC.with(|gc| gc.borrow().live_objects as i64)
}

pub fn rt_gc_total_swept() -> i64 {
    QGO_NATIVE_GC.with(|gc| gc.borrow().total_swept as i64)
}

pub fn rt_gc_live_bytes() -> i64 {
    QGO_NATIVE_GC.with(|gc| gc.borrow().live_bytes as i64)
}

pub fn rt_gate_1q(kind: &str, theta: f64, ctrls: &[QRegHandle], target: &QRegHandle) {
    let mut ctrl_mask = 0usize;
    for c in ctrls {
        for &q_idx in &c.qubits {
            ctrl_mask |= 1usize << q_idx;
        }
    }
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    let (u00, u01, u10, u11) = match kind {
        "X" => ((0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)),
        "Y" => ((0.0, 0.0), (0.0, -1.0), (0.0, 1.0), (0.0, 0.0)),
        "Z" => ((1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-1.0, 0.0)),
        "H" => ((s2, 0.0), (s2, 0.0), (s2, 0.0), (-s2, 0.0)),
        "S" => ((1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 1.0)),
        "Sdg" => ((1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, -1.0)),
        "T" => {
            let p = std::f64::consts::FRAC_PI_4;
            ((1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (p.cos(), p.sin()))
        }
        "Tdg" => {
            let p = -std::f64::consts::FRAC_PI_4;
            ((1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (p.cos(), p.sin()))
        }
        "Rx" => {
            let c = (theta / 2.0).cos();
            let s = (theta / 2.0).sin();
            ((c, 0.0), (0.0, -s), (0.0, -s), (c, 0.0))
        }
        "Ry" => {
            let c = (theta / 2.0).cos();
            let s = (theta / 2.0).sin();
            ((c, 0.0), (-s, 0.0), (s, 0.0), (c, 0.0))
        }
        "Rz" => {
            let p = theta / 2.0;
            ((p.cos(), -p.sin()), (0.0, 0.0), (0.0, 0.0), (p.cos(), p.sin()))
        }
        "P" | "Phase" => ((1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (theta.cos(), theta.sin())),
        _ => return,
    };
    let cmul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let cadd = |a: (f64, f64), b: (f64, f64)| (a.0 + b.0, a.1 + b.1);
    QSIM_STATE.with(|st| {
        let mut state = st.borrow_mut();
        let dim = state.len();
        for &q_idx in &target.qubits {
            let t_bit = 1usize << q_idx;
            for i0 in 0..dim {
                if (i0 & t_bit) == 0 && (i0 & ctrl_mask) == ctrl_mask {
                    let i1 = i0 | t_bit;
                    let a0 = state[i0];
                    let a1 = state[i1];
                    state[i0] = cadd(cmul(u00, a0), cmul(u01, a1));
                    state[i1] = cadd(cmul(u10, a0), cmul(u11, a1));
                }
            }
        }
    });
}

pub fn rt_swap(ctrls: &[QRegHandle], a: &QRegHandle, b: &QRegHandle) {
    let mut ctrl_mask = 0usize;
    for c in ctrls {
        for &q_idx in &c.qubits {
            ctrl_mask |= 1usize << q_idx;
        }
    }
    QSIM_STATE.with(|st| {
        let mut state = st.borrow_mut();
        let dim = state.len();
        let w = a.qubits.len().min(b.qubits.len());
        for bit in 0..w {
            let t0 = a.qubits[bit];
            let t1 = b.qubits[bit];
            for basis in 0..dim {
                if (basis & ctrl_mask) == ctrl_mask {
                    let b0 = (basis >> t0) & 1;
                    let b1 = (basis >> t1) & 1;
                    if b0 == 0 && b1 == 1 {
                        let partner = (basis | (1 << t0)) & !(1 << t1);
                        state.swap(basis, partner);
                    }
                }
            }
        }
    });
}

pub fn rt_prob_zero(q: &QRegHandle) -> f64 {
    let q_idx = q.qubits.first().copied().unwrap_or(0);
    let mask = 1usize << q_idx;
    QSIM_STATE.with(|st| {
        let state = st.borrow();
        let mut p0 = 0.0;
        for (basis, &(re, im)) in state.iter().enumerate() {
            if (basis & mask) == 0 {
                p0 += re * re + im * im;
            }
        }
        p0
    })
}

pub fn rt_prob_basis(q: &QRegHandle, expected: i64) -> f64 {
    let exp = expected.max(0) as usize;
    let mut mask = 0usize;
    let mut target_bits = 0usize;
    for (b, &q_idx) in q.qubits.iter().enumerate() {
        mask |= 1usize << q_idx;
        if ((exp >> b) & 1) == 1 {
            target_bits |= 1usize << q_idx;
        }
    }
    QSIM_STATE.with(|st| {
        let state = st.borrow();
        let mut p = 0.0;
        for (basis, &(re, im)) in state.iter().enumerate() {
            if (basis & mask) == target_bits {
                p += re * re + im * im;
            }
        }
        p
    })
}

pub fn rt_peek_uint(q: &QRegHandle) -> i64 {
    QSIM_STATE.with(|st| {
        let state = st.borrow();
        let mut best_idx = 0usize;
        let mut best_p = -1.0f64;
        for (idx, &(re, im)) in state.iter().enumerate() {
            let p = re * re + im * im;
            if p > best_p {
                best_p = p;
                best_idx = idx;
            }
        }
        let mut val = 0i64;
        for (b, &q_idx) in q.qubits.iter().enumerate() {
            if ((best_idx >> q_idx) & 1) == 1 {
                val |= 1i64 << b;
            }
        }
        val
    })
}

pub fn rt_measure(q: &QRegHandle) -> i64 {
    let mut acc = 0i64;
    for (b, &q_idx) in q.qubits.iter().enumerate() {
        let sub = QRegHandle { qubits: vec![q_idx] };
        let p0 = rt_prob_zero(&sub);
        let outcome = if p0 >= 0.5 { 0u8 } else { 1u8 };
        let mask = 1usize << q_idx;
        let norm = if outcome == 0 { p0.sqrt() } else { (1.0 - p0).sqrt() };
        QSIM_STATE.with(|st| {
            let mut state = st.borrow_mut();
            for (basis, amp) in state.iter_mut().enumerate() {
                let bit = ((basis & mask) != 0) as u8;
                if bit != outcome {
                    *amp = (0.0, 0.0);
                } else if norm > 1e-15 {
                    amp.0 /= norm;
                    amp.1 /= norm;
                }
            }
        });
        if outcome != 0 {
            acc |= 1i64 << b;
        }
    }
    acc
}

pub fn rt_reset(q: &QRegHandle) {
    for &q_idx in &q.qubits {
        let sub = QRegHandle { qubits: vec![q_idx] };
        let m = rt_measure(&sub);
        if m != 0 {
            rt_gate_1q("X", 0.0, &[], &sub);
        }
    }
}

pub trait QGoLen {
    fn qgo_len(&self) -> i64;
}
impl QGoLen for QRegHandle {
    fn qgo_len(&self) -> i64 { self.qubits.len() as i64 }
}
impl QGoLen for String {
    fn qgo_len(&self) -> i64 { self.len() as i64 }
}
impl QGoLen for str {
    fn qgo_len(&self) -> i64 { self.len() as i64 }
}
impl<T> QGoLen for Vec<T> {
    fn qgo_len(&self) -> i64 { self.len() as i64 }
}
impl<T> QGoLen for [T] {
    fn qgo_len(&self) -> i64 { self.len() as i64 }
}
pub fn qgo_len<T: QGoLen + ?Sized>(v: &T) -> i64 { v.qgo_len() }
pub fn qgo_str_len(s: &str) -> i64 { s.len() as i64 }
pub fn qgo_int_to_str(n: i64) -> String { n.to_string() }
pub fn qgo_float_to_str(f: f64) -> String { format!("{:.8}", f) }
pub fn qgo_str_to_int(s: &str) -> i64 { s.trim().parse::<i64>().unwrap_or(0) }
pub fn qgo_char_at(s: &str, i: i64) -> String {
    let idx = i.max(0) as usize;
    s.as_bytes().get(idx).map(|&b| (b as char).to_string()).unwrap_or_default()
}
pub fn qgo_byte_at(s: &str, i: i64) -> i64 {
    let idx = i.max(0) as usize;
    s.as_bytes().get(idx).copied().unwrap_or(0) as i64
}
pub fn qgo_from_byte(b: i64) -> String {
    ((b.clamp(0, 255) as u8) as char).to_string()
}
pub fn qgo_ord(s: &str) -> i64 {
    s.as_bytes().first().copied().unwrap_or(0) as i64
}
pub fn qgo_substr(s: &str, start: i64, end: i64) -> String {
    let st = (start.max(0) as usize).min(s.len());
    let en = (end.max(0) as usize).min(s.len()).max(st);
    s[st..en].to_owned()
}
pub fn qgo_contains(s: &str, sub: &str) -> bool { s.contains(sub) }
pub fn qgo_starts_with(s: &str, pfx: &str) -> bool { s.starts_with(pfx) }
pub fn qgo_ends_with(s: &str, sfx: &str) -> bool { s.ends_with(sfx) }
pub fn qgo_trim(s: &str) -> String { s.trim().to_owned() }
pub fn qgo_split(s: &str, sep: &str) -> Vec<String> {
    if sep.is_empty() {
        s.chars().map(|c| c.to_string()).collect()
    } else {
        s.split(sep).map(|p| p.to_owned()).collect()
    }
}
pub fn qgo_join(parts: &[String], sep: &str) -> String { parts.join(sep) }
pub fn qgo_replace(s: &str, from: &str, to: &str) -> String { s.replace(from, to) }
pub fn qgo_read_file(path: &str) -> String { std::fs::read_to_string(path).unwrap_or_default() }
pub fn qgo_write_file(path: &str, content: &str) -> bool { std::fs::write(path, content).is_ok() }
pub fn qgo_args() -> Vec<String> { std::env::args().skip(1).collect() }
pub fn qgo_assert(cond: bool, msg: &str) {
    if !cond {
        panic!("AssertionFailed: {}", msg);
    }
}
"#,
        );
    }

    fn emit_concurrency_prelude(&mut self) {
        self.out.push_str(
            r#"
#[derive(Clone)]
pub struct QgoChan<T> {
    inner: std::sync::Arc<(std::sync::Mutex<(std::collections::VecDeque<T>, bool)>, std::sync::Condvar)>,
    cap: usize,
}
impl<T: Default + Clone> QgoChan<T> {
    pub fn new(cap: usize) -> Self {
        Self {
            inner: std::sync::Arc::new((
                std::sync::Mutex::new((std::collections::VecDeque::new(), false)),
                std::sync::Condvar::new(),
            )),
            cap: cap.max(1),
        }
    }
    pub fn send(&self, val: T) {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        while !st.1 && st.0.len() >= self.cap {
            st = cvar.wait(st).unwrap();
        }
        if !st.1 {
            st.0.push_back(val);
            cvar.notify_all();
        }
    }
    pub fn try_send(&self, val: T) -> bool {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        if st.1 || st.0.len() >= self.cap {
            return false;
        }
        st.0.push_back(val);
        cvar.notify_all();
        true
    }
    pub fn recv(&self) -> T {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        while st.0.is_empty() && !st.1 {
            st = cvar.wait(st).unwrap();
        }
        let v = st.0.pop_front().unwrap_or_default();
        cvar.notify_all();
        v
    }
    pub fn try_recv(&self) -> Option<T> {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        if let Some(v) = st.0.pop_front() {
            cvar.notify_all();
            return Some(v);
        }
        if st.1 {
            return Some(T::default());
        }
        None
    }
    pub fn close(&self) {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        st.1 = true;
        cvar.notify_all();
    }
}
"#,
        );
    }

    fn emit_func(&mut self, f: &FuncDecl) {
        let mut params = Vec::new();
        let mut var_types: HashMap<String, TypeExpr> = HashMap::new();
        for p in &f.params {
            var_types.insert(p.name.clone(), p.ty.clone());
            params.push(format!("mut {}: {}", p.name, self.rust_type(&p.ty)));
        }
        let ret = match &f.ret_ty {
            Some(rt) => format!(" -> {}", self.rust_type(rt)),
            None => String::new(),
        };
        self.writeln(&format!(
            "pub fn qgo_fn_{}({}){} {{",
            f.name,
            params.join(", "),
            ret
        ));
        self.indent += 1;
        self.writeln("let _gc_frame_guard = GcFrameGuard::enter();");
        self.emit_block(&f.body, &mut var_types, &[]);
        self.indent -= 1;
        self.writeln("}");
    }

    fn emit_block(
        &mut self,
        block: &Block,
        var_types: &mut HashMap<String, TypeExpr>,
        ctrls: &[String],
    ) {
        let stmts = &block.stmts;
        let mut idx = 0;
        while idx < stmts.len() {
            if let Stmt::DeferAdj { call, target, .. } = &stmts[idx] {
                let action_end = if let Some(tname) = target {
                    stmts[idx + 1..]
                        .iter()
                        .rposition(|s| stmt_touches_var(s, tname))
                        .map(|rel| idx + 1 + rel + 1)
                        .unwrap_or(stmts.len())
                } else {
                    stmts.len()
                };
                let sub_block = Block {
                    stmts: stmts[idx + 1..action_end].to_vec(),
                    span: block.span,
                };
                self.emit_block(&sub_block, var_types, ctrls);
                // Emit inverse of `call`
                let adj_stmt = Stmt::QuantumMod {
                    kind: ModKind::Adj,
                    body: Box::new(Stmt::Expr {
                        expr: call.clone(),
                        span: call.span(),
                    }),
                    span: call.span(),
                };
                self.emit_stmt(&adj_stmt, var_types, &[]);
                if let Some(tname) = target {
                    self.writeln(&format!("rt_qfree(&{});", tname));
                }
                idx = action_end;
                continue;
            }
            self.emit_stmt(&stmts[idx], var_types, ctrls);
            idx += 1;
        }
    }

    fn infer_expr_type(&self, expr: &Expr, var_types: &HashMap<String, TypeExpr>) -> TypeExpr {
        match expr {
            Expr::Ident(name, _) => var_types
                .get(name)
                .cloned()
                .unwrap_or(TypeExpr::Int),
            Expr::IntLit(_, _) => TypeExpr::Int,
            Expr::FloatLit(_, _) => TypeExpr::Float64,
            Expr::BoolLit(_, _) => TypeExpr::Bool,
            Expr::StringLit(_, _) => TypeExpr::StringTy,
            Expr::NilLit(_) => TypeExpr::Int,
            Expr::MapLit { key_ty, val_ty, .. } => {
                TypeExpr::Map(Box::new(key_ty.clone()), Box::new(val_ty.clone()))
            }
            Expr::TupleLit { elems, .. } => TypeExpr::Tuple(
                elems.iter().map(|e| self.infer_expr_type(e, var_types)).collect(),
            ),
            Expr::FuncLit { params, purity, ret_ty, .. } => TypeExpr::Func {
                params: params.iter().map(|p| p.ty.clone()).collect(),
                purity: *purity,
                ret_ty: ret_ty.clone().map(Box::new),
            },
            Expr::GenericCall { callee, .. } => self
                .func_sigs
                .get(callee)
                .and_then(|f| f.ret_ty.clone())
                .unwrap_or(TypeExpr::Int),
            Expr::MethodCall { receiver, method, .. } => {
                if let TypeExpr::Named(sname) = self.infer_expr_type(receiver, var_types) {
                    let mangled = format!("{}__{}", sname, method);
                    if let Some(f) = self.func_sigs.get(&mangled) {
                        return f.ret_ty.clone().unwrap_or(TypeExpr::Int);
                    }
                }
                self.func_sigs
                    .get(method)
                    .and_then(|f| f.ret_ty.clone())
                    .unwrap_or(TypeExpr::Int)
            }
            Expr::ChanRecv { chan, .. } => match self.infer_expr_type(chan, var_types) {
                TypeExpr::Chan(inner) => *inner,
                _ => TypeExpr::Int,
            },
            Expr::MakeChan { elem_ty, .. } => TypeExpr::Chan(Box::new(elem_ty.clone())),
            Expr::StructLit { name, .. } => TypeExpr::Named(name.clone()),
            Expr::SliceLit { elem_ty, .. } => TypeExpr::Slice(Box::new(elem_ty.clone())),
            Expr::QAlloc {
                size, ty_override, ..
            } => {
                if let Some(t) = ty_override {
                    t.clone()
                } else if let Some(c) = size {
                    TypeExpr::QReg(c.clone())
                } else {
                    TypeExpr::Qubit
                }
            }
            Expr::Measure { .. } => TypeExpr::Int,
            Expr::Index { base, .. } => match self.infer_expr_type(base, var_types) {
                TypeExpr::Slice(inner) | TypeExpr::Array(_, inner) => *inner,
                TypeExpr::Map(_, val) => *val,
                TypeExpr::QReg(_) | TypeExpr::QInt(_) | TypeExpr::QFixed(_, _) => TypeExpr::Qubit,
                _ => TypeExpr::Int,
            },
            Expr::Slice { base, .. } => self.infer_expr_type(base, var_types),
            Expr::FieldAccess { base, field, .. } => {
                if let TypeExpr::Named(sname) = self.infer_expr_type(base, var_types) {
                    if let Some(fields) = self.struct_fields.get(&sname) {
                        for (fname, fty) in fields {
                            if fname == field {
                                return fty.clone();
                            }
                        }
                    }
                }
                TypeExpr::Int
            }
            Expr::Unary { op, expr: inner, .. } => match op {
                UnOp::Not => TypeExpr::Bool,
                UnOp::Neg | UnOp::BitNot => self.infer_expr_type(inner, var_types),
            },
            Expr::Binary { op, lhs, rhs, .. } => match op {
                BinOp::Eq
                | BinOp::NotEq
                | BinOp::Lt
                | BinOp::LtEq
                | BinOp::Gt
                | BinOp::GtEq
                | BinOp::And
                | BinOp::Or => TypeExpr::Bool,
                _ => {
                    let lt = self.infer_expr_type(lhs, var_types);
                    if matches!(lt, TypeExpr::StringTy | TypeExpr::Float64) {
                        lt
                    } else {
                        self.infer_expr_type(rhs, var_types)
                    }
                }
            },
            Expr::QuantumMod { expr: inner, .. } => self.infer_expr_type(inner, var_types),
            Expr::Call { callee, args, .. } => match callee.as_str() {
                "len"
                | "str_to_int"
                | "byte_at"
                | "ord"
                | "peek_uint"
                | "gc_collect"
                | "gc_live_objects"
                | "gc_total_swept"
                | "gc_live_bytes"
                | "qpool_recycled_count"
                | "qpool_peak_qubits"
                | "net_dial"
                | "net_dial_tls"
                | "net_listen"
                | "net_listen_tls"
                | "net_accept"
                | "net_write"
                | "time_now_ms"
                | "time_now_ns"
                | "str_index_of" => TypeExpr::Int,
                "prob_zero" | "prob_basis" => TypeExpr::Float64,
                "int_to_str" | "float_to_str" | "char_at" | "from_byte" | "substr" | "trim"
                | "join" | "replace" | "format" | "read_file"
                | "net_local_addr" | "net_read" | "net_read_all" | "net_last_error"
                | "os_getenv" | "os_cwd" | "crypto_sha256" | "crypto_hmac_sha256"
                | "crypto_base64_encode" | "crypto_base64_decode" | "crypto_random_hex"
                | "str_to_lower" | "str_to_upper" | "recover" => TypeExpr::StringTy,
                "contains" | "starts_with" | "ends_with" | "write_file" | "net_close"
                | "os_setenv" | "os_mkdir_all" | "os_remove" | "os_file_exists" => TypeExpr::Bool,
                "split" | "args" | "http_request_raw" | "os_read_dir" | "os_exec" => {
                    TypeExpr::Slice(Box::new(TypeExpr::StringTy))
                }
                "append" => args
                    .first()
                    .map(|a| self.infer_expr_type(a, var_types))
                    .unwrap_or_else(|| TypeExpr::Slice(Box::new(TypeExpr::Int))),
                _ => {
                    if let Some(TypeExpr::Func { ret_ty, .. }) = var_types.get(callee) {
                        ret_ty.as_deref().cloned().unwrap_or(TypeExpr::Int)
                    } else {
                        self.func_sigs
                            .get(callee)
                            .and_then(|f| f.ret_ty.clone())
                            .unwrap_or(TypeExpr::Int)
                    }
                }
            },
        }
    }

    fn emit_stmt(
        &mut self,
        stmt: &Stmt,
        var_types: &mut HashMap<String, TypeExpr>,
        ctrls: &[String],
    ) {
        match stmt {
            Stmt::Decl { name, ty, init, .. } => {
                let inferred = ty
                    .clone()
                    .unwrap_or_else(|| self.infer_expr_type(init, var_types));
                var_types.insert(name.clone(), inferred);
                let rhs = self.emit_expr(init, var_types, ctrls, false);
                self.writeln(&format!("let mut {} = {};", name, rhs));
            }
            Stmt::Assign { target, value, .. } => {
                if let Expr::Index { base, index, .. } = target {
                    if matches!(self.infer_expr_type(base, var_types), TypeExpr::Map(_, _)) {
                        let b = self.emit_lvalue(base, var_types);
                        let k = self.emit_expr(index, var_types, ctrls, false);
                        let v = self.emit_expr(value, var_types, ctrls, false);
                        self.writeln(&format!("{}.insert({}, {});", b, k, v));
                        return;
                    }
                }
                let lhs = self.emit_lvalue(target, var_types);
                let rhs = self.emit_expr(value, var_types, ctrls, false);
                self.writeln(&format!("{} = {};", lhs, rhs));
            }
            Stmt::MultiDecl { names, init, .. } => {
                let rhs = self.emit_expr(init, var_types, ctrls, false);
                let pats: Vec<String> = names.iter().map(|n| if n == "_" { "_".to_owned() } else { format!("mut {}", n) }).collect();
                self.writeln(&format!("let ({}) = {};", pats.join(", "), rhs));
            }
            Stmt::MultiAssign { targets, value, .. } => {
                let rhs = self.emit_expr(value, var_types, ctrls, false);
                let lhs: Vec<String> = targets.iter().map(|t| self.emit_lvalue(t, var_types)).collect();
                self.writeln(&format!("({}) = {};", lhs.join(", "), rhs));
            }
            Stmt::DeferAdj { .. } => {}
            Stmt::DeferCall { call, .. } => {
                let s = self.emit_expr(call, var_types, ctrls, false);
                self.writeln(&format!("/* defer */ {};", s));
            }
            Stmt::Go { call, .. } => {
                if let Expr::Call { callee, args, .. } = call {
                    let mut arg_names = Vec::new();
                    for (idx, a) in args.iter().enumerate() {
                        let an = format!("__go_arg_{}", idx);
                        let av = self.emit_expr(a, var_types, ctrls, false);
                        self.writeln(&format!("let {} = {};", an, av));
                        arg_names.push(an);
                    }
                    let call_str = if matches!(var_types.get(callee), Some(TypeExpr::Func { .. })) {
                        self.writeln(&format!("let __go_fn = {}.clone();", callee));
                        format!("(__go_fn)({})", arg_names.join(", "))
                    } else {
                        format!("qgo_fn_{}({})", callee, arg_names.join(", "))
                    };
                    self.writeln(&format!("std::thread::spawn(move || {{ {}; }});", call_str));
                } else {
                    let s = self.emit_expr(call, var_types, ctrls, false);
                    self.writeln(&format!("std::thread::spawn(move || {{ {}; }});", s));
                }
            }
            Stmt::ChanSend { chan, value, .. } => {
                let c = self.emit_expr(chan, var_types, ctrls, false);
                let v = self.emit_expr(value, var_types, ctrls, false);
                self.writeln(&format!("{}.send({});", c, v));
            }
            Stmt::Select {
                cases,
                default_block,
                ..
            } => {
                self.writeln("loop {");
                self.indent += 1;
                for c in cases {
                    match &c.kind {
                        qgo_syntax::SelectCaseKind::Recv { var, chan } => {
                            let c_str = self.emit_expr(chan, var_types, ctrls, false);
                            let pat = var.as_deref().unwrap_or("_");
                            let pat_mut = if pat == "_" { "_".to_owned() } else { format!("mut {}", pat) };
                            self.writeln(&format!("if let Some({}) = {}.try_recv() {{", pat_mut, c_str));
                            self.indent += 1;
                            let mut cv = var_types.clone();
                            if let Some(vn) = var {
                                if vn != "_" {
                                    let elem_ty = match self.infer_expr_type(chan, var_types) {
                                        TypeExpr::Chan(inner) => *inner,
                                        _ => TypeExpr::Int,
                                    };
                                    cv.insert(vn.clone(), elem_ty);
                                }
                            }
                            for s in &c.body {
                                self.emit_stmt(s, &mut cv, ctrls);
                            }
                            self.writeln("break;");
                            self.indent -= 1;
                            self.writeln("}");
                        }
                        qgo_syntax::SelectCaseKind::Send { chan, value } => {
                            let c_str = self.emit_expr(chan, var_types, ctrls, false);
                            let v_str = self.emit_expr(value, var_types, ctrls, false);
                            self.writeln(&format!("if {}.try_send({}) {{", c_str, v_str));
                            self.indent += 1;
                            let mut cv = var_types.clone();
                            for s in &c.body {
                                self.emit_stmt(s, &mut cv, ctrls);
                            }
                            self.writeln("break;");
                            self.indent -= 1;
                            self.writeln("}");
                        }
                    }
                }
                if let Some(def) = default_block {
                    let mut dv = var_types.clone();
                    for s in def {
                        self.emit_stmt(s, &mut dv, ctrls);
                    }
                    self.writeln("break;");
                } else {
                    self.writeln("std::thread::sleep(std::time::Duration::from_millis(1));");
                }
                self.indent -= 1;
                self.writeln("}");
            }
            Stmt::Switch {
                tag,
                cases,
                default_block,
                ..
            } => {
                let tag_s = tag.as_ref().map(|t| self.emit_expr(t, var_types, ctrls, false));
                let mut first = true;
                for c in cases {
                    let conds: Vec<String> = c
                        .values
                        .iter()
                        .map(|v| {
                            let vs = self.emit_expr(v, var_types, ctrls, false);
                            if let Some(ref ts) = tag_s {
                                format!("({}) == ({})", ts, vs)
                            } else {
                                vs
                            }
                        })
                        .collect();
                    let kw = if first { "if" } else { "} else if" };
                    first = false;
                    self.writeln(&format!("{} {} {{", kw, conds.join(" || ")));
                    self.indent += 1;
                    let mut cv = var_types.clone();
                    for s in &c.body {
                        self.emit_stmt(s, &mut cv, ctrls);
                    }
                    self.indent -= 1;
                }
                if let Some(def) = default_block {
                    if !first {
                        self.writeln("} else {");
                    } else {
                        self.writeln("{");
                    }
                    self.indent += 1;
                    let mut dv = var_types.clone();
                    for s in def {
                        self.emit_stmt(s, &mut dv, ctrls);
                    }
                    self.indent -= 1;
                }
                if !first || default_block.is_some() {
                    self.writeln("}");
                }
            }
            Stmt::ForRange {
                key,
                val,
                iter,
                body,
                ..
            } => {
                let iter_ty = self.infer_expr_type(iter, var_types);
                let iter_s = self.emit_expr(iter, var_types, ctrls, false);
                let vpat = val.as_deref().unwrap_or("_");
                if let TypeExpr::Map(kt, vt) = iter_ty {
                    self.writeln(&format!(
                        "for ({}, {}) in ({}).clone() {{",
                        key, vpat, iter_s
                    ));
                    self.indent += 1;
                    let mut lv = var_types.clone();
                    if key != "_" {
                        lv.insert(key.clone(), *kt);
                    }
                    if let Some(vn) = val {
                        if vn != "_" {
                            lv.insert(vn.clone(), *vt);
                        }
                    }
                    self.emit_block(body, &mut lv, ctrls);
                    self.indent -= 1;
                    self.writeln("}");
                    return;
                }
                self.writeln(&format!(
                    "for ({}, {}) in ({}).iter().cloned().enumerate() {{",
                    key, vpat, iter_s
                ));
                self.indent += 1;
                let mut lv = var_types.clone();
                if key != "_" {
                    self.writeln(&format!("let {} = {} as i64;", key, key));
                    lv.insert(key.clone(), TypeExpr::Int);
                }
                self.emit_block(body, &mut lv, ctrls);
                self.indent -= 1;
                self.writeln("}");
            }
            Stmt::QuantumMod { kind, body, .. } => match kind {
                ModKind::Adj => {
                    self.emit_adj_stmt(body, var_types, ctrls);
                }
                ModKind::Ctrl(cs) => {
                    let mut new_ctrls = ctrls.to_vec();
                    for ce in cs {
                        new_ctrls.push(self.emit_expr(ce, var_types, &[], false));
                    }
                    self.emit_stmt(body, var_types, &new_ctrls);
                }
            },
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                let c_str = self.emit_expr(cond, var_types, ctrls, false);
                self.writeln(&format!("if {} {{", c_str));
                self.indent += 1;
                let mut then_vars = var_types.clone();
                self.emit_block(then_block, &mut then_vars, ctrls);
                self.indent -= 1;
                if let Some(eb) = else_block {
                    self.writeln("} else {");
                    self.indent += 1;
                    let mut else_vars = var_types.clone();
                    self.emit_block(eb, &mut else_vars, ctrls);
                    self.indent -= 1;
                }
                self.writeln("}");
            }
            Stmt::For {
                init,
                cond,
                post,
                body,
                ..
            } => {
                self.writeln("{");
                self.indent += 1;
                let mut loop_vars = var_types.clone();
                if let Some(init_s) = init {
                    self.emit_stmt(init_s, &mut loop_vars, ctrls);
                }
                let cond_str = cond
                    .as_ref()
                    .map(|c| self.emit_expr(c, &loop_vars, ctrls, false))
                    .unwrap_or_else(|| "true".to_owned());
                self.writeln(&format!("while {} {{", cond_str));
                self.indent += 1;
                // If body contains `continue` and `post` is present, emit `post` before `continue`
                self.emit_loop_body_with_post(&body.stmts, post.as_deref(), &mut loop_vars, ctrls);
                if let Some(post_s) = post {
                    self.emit_stmt(post_s, &mut loop_vars, ctrls);
                }
                self.indent -= 1;
                self.writeln("}");
                self.indent -= 1;
                self.writeln("}");
            }
            Stmt::Return { value, .. } => {
                if let Some(v) = value {
                    let s = self.emit_expr(v, var_types, ctrls, false);
                    self.writeln(&format!("return {};", s));
                } else {
                    self.writeln("return;");
                }
            }
            Stmt::Break(_) => self.writeln("break;"),
            Stmt::Continue(_) => self.writeln("continue;"),
            Stmt::Block(b) => {
                self.writeln("{");
                self.indent += 1;
                let mut sub_vars = var_types.clone();
                self.emit_block(b, &mut sub_vars, ctrls);
                self.indent -= 1;
                self.writeln("}");
            }
            Stmt::Expr { expr, .. } => {
                let s = self.emit_expr(expr, var_types, ctrls, false);
                self.writeln(&format!("{};", s));
            }
        }
    }

    fn emit_loop_body_with_post(
        &mut self,
        stmts: &[Stmt],
        post: Option<&Stmt>,
        var_types: &mut HashMap<String, TypeExpr>,
        ctrls: &[String],
    ) {
        for s in stmts {
            match s {
                Stmt::Continue(_) => {
                    if let Some(p) = post {
                        self.emit_stmt(p, var_types, ctrls);
                    }
                    self.writeln("continue;");
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    ..
                } => {
                    let c_str = self.emit_expr(cond, var_types, ctrls, false);
                    self.writeln(&format!("if {} {{", c_str));
                    self.indent += 1;
                    let mut tv = var_types.clone();
                    self.emit_loop_body_with_post(&then_block.stmts, post, &mut tv, ctrls);
                    self.indent -= 1;
                    if let Some(eb) = else_block {
                        self.writeln("} else {");
                        self.indent += 1;
                        let mut ev = var_types.clone();
                        self.emit_loop_body_with_post(&eb.stmts, post, &mut ev, ctrls);
                        self.indent -= 1;
                    }
                    self.writeln("}");
                }
                other => self.emit_stmt(other, var_types, ctrls),
            }
        }
    }

    fn emit_adj_stmt(
        &mut self,
        stmt: &Stmt,
        var_types: &mut HashMap<String, TypeExpr>,
        ctrls: &[String],
    ) {
        match stmt {
            Stmt::Block(b) => {
                for s in b.stmts.iter().rev() {
                    self.emit_adj_stmt(s, var_types, ctrls);
                }
            }
            Stmt::Expr { expr, .. } => {
                let s = self.emit_expr(expr, var_types, ctrls, true);
                self.writeln(&format!("{};", s));
            }
            other => self.emit_stmt(other, var_types, ctrls),
        }
    }

    fn emit_lvalue(&self, expr: &Expr, var_types: &HashMap<String, TypeExpr>) -> String {
        match expr {
            Expr::Ident(name, _) => name.clone(),
            Expr::FieldAccess { base, field, .. } => {
                format!("{}.{}", self.emit_lvalue(base, var_types), field)
            }
            Expr::Index { base, index, .. } => {
                let b = self.emit_lvalue(base, var_types);
                let i = self.emit_expr(index, var_types, &[], false);
                format!("{}[({}) as usize]", b, i)
            }
            _ => "_".to_owned(),
        }
    }

    fn emit_expr(
        &self,
        expr: &Expr,
        var_types: &HashMap<String, TypeExpr>,
        ctrls: &[String],
        invert: bool,
    ) -> String {
        match expr {
            Expr::Ident(name, _) => {
                if self.ast.items.iter().any(|it| {
                    matches!(it, TopLevelDecl::Const(c) if c.name == *name && matches!(c.value, Expr::StringLit(_, _)))
                }) {
                    format!("{}.to_string()", name)
                } else if !var_types.contains_key(name) && self.func_sigs.contains_key(name) {
                    format!("qgo_fn_{}", name)
                } else {
                    format!("{}.clone()", name)
                }
            }
            Expr::IntLit(n, _) => format!("{}i64", n),
            Expr::FloatLit(f, _) => {
                if f.contains('.') {
                    format!("{}f64", f)
                } else {
                    format!("{}.0f64", f)
                }
            }
            Expr::BoolLit(b, _) => format!("{}", b),
            Expr::StringLit(s, _) => format!("{:?}.to_string()", s),
            Expr::NilLit(_) => "0i64".to_owned(),
            Expr::MapLit { entries, .. } => {
                let mut parts = Vec::new();
                for (k, v) in entries {
                    parts.push(format!(
                        "m.insert({}, {});",
                        self.emit_expr(k, var_types, ctrls, false),
                        self.emit_expr(v, var_types, ctrls, false)
                    ));
                }
                format!("{{ let mut m = std::collections::HashMap::new(); {} m }}", parts.join(" "))
            }
            Expr::TupleLit { elems, .. } => {
                let ps: Vec<String> = elems
                    .iter()
                    .map(|e| self.emit_expr(e, var_types, ctrls, false))
                    .collect();
                format!("({})", ps.join(", "))
            }
            Expr::FuncLit {
                params,
                ret_ty,
                body,
                ..
            } => {
                let ps: Vec<String> = params
                    .iter()
                    .map(|p| format!("mut {}: {}", p.name, self.rust_type(&p.ty)))
                    .collect();
                let ret_s = ret_ty
                    .as_ref()
                    .map(|r| format!(" -> {}", self.rust_type(r)))
                    .unwrap_or_default();
                let mut sub = RustEmitter::new(self.ast);
                let mut sub_vars = var_types.clone();
                for p in params {
                    sub_vars.insert(p.name.clone(), p.ty.clone());
                }
                sub.emit_block(body, &mut sub_vars, ctrls);
                format!("move |{}|{} {{\n{}\n}}", ps.join(", "), ret_s, sub.out)
            }
            Expr::GenericCall { callee, args, .. } => {
                let a: Vec<String> = args
                    .iter()
                    .map(|e| self.emit_expr(e, var_types, ctrls, false))
                    .collect();
                format!("qgo_fn_{}({})", callee, a.join(", "))
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
                ..
            } => {
                let mut a: Vec<String> = args
                    .iter()
                    .map(|e| self.emit_expr(e, var_types, ctrls, false))
                    .collect();
                if let TypeExpr::Named(sname) = self.infer_expr_type(receiver, var_types) {
                    let mangled = format!("{}__{}", sname, method);
                    if self.func_sigs.contains_key(&mangled) {
                        let recv_s = self.emit_expr(receiver, var_types, ctrls, false);
                        a.insert(0, recv_s);
                        return format!("qgo_fn_{}({})", mangled, a.join(", "));
                    }
                }
                format!("qgo_fn_{}({})", method, a.join(", "))
            }
            Expr::StructLit { name, fields, .. } => {
                let mut map: HashMap<String, String> = HashMap::new();
                if let Some(decl_fields) = self.struct_fields.get(name) {
                    for (fname, fty) in decl_fields {
                        map.insert(fname.clone(), self.default_expr_for_type(fty));
                    }
                    for (k, vexpr) in fields {
                        let val_s = self.emit_expr(vexpr, var_types, ctrls, false);
                        if let Some(pos_idx) =
                            k.strip_prefix('_').and_then(|s| s.parse::<usize>().ok())
                        {
                            if let Some((actual, _)) = decl_fields.get(pos_idx) {
                                map.insert(actual.clone(), val_s);
                                continue;
                            }
                        }
                        map.insert(k.clone(), val_s);
                    }
                    let inits: Vec<String> = decl_fields
                        .iter()
                        .map(|(fname, _)| {
                            format!(
                                "{}: {}",
                                fname,
                                map.get(fname).cloned().unwrap_or_default()
                            )
                        })
                        .collect();
                    format!(
                        "{{ rt_gc_track_alloc({}); {} {{ {} }} }}",
                        32 + decl_fields.len() * 16,
                        name,
                        inits.join(", ")
                    )
                } else {
                    format!("{{ rt_gc_track_alloc(32); {}::default() }}", name)
                }
            }
            Expr::SliceLit { elems, .. } => {
                let items: Vec<String> = elems
                    .iter()
                    .map(|e| self.emit_expr(e, var_types, ctrls, false))
                    .collect();
                format!(
                    "{{ rt_gc_track_alloc({}); vec![{}] }}",
                    24 + items.len() * 8,
                    items.join(", ")
                )
            }
            Expr::QAlloc {
                size, ty_override, ..
            } => {
                if let Some(t) = ty_override {
                    self.default_expr_for_type(t)
                } else if let Some(c) = size {
                    let n = match c {
                        ConstExpr::Int(v) => v.to_string(),
                        ConstExpr::Ident(id) => format!("({} as usize)", id),
                        other => other.resolve_static(&self.consts).unwrap_or(1).to_string(),
                    };
                    format!("rt_qalloc({})", n)
                } else {
                    "rt_qalloc(1)".to_owned()
                }
            }
            Expr::Measure { arg, .. } => {
                let a = self.emit_expr(arg, var_types, ctrls, false);
                format!("rt_measure(&{})", a)
            }
            Expr::Index { base, index, .. } => {
                let bt = self.infer_expr_type(base, var_types);
                let b_str = self.emit_expr(base, var_types, ctrls, false);
                let i_str = self.emit_expr(index, var_types, ctrls, false);
                if bt.is_quantum() {
                    format!("{}.index({})", b_str, i_str)
                } else if matches!(bt, TypeExpr::StringTy) {
                    format!("qgo_byte_at(&{}, {})", b_str, i_str)
                } else if matches!(bt, TypeExpr::Map(_, _)) {
                    format!("{}.get(&{}).cloned().unwrap_or_default()", b_str, i_str)
                } else {
                    format!("{}[({}) as usize].clone()", b_str, i_str)
                }
            }
            Expr::Slice {
                base, start, end, ..
            } => {
                let bt = self.infer_expr_type(base, var_types);
                let b_str = self.emit_expr(base, var_types, ctrls, false);
                let s_opt = start
                    .as_ref()
                    .map(|e| format!("Some({})", self.emit_expr(e, var_types, ctrls, false)))
                    .unwrap_or_else(|| "None".to_owned());
                let e_opt = end
                    .as_ref()
                    .map(|e| format!("Some({})", self.emit_expr(e, var_types, ctrls, false)))
                    .unwrap_or_else(|| "None".to_owned());
                if bt.is_quantum() {
                    format!("{}.slice({}, {})", b_str, s_opt, e_opt)
                } else if matches!(bt, TypeExpr::StringTy) {
                    let s_i = start
                        .as_ref()
                        .map(|e| self.emit_expr(e, var_types, ctrls, false))
                        .unwrap_or_else(|| "0i64".to_owned());
                    let e_i = end
                        .as_ref()
                        .map(|e| self.emit_expr(e, var_types, ctrls, false))
                        .unwrap_or_else(|| format!("qgo_str_len(&{})", b_str));
                    format!("qgo_substr(&{}, {}, {})", b_str, s_i, e_i)
                } else {
                    let s_u = start
                        .as_ref()
                        .map(|e| format!("(({}) as usize)", self.emit_expr(e, var_types, ctrls, false)))
                        .unwrap_or_else(|| "0usize".to_owned());
                    let e_u = end
                        .as_ref()
                        .map(|e| format!("(({}) as usize)", self.emit_expr(e, var_types, ctrls, false)))
                        .unwrap_or_else(|| format!("{}.len()", b_str));
                    format!("{}[{}..{}].to_vec()", b_str, s_u, e_u)
                }
            }
            Expr::FieldAccess { base, field, .. } => {
                let b_str = self.emit_expr(base, var_types, ctrls, false);
                format!("{}.{}.clone()", b_str, field)
            }
            Expr::ChanRecv { chan, .. } => {
                let c_str = self.emit_expr(chan, var_types, ctrls, false);
                format!("{}.recv()", c_str)
            }
            Expr::MakeChan { elem_ty, cap, .. } => {
                let c_str = cap
                    .as_deref()
                    .map(|c| format!("({}) as usize", self.emit_expr(c, var_types, ctrls, false)))
                    .unwrap_or_else(|| "1usize".to_owned());
                format!("QgoChan::<{}>::new({})", self.rust_type(elem_ty), c_str)
            }
            Expr::Unary { op, expr: inner, .. } => {
                let in_str = self.emit_expr(inner, var_types, ctrls, false);
                match op {
                    UnOp::Neg => format!("(-({}))", in_str),
                    UnOp::Not => format!("(!({}))", in_str),
                    UnOp::BitNot => format!("(!({}))", in_str),
                }
            }
            Expr::Binary { op, lhs, rhs, .. } => {
                let lt = self.infer_expr_type(lhs, var_types);
                let l_str = self.emit_expr(lhs, var_types, ctrls, false);
                let r_str = self.emit_expr(rhs, var_types, ctrls, false);
                if matches!(lt, TypeExpr::StringTy) && *op == BinOp::Add {
                    return format!("format!(\"{{}}{{}}\", {}, {})", l_str, r_str);
                }
                let op_str = match op {
                    BinOp::Add => "+",
                    BinOp::Sub => "-",
                    BinOp::Mul => "*",
                    BinOp::Div => "/",
                    BinOp::Rem => "%",
                    BinOp::BitXor => "^",
                    BinOp::BitAnd => "&",
                    BinOp::BitOr => "|",
                    BinOp::Shl => "<<",
                    BinOp::Shr => ">>",
                    BinOp::Eq => "==",
                    BinOp::NotEq => "!=",
                    BinOp::Lt => "<",
                    BinOp::LtEq => "<=",
                    BinOp::Gt => ">",
                    BinOp::GtEq => ">=",
                    BinOp::And => "&&",
                    BinOp::Or => "||",
                };
                format!("(({}) {} ({}))", l_str, op_str, r_str)
            }
            Expr::QuantumMod { kind, expr: inner, .. } => match kind {
                ModKind::Adj => self.emit_expr(inner, var_types, ctrls, !invert),
                ModKind::Ctrl(cs) => {
                    let mut new_ctrls = ctrls.to_vec();
                    for ce in cs {
                        new_ctrls.push(self.emit_expr(ce, var_types, &[], false));
                    }
                    self.emit_expr(inner, var_types, &new_ctrls, invert)
                }
            },
            Expr::Call { callee, args, .. } => {
                self.emit_call(callee, args, var_types, ctrls, invert)
            }
        }
    }

    fn emit_call(
        &self,
        callee: &str,
        args: &[Expr],
        var_types: &HashMap<String, TypeExpr>,
        ctrls: &[String],
        invert: bool,
    ) -> String {
        let eval_args: Vec<String> = args
            .iter()
            .map(|a| self.emit_expr(a, var_types, &[], false))
            .collect();
        let ctrl_slice = format!("&[{}]", ctrls.join(", "));

        match callee {
            "X" | "NOT" | "Y" | "Z" | "H" | "S" | "Sdg" | "T" | "Tdg" => {
                let g = if invert {
                    match callee {
                        "S" => "Sdg",
                        "Sdg" => "S",
                        "T" => "Tdg",
                        "Tdg" => "T",
                        "NOT" => "X",
                        other => other,
                    }
                } else if callee == "NOT" {
                    "X"
                } else {
                    callee
                };
                return format!("rt_gate_1q({:?}, 0.0, {}, &{})", g, ctrl_slice, eval_args[0]);
            }
            "Rx" | "Ry" | "Rz" | "Phase" | "P" if eval_args.len() == 2 => {
                let sign = if invert { "-" } else { "" };
                return format!(
                    "rt_gate_1q({:?}, {}({}), {}, &{})",
                    callee, sign, eval_args[0], ctrl_slice, eval_args[1]
                );
            }
            "CP" | "CRz" if eval_args.len() == 3 => {
                let sign = if invert { "-" } else { "" };
                let g = if callee == "CRz" { "Rz" } else { "P" };
                let mut all_ctrls = ctrls.to_vec();
                all_ctrls.push(eval_args[1].clone());
                return format!(
                    "rt_gate_1q({:?}, {}({}), &[{}], &{})",
                    g,
                    sign,
                    eval_args[0],
                    all_ctrls.join(", "),
                    eval_args[2]
                );
            }
            "CX" | "CNOT" if eval_args.len() == 2 => {
                let mut all_ctrls = ctrls.to_vec();
                all_ctrls.push(eval_args[0].clone());
                return format!(
                    "rt_gate_1q(\"X\", 0.0, &[{}], &{})",
                    all_ctrls.join(", "),
                    eval_args[1]
                );
            }
            "CZ" if eval_args.len() == 2 => {
                let mut all_ctrls = ctrls.to_vec();
                all_ctrls.push(eval_args[0].clone());
                return format!(
                    "rt_gate_1q(\"Z\", 0.0, &[{}], &{})",
                    all_ctrls.join(", "),
                    eval_args[1]
                );
            }
            "CCX" | "Toffoli" if eval_args.len() == 3 => {
                let mut all_ctrls = ctrls.to_vec();
                all_ctrls.push(eval_args[0].clone());
                all_ctrls.push(eval_args[1].clone());
                return format!(
                    "rt_gate_1q(\"X\", 0.0, &[{}], &{})",
                    all_ctrls.join(", "),
                    eval_args[2]
                );
            }
            "Swap" | "SWAP" if eval_args.len() == 2 => {
                return format!(
                    "rt_swap({}, &{}, &{})",
                    ctrl_slice, eval_args[0], eval_args[1]
                );
            }
            "reset" if eval_args.len() == 1 => {
                return format!("rt_reset(&{})", eval_args[0]);
            }
            "prob_zero" if eval_args.len() == 1 => {
                return format!("rt_prob_zero(&{})", eval_args[0]);
            }
            "prob_basis" if eval_args.len() == 2 => {
                return format!("rt_prob_basis(&{}, {})", eval_args[0], eval_args[1]);
            }
            "peek_uint" if eval_args.len() == 1 => {
                return format!("rt_peek_uint(&{})", eval_args[0]);
            }
            "len" if args.len() == 1 => {
                let at = self.infer_expr_type(&args[0], var_types);
                if matches!(at, TypeExpr::StringTy) {
                    return format!("qgo_str_len(&{})", eval_args[0]);
                } else {
                    return format!("qgo_len(&{})", eval_args[0]);
                }
            }
            "append" if eval_args.len() == 2 => {
                return format!(
                    "{{ let mut __v = {}; __v.push({}); __v }}",
                    eval_args[0], eval_args[1]
                );
            }
            "int_to_str" => return format!("qgo_int_to_str({})", eval_args[0]),
            "float_to_str" => return format!("qgo_float_to_str({})", eval_args[0]),
            "str_to_int" => return format!("qgo_str_to_int(&{})", eval_args[0]),
            "char_at" => return format!("qgo_char_at(&{}, {})", eval_args[0], eval_args[1]),
            "byte_at" => return format!("qgo_byte_at(&{}, {})", eval_args[0], eval_args[1]),
            "from_byte" => return format!("qgo_from_byte({})", eval_args[0]),
            "ord" => return format!("qgo_ord(&{})", eval_args[0]),
            "substr" => {
                return format!(
                    "qgo_substr(&{}, {}, {})",
                    eval_args[0], eval_args[1], eval_args[2]
                )
            }
            "contains" => return format!("qgo_contains(&{}, &{})", eval_args[0], eval_args[1]),
            "starts_with" => {
                return format!("qgo_starts_with(&{}, &{})", eval_args[0], eval_args[1])
            }
            "ends_with" => return format!("qgo_ends_with(&{}, &{})", eval_args[0], eval_args[1]),
            "trim" => return format!("qgo_trim(&{})", eval_args[0]),
            "split" => return format!("qgo_split(&{}, &{})", eval_args[0], eval_args[1]),
            "join" => return format!("qgo_join(&{}, &{})", eval_args[0], eval_args[1]),
            "replace" => {
                return format!(
                    "qgo_replace(&{}, &{}, &{})",
                    eval_args[0], eval_args[1], eval_args[2]
                )
            }
            "read_file" => return format!("qgo_read_file(&{})", eval_args[0]),
            "write_file" => {
                return format!("qgo_write_file(&{}, &{})", eval_args[0], eval_args[1])
            }
            "args" => return "qgo_args()".to_owned(),
            "print" => {
                let fmt_parts: Vec<&str> = eval_args.iter().map(|_| "{}").collect();
                return format!(
                    "print!({:?}, {})",
                    fmt_parts.join(" "),
                    eval_args.join(", ")
                );
            }
            "println" => {
                if eval_args.is_empty() {
                    return "println!()".to_owned();
                }
                let fmt_parts: Vec<&str> = eval_args.iter().map(|_| "{}").collect();
                return format!(
                    "println!({:?}, {})",
                    fmt_parts.join(" "),
                    eval_args.join(", ")
                );
            }
            "eprintln" => {
                if eval_args.is_empty() {
                    return "eprintln!()".to_owned();
                }
                let fmt_parts: Vec<&str> = eval_args.iter().map(|_| "{}").collect();
                return format!(
                    "eprintln!({:?}, {})",
                    fmt_parts.join(" "),
                    eval_args.join(", ")
                );
            }
            "format" => {
                let fmt_parts: Vec<&str> = eval_args.iter().map(|_| "{}").collect();
                return format!(
                    "format!({:?}, {})",
                    fmt_parts.join(""),
                    eval_args.join(", ")
                );
            }
            "assert" => {
                let msg = eval_args
                    .get(1)
                    .cloned()
                    .unwrap_or_else(|| "\"assertion failed\"".to_owned());
                return format!("qgo_assert({}, &{})", eval_args[0], msg);
            }
            "assert_eq" if eval_args.len() >= 2 => {
                return format!("assert_eq!({}, {})", eval_args[0], eval_args[1]);
            }
            "gc_collect" => return "rt_gc_collect()".to_owned(),
            "gc_live_objects" => return "rt_gc_live_objects()".to_owned(),
            "gc_total_swept" => return "rt_gc_total_swept()".to_owned(),
            "gc_live_bytes" => return "rt_gc_live_bytes()".to_owned(),
            "qpool_recycled_count" => return "rt_qpool_recycled_count()".to_owned(),
            "qpool_peak_qubits" => return "rt_qpool_peak_qubits()".to_owned(),
            "net_dial" => return format!("qgo_net_rt::dial(&{})", eval_args[0]),
            "net_dial_tls" => {
                return format!(
                    "qgo_net_rt::dial_tls(&{}, {}, {})",
                    eval_args[0], eval_args[1], eval_args[2]
                )
            }
            "net_listen" => return format!("qgo_net_rt::listen(&{})", eval_args[0]),
            "net_listen_tls" => {
                return format!(
                    "qgo_net_rt::listen_tls(&{}, &{}, &{})",
                    eval_args[0], eval_args[1], eval_args[2]
                )
            }
            "net_local_addr" => return format!("qgo_net_rt::local_addr({})", eval_args[0]),
            "net_accept" => return format!("qgo_net_rt::accept({})", eval_args[0]),
            "net_read" => return format!("qgo_net_rt::read({}, {})", eval_args[0], eval_args[1]),
            "net_read_all" => return format!("qgo_net_rt::read_all({})", eval_args[0]),
            "net_write" => return format!("qgo_net_rt::write({}, &{})", eval_args[0], eval_args[1]),
            "net_close" => return format!("qgo_net_rt::close({})", eval_args[0]),
            "net_last_error" => return "qgo_net_rt::last_error()".to_owned(),
            "close" => return format!("{}.close()", eval_args[0]),
            "panic" => return format!("panic!(\"{{}}\", {})", eval_args[0]),
            "recover" => return "String::new()".to_owned(),
            "os_getenv" => return format!("qgo_sys_rt::getenv(&{})", eval_args[0]),
            "os_setenv" => return format!("qgo_sys_rt::setenv(&{}, &{})", eval_args[0], eval_args[1]),
            "os_cwd" => return "qgo_sys_rt::cwd()".to_owned(),
            "os_mkdir_all" => return format!("qgo_sys_rt::mkdir_all(&{})", eval_args[0]),
            "os_remove" => return format!("qgo_sys_rt::remove(&{})", eval_args[0]),
            "os_file_exists" => return format!("qgo_sys_rt::file_exists(&{})", eval_args[0]),
            "os_read_dir" => return format!("qgo_sys_rt::read_dir(&{})", eval_args[0]),
            "os_exec" => return format!("qgo_sys_rt::exec(&{}, &{})", eval_args[0], eval_args[1]),
            "time_now_ms" => return "qgo_sys_rt::time_now_ms()".to_owned(),
            "time_now_ns" => return "qgo_sys_rt::time_now_ns()".to_owned(),
            "time_sleep_ms" => return format!("qgo_sys_rt::time_sleep_ms({})", eval_args[0]),
            "crypto_sha256" => return format!("qgo_sys_rt::sha256(&{})", eval_args[0]),
            "crypto_hmac_sha256" => {
                return format!("qgo_sys_rt::hmac_sha256(&{}, &{})", eval_args[0], eval_args[1])
            }
            "crypto_base64_encode" => return format!("qgo_sys_rt::b64_enc(&{})", eval_args[0]),
            "crypto_base64_decode" => return format!("qgo_sys_rt::b64_dec(&{})", eval_args[0]),
            "crypto_random_hex" => return format!("qgo_sys_rt::rand_hex({})", eval_args[0]),
            "str_to_lower" => return format!("qgo_sys_rt::str_to_lower(&{})", eval_args[0]),
            "str_to_upper" => return format!("qgo_sys_rt::str_to_upper(&{})", eval_args[0]),
            "str_index_of" => {
                return format!("qgo_sys_rt::str_index_of(&{}, &{})", eval_args[0], eval_args[1])
            }
            "http_request_raw" => {
                return format!(
                    "qgo_net_rt::http_request_raw(&{}, &{}, &{}, &{}, {})",
                    eval_args[0], eval_args[1], eval_args[2], eval_args[3], eval_args[4]
                )
            }
            _ => {}
        }

        if matches!(var_types.get(callee), Some(TypeExpr::Func { .. })) {
            return format!("({})({})", callee, eval_args.join(", "));
        }
        format!("qgo_fn_{}({})", callee, eval_args.join(", "))
    }
}

fn ast_uses_net(ast: &SourceFile) -> bool {
    ast_uses_prefix(ast, &["net_", "http_request_raw"])
}

fn ast_uses_sys(ast: &SourceFile) -> bool {
    ast_uses_prefix(ast, &["os_", "time_", "crypto_", "str_to_", "str_index_"])
}

fn ast_uses_prefix(ast: &SourceFile, prefixes: &[&str]) -> bool {
    for item in &ast.items {
        if let TopLevelDecl::Func(f) = item {
            if block_uses_prefix(&f.body, prefixes) {
                return true;
            }
        }
    }
    false
}

fn block_uses_prefix(b: &Block, p: &[&str]) -> bool {
    b.stmts.iter().any(|s| stmt_uses_prefix(s, p))
}

fn stmt_uses_prefix(s: &Stmt, p: &[&str]) -> bool {
    match s {
        Stmt::Decl { init, .. } | Stmt::MultiDecl { init, .. } => expr_uses_prefix(init, p),
        Stmt::Assign { target, value, .. } => {
            expr_uses_prefix(target, p) || expr_uses_prefix(value, p)
        }
        Stmt::MultiAssign { targets, value, .. } => {
            targets.iter().any(|e| expr_uses_prefix(e, p)) || expr_uses_prefix(value, p)
        }
        Stmt::Expr { expr, .. } | Stmt::DeferCall { call: expr, .. } | Stmt::Go { call: expr, .. } => {
            expr_uses_prefix(expr, p)
        }
        Stmt::ChanSend { chan, value, .. } => {
            expr_uses_prefix(chan, p) || expr_uses_prefix(value, p)
        }
        Stmt::Select { cases, default_block, .. } => {
            cases.iter().any(|c| c.body.iter().any(|st| stmt_uses_prefix(st, p)))
                || default_block
                    .as_ref()
                    .map(|d| d.iter().any(|st| stmt_uses_prefix(st, p)))
                    .unwrap_or(false)
        }
        Stmt::If { cond, then_block, else_block, .. } => {
            expr_uses_prefix(cond, p)
                || block_uses_prefix(then_block, p)
                || else_block.as_ref().map(|b| block_uses_prefix(b, p)).unwrap_or(false)
        }
        Stmt::For { init, cond, post, body, .. } => {
            init.as_deref().map(|s| stmt_uses_prefix(s, p)).unwrap_or(false)
                || cond.as_ref().map(|e| expr_uses_prefix(e, p)).unwrap_or(false)
                || post.as_deref().map(|s| stmt_uses_prefix(s, p)).unwrap_or(false)
                || block_uses_prefix(body, p)
        }
        Stmt::ForRange { iter, body, .. } => {
            expr_uses_prefix(iter, p) || block_uses_prefix(body, p)
        }
        Stmt::Switch { tag, cases, default_block, .. } => {
            tag.as_ref().map(|e| expr_uses_prefix(e, p)).unwrap_or(false)
                || cases.iter().any(|c| {
                    c.values.iter().any(|e| expr_uses_prefix(e, p))
                        || c.body.iter().any(|st| stmt_uses_prefix(st, p))
                })
                || default_block
                    .as_ref()
                    .map(|d| d.iter().any(|st| stmt_uses_prefix(st, p)))
                    .unwrap_or(false)
        }
        Stmt::Return { value, .. } => value.as_ref().map(|e| expr_uses_prefix(e, p)).unwrap_or(false),
        Stmt::Block(b) => block_uses_prefix(b, p),
        _ => false,
    }
}

fn expr_uses_prefix(e: &Expr, p: &[&str]) -> bool {
    match e {
        Expr::Call { callee, args, .. } => {
            p.iter().any(|pf| callee.starts_with(pf)) || args.iter().any(|a| expr_uses_prefix(a, p))
        }
        Expr::MethodCall { receiver, args, .. } => {
            expr_uses_prefix(receiver, p) || args.iter().any(|a| expr_uses_prefix(a, p))
        }
        Expr::Binary { lhs, rhs, .. } => expr_uses_prefix(lhs, p) || expr_uses_prefix(rhs, p),
        Expr::Unary { expr, .. } | Expr::ChanRecv { chan: expr, .. } => expr_uses_prefix(expr, p),
        Expr::Index { base, index, .. } => expr_uses_prefix(base, p) || expr_uses_prefix(index, p),
        Expr::FieldAccess { base, .. } => expr_uses_prefix(base, p),
        Expr::StructLit { fields, .. } => fields.iter().any(|(_, v)| expr_uses_prefix(v, p)),
        Expr::SliceLit { elems, .. } | Expr::TupleLit { elems, .. } => {
            elems.iter().any(|v| expr_uses_prefix(v, p))
        }
        Expr::MapLit { entries, .. } => {
            entries.iter().any(|(k, v)| expr_uses_prefix(k, p) || expr_uses_prefix(v, p))
        }
        Expr::FuncLit { body, .. } => block_uses_prefix(body, p),
        _ => false,
    }
}

fn stmt_touches_var(stmt: &Stmt, var: &str) -> bool {
    match stmt {
        Stmt::Decl { name, init, .. } => name == var || expr_touches_var(init, var),
        Stmt::Assign { target, value, .. } => {
            expr_touches_var(target, var) || expr_touches_var(value, var)
        }
        Stmt::DeferAdj { call, target, .. } => {
            target.as_deref() == Some(var) || expr_touches_var(call, var)
        }
        Stmt::QuantumMod { kind, body, .. } => {
            let c = match kind {
                ModKind::Adj => false,
                ModKind::Ctrl(cs) => cs.iter().any(|e| expr_touches_var(e, var)),
            };
            c || stmt_touches_var(body, var)
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            ..
        } => {
            expr_touches_var(cond, var)
                || then_block.stmts.iter().any(|s| stmt_touches_var(s, var))
                || else_block
                    .as_ref()
                    .map(|b| b.stmts.iter().any(|s| stmt_touches_var(s, var)))
                    .unwrap_or(false)
        }
        Stmt::For {
            init,
            cond,
            post,
            body,
            ..
        } => {
            init.as_ref().map(|s| stmt_touches_var(s, var)).unwrap_or(false)
                || cond.as_ref().map(|e| expr_touches_var(e, var)).unwrap_or(false)
                || post.as_ref().map(|s| stmt_touches_var(s, var)).unwrap_or(false)
                || body.stmts.iter().any(|s| stmt_touches_var(s, var))
        }
        Stmt::Return { value, .. } => value
            .as_ref()
            .map(|e| expr_touches_var(e, var))
            .unwrap_or(false),
        Stmt::MultiDecl { names, init, .. } => {
            names.iter().any(|n| n == var) || expr_touches_var(init, var)
        }
        Stmt::MultiAssign { targets, value, .. } => {
            targets.iter().any(|t| expr_touches_var(t, var)) || expr_touches_var(value, var)
        }
        Stmt::DeferCall { call, .. } => expr_touches_var(call, var),
        Stmt::Switch {
            tag,
            cases,
            default_block,
            ..
        } => {
            tag.as_ref().map(|e| expr_touches_var(e, var)).unwrap_or(false)
                || cases.iter().any(|c| {
                    c.values.iter().any(|v| expr_touches_var(v, var))
                        || c.body.iter().any(|s| stmt_touches_var(s, var))
                })
                || default_block
                    .as_ref()
                    .map(|bs| bs.iter().any(|s| stmt_touches_var(s, var)))
                    .unwrap_or(false)
        }
        Stmt::ForRange { iter, body, .. } => {
            expr_touches_var(iter, var) || body.stmts.iter().any(|s| stmt_touches_var(s, var))
        }
        Stmt::Break(_) | Stmt::Continue(_) => false,
        Stmt::Block(b) => b.stmts.iter().any(|s| stmt_touches_var(s, var)),
        Stmt::Expr { expr, .. } | Stmt::Go { call: expr, .. } => expr_touches_var(expr, var),
        Stmt::ChanSend { chan, value, .. } => {
            expr_touches_var(chan, var) || expr_touches_var(value, var)
        }
        Stmt::Select { .. } => false,
    }
}

fn expr_touches_var(expr: &Expr, var: &str) -> bool {
    match expr {
        Expr::Ident(name, _) => name == var,
        Expr::Measure { arg, .. } => expr_touches_var(arg, var),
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
                args.iter().any(|a| expr_touches_var(a, var))
            }
        }
        Expr::Index { base, index, .. } => {
            expr_touches_var(base, var) || expr_touches_var(index, var)
        }
        Expr::Slice {
            base, start, end, ..
        } => {
            expr_touches_var(base, var)
                || start.as_ref().map(|e| expr_touches_var(e, var)).unwrap_or(false)
                || end.as_ref().map(|e| expr_touches_var(e, var)).unwrap_or(false)
        }
        Expr::Binary { lhs, rhs, .. } => expr_touches_var(lhs, var) || expr_touches_var(rhs, var),
        Expr::Unary { expr: inner, .. } => expr_touches_var(inner, var),
        Expr::QuantumMod { kind, expr: inner, .. } => {
            let c = match kind {
                ModKind::Adj => false,
                ModKind::Ctrl(cs) => cs.iter().any(|e| expr_touches_var(e, var)),
            };
            c || expr_touches_var(inner, var)
        }
        Expr::FieldAccess { base, .. } => expr_touches_var(base, var),
        _ => false,
    }
}
