//! `qgo_hir`: Symbol resolution, constant evaluation, full static type checking,
//! lexical block scoping, Purity hierarchy enforcement (`qfree` < `unitary` < `hybrid`),
//! and CFG-based Quantum Linearity, Disjoint Aliasing, Ancilla-Leak, and Conjugation Mutation checking.

pub mod monomorphize;
pub use monomorphize::monomorphize_ast;

use std::collections::{HashMap, HashSet};
use qgo_span::{Diagnostic, Label, Span, Suggestion};
use qgo_syntax::{
    BinOp, Block, ConstExpr, Expr, FuncDecl, ModKind, PurityMod, SourceFile, Stmt, TopLevelDecl,
    TypeExpr, UnOp,
};

/// Resolved semantic type in HIR.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ty {
    /// Sentinel type used for error recovery to prevent cascading diagnostics.
    Error,
    Void,
    Bool,
    Int,
    Int32,
    Int64,
    Uint,
    Uint64,
    Byte,
    Rune,
    Float32,
    Float64,
    Complex128,
    StringTy,
    Array(usize, Box<Ty>),
    Slice(Box<Ty>),
    Map(Box<Ty>, Box<Ty>),
    Chan(Box<Ty>),
    Tuple(Vec<Ty>),
    Func {
        params: Vec<Ty>,
        purity: PurityMod,
        ret_ty: Box<Ty>,
    },
    Struct(String),
    Qubit,
    QReg(usize),
    QInt(usize),
    QFixed(usize, usize),
}

impl Ty {
    pub fn is_quantum(&self) -> bool {
        match self {
            Ty::Qubit | Ty::QReg(_) | Ty::QInt(_) | Ty::QFixed(_, _) => true,
            Ty::Array(_, inner) | Ty::Slice(inner) => inner.is_quantum(),
            Ty::Tuple(ts) => ts.iter().any(|t| t.is_quantum()),
            _ => false,
        }
    }

    /// Transitive quantumness check including structs that contain quantum fields.
    pub fn is_quantum_with(&self, structs: &HashMap<String, Vec<(String, Ty)>>) -> bool {
        self.is_quantum_rec(structs, &mut HashSet::new())
    }

    fn is_quantum_rec(
        &self,
        structs: &HashMap<String, Vec<(String, Ty)>>,
        visited: &mut HashSet<String>,
    ) -> bool {
        match self {
            Ty::Qubit | Ty::QReg(_) | Ty::QInt(_) | Ty::QFixed(_, _) => true,
            Ty::Array(_, inner) | Ty::Slice(inner) => inner.is_quantum_rec(structs, visited),
            Ty::Tuple(ts) => ts.iter().any(|t| t.is_quantum_rec(structs, visited)),
            Ty::Struct(name) => {
                if !visited.insert(name.clone()) {
                    return false;
                }
                if let Some(fields) = structs.get(name) {
                    fields.iter().any(|(_, fty)| fty.is_quantum_rec(structs, visited))
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    pub fn is_integer(&self) -> bool {
        matches!(
            self,
            Ty::Int | Ty::Int32 | Ty::Int64 | Ty::Uint | Ty::Uint64 | Ty::Byte | Ty::Rune
        )
    }

    pub fn is_numeric(&self) -> bool {
        self.is_integer() || matches!(self, Ty::Float32 | Ty::Float64 | Ty::Complex128)
    }

    pub fn is_quantum_register(&self) -> bool {
        matches!(self, Ty::QReg(_) | Ty::QInt(_) | Ty::QFixed(_, _))
    }

    pub fn qubit_width(&self) -> usize {
        match self {
            Ty::Qubit => 1,
            Ty::QReg(n) | Ty::QInt(n) | Ty::QFixed(n, _) => *n,
            Ty::Array(n, inner) => n * inner.qubit_width(),
            _ => 0,
        }
    }
}

impl std::fmt::Display for Ty {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Ty::Error => write!(f, "<error>"),
            Ty::Void => write!(f, "void"),
            Ty::Bool => write!(f, "bool"),
            Ty::Int => write!(f, "int"),
            Ty::Int32 => write!(f, "int32"),
            Ty::Int64 => write!(f, "int64"),
            Ty::Uint => write!(f, "uint"),
            Ty::Uint64 => write!(f, "uint64"),
            Ty::Byte => write!(f, "byte"),
            Ty::Rune => write!(f, "rune"),
            Ty::Float32 => write!(f, "float32"),
            Ty::Float64 => write!(f, "float64"),
            Ty::Complex128 => write!(f, "complex128"),
            Ty::StringTy => write!(f, "string"),
            Ty::Array(n, t) => write!(f, "[{}]{}", n, t),
            Ty::Slice(t) => write!(f, "[]{}", t),
            Ty::Map(k, v) => write!(f, "map[{}]{}", k, v),
            Ty::Chan(inner) => write!(f, "chan {}", inner),
            Ty::Tuple(ts) => {
                let ps: Vec<String> = ts.iter().map(|t| t.to_string()).collect();
                write!(f, "({})", ps.join(", "))
            }
            Ty::Func { params, purity, ret_ty } => {
                let ps: Vec<String> = params.iter().map(|t| t.to_string()).collect();
                write!(f, "func({}) {} -> {}", ps.join(", "), purity, ret_ty)
            }
            Ty::Struct(s) => write!(f, "{}", s),
            Ty::Qubit => write!(f, "qubit"),
            Ty::QReg(n) => write!(f, "qreg[{}]", n),
            Ty::QInt(n) => write!(f, "qint[{}]", n),
            Ty::QFixed(n, m) => write!(f, "qfixed[{}, {}]", n, m),
        }
    }
}

/// Returns `true` if a value of type `actual` can be used where `expected` is required.
pub fn types_compatible(expected: &Ty, actual: &Ty) -> bool {
    if matches!(expected, Ty::Error) || matches!(actual, Ty::Error) {
        return true;
    }
    if expected == actual {
        return true;
    }
    match (expected, actual) {
        (a, b) if a.is_integer() && b.is_integer() => true,
        (Ty::Float32 | Ty::Float64, Ty::Float32 | Ty::Float64) => true,
        (Ty::QReg(a) | Ty::QInt(a) | Ty::QFixed(a, _), Ty::QReg(b) | Ty::QInt(b) | Ty::QFixed(b, _)) => {
            a == b
        }
        (Ty::Qubit, Ty::QReg(1) | Ty::QInt(1)) | (Ty::QReg(1) | Ty::QInt(1), Ty::Qubit) => true,
        (Ty::Slice(a), Ty::Slice(b)) => types_compatible(a, b),
        (Ty::Array(n1, a), Ty::Array(n2, b)) => n1 == n2 && types_compatible(a, b),
        (Ty::Map(k1, v1), Ty::Map(k2, v2)) => types_compatible(k1, k2) && types_compatible(v1, v2),
        (Ty::Chan(a), Ty::Chan(b)) => types_compatible(a, b),
        (Ty::Tuple(a), Ty::Tuple(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| types_compatible(x, y))
        }
        (
            Ty::Func { params: p1, ret_ty: r1, .. },
            Ty::Func { params: p2, ret_ty: r2, .. },
        ) => {
            p1.len() == p2.len()
                && p1.iter().zip(p2.iter()).all(|(x, y)| types_compatible(x, y))
                && types_compatible(r1, r2)
        }
        _ => false,
    }
}

/// Lifecycle state of an allocated qubit/register across the HIR Control-Flow Graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QubitState {
    Unallocated,
    /// Freshly allocated in $|0\rangle$ or uncomputed via `defer adj`.
    Zeroed,
    /// In superposition or entangled with other qubits.
    Active,
    /// Collapsed via `measure(q)`.
    Measured,
    /// Freed or moved out (e.g. returned to caller).
    Freed,
}

#[derive(Debug, Clone)]
pub struct VarInfo {
    pub name: String,
    pub ty: Ty,
    pub is_param: bool,
    pub is_local_qalloc: bool,
    pub state: QubitState,
    pub has_defer_uncompute: bool,
    pub decl_span: Span,
}

#[derive(Debug, Clone)]
pub struct FuncSig {
    pub name: String,
    pub params: Vec<(String, Ty)>,
    pub purity: PurityMod,
    pub ret_ty: Ty,
    pub span: Span,
    pub is_builtin: bool,
}

#[derive(Debug, Clone)]
pub struct HirModule {
    pub package: String,
    pub consts: HashMap<String, usize>,
    pub const_ints: HashMap<String, i64>,
    pub const_floats: HashMap<String, f64>,
    pub const_types: HashMap<String, Ty>,
    pub structs: HashMap<String, Vec<(String, Ty)>>,
    pub funcs: HashMap<String, FuncSig>,
    pub ast: SourceFile,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BorrowRange {
    Full(usize),
    Static(usize, usize),
    Dynamic(String),
}

/// Represents a resolved quantum wire region `var[start..end]` for disjointness analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
struct QuantumBorrow {
    var: String,
    range: BorrowRange,
    span: Span,
}

impl QuantumBorrow {
    fn overlaps(&self, other: &QuantumBorrow) -> bool {
        if self.var != other.var {
            return false;
        }
        match (&self.range, &other.range) {
            (BorrowRange::Full(_), _) | (_, BorrowRange::Full(_)) => true,
            (BorrowRange::Static(s1, e1), BorrowRange::Static(s2, e2)) => s1 < e2 && s2 < e1,
            (BorrowRange::Dynamic(d1), BorrowRange::Dynamic(d2)) => d1 == d2,
            _ => false,
        }
    }
}

/// Tracks an active `defer adj Compute(...) -> target` conjugation to guard input wires from mutation.
#[derive(Debug, Clone)]
struct ActiveConjugation {
    callee: String,
    input_borrows: Vec<QuantumBorrow>,
    target: Option<String>,
    is_qfree_compute: bool,
    span: Span,
}

fn eval_const_int(
    expr: &Expr,
    const_ints: &HashMap<String, i64>,
) -> Option<i64> {
    match expr {
        Expr::IntLit(n, _) => Some(*n),
        Expr::BoolLit(b, _) => Some(if *b { 1 } else { 0 }),
        Expr::Ident(name, _) => const_ints.get(name).copied(),
        Expr::Unary { op, expr: inner, .. } => {
            let v = eval_const_int(inner, const_ints)?;
            match op {
                UnOp::Neg => v.checked_neg(),
                UnOp::Not => Some(if v == 0 { 1 } else { 0 }),
                UnOp::BitNot => Some(!v),
            }
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_const_int(lhs, const_ints)?;
            let r = eval_const_int(rhs, const_ints)?;
            match op {
                BinOp::Add => l.checked_add(r),
                BinOp::Sub => l.checked_sub(r),
                BinOp::Mul => l.checked_mul(r),
                BinOp::Div => if r != 0 { l.checked_div(r) } else { None },
                BinOp::Rem => if r != 0 { l.checked_rem(r) } else { None },
                BinOp::BitXor => Some(l ^ r),
                BinOp::BitAnd => Some(l & r),
                BinOp::BitOr => Some(l | r),
                BinOp::Shl => Some(l.wrapping_shl(r as u32)),
                BinOp::Shr => Some(l.wrapping_shr(r as u32)),
                BinOp::Eq => Some((l == r) as i64),
                BinOp::NotEq => Some((l != r) as i64),
                BinOp::Lt => Some((l < r) as i64),
                BinOp::LtEq => Some((l <= r) as i64),
                BinOp::Gt => Some((l > r) as i64),
                BinOp::GtEq => Some((l >= r) as i64),
                BinOp::And => Some(((l != 0) && (r != 0)) as i64),
                BinOp::Or => Some(((l != 0) || (r != 0)) as i64),
            }
        }
        _ => None,
    }
}

fn eval_const_float(
    expr: &Expr,
    const_ints: &HashMap<String, i64>,
    const_floats: &HashMap<String, f64>,
) -> Option<f64> {
    match expr {
        Expr::FloatLit(s, _) => s.parse::<f64>().ok(),
        Expr::IntLit(n, _) => Some(*n as f64),
        Expr::Ident(name, _) => const_floats
            .get(name)
            .copied()
            .or_else(|| const_ints.get(name).map(|&n| n as f64)),
        Expr::Unary { op: UnOp::Neg, expr: inner, .. } => {
            Some(-eval_const_float(inner, const_ints, const_floats)?)
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            let l = eval_const_float(lhs, const_ints, const_floats)?;
            let r = eval_const_float(rhs, const_ints, const_floats)?;
            match op {
                BinOp::Add => Some(l + r),
                BinOp::Sub => Some(l - r),
                BinOp::Mul => Some(l * r),
                BinOp::Div => if r.abs() > 1e-18 { Some(l / r) } else { None },
                _ => None,
            }
        }
        _ => None,
    }
}

/// Runs HIR semantic analysis, monomorphization, constant evaluation, full static type checking,
/// Purity checking, and CFG Quantum Linearity / Ancilla / Mutation verification.
pub fn check_module(raw_ast: &SourceFile) -> (HirModule, Vec<Diagnostic>) {
    let mono_ast = monomorphize_ast(raw_ast);
    let ast = &mono_ast;
    let mut diags = Vec::new();
    let mut consts = HashMap::new();
    let mut const_ints = HashMap::new();
    let mut const_floats = HashMap::new();
    let mut const_types = HashMap::new();
    let mut structs: HashMap<String, Vec<(String, Ty)>> = HashMap::new();
    let mut funcs = builtin_gate_signatures();
    let mut func_decls: HashMap<String, &FuncDecl> = HashMap::new();

    // 1. Collect & evaluate compile-time constants (with multi-pass resolution for dependent consts)
    let mut seen_consts: HashMap<String, Span> = HashMap::new();
    let const_items: Vec<_> = ast
        .items
        .iter()
        .filter_map(|i| match i {
            TopLevelDecl::Const(c) => Some(c),
            _ => None,
        })
        .collect();

    for c in &const_items {
        if let Some(&prev_span) = seen_consts.get(&c.name) {
            diags.push(
                Diagnostic::error(
                    "E0309",
                    format!("duplicate constant declaration `{}`", c.name),
                    c.span,
                )
                .with_label(Label::secondary(prev_span, "first declared here")),
            );
        } else {
            seen_consts.insert(c.name.clone(), c.span);
        }
    }

    // Fixed-point evaluation over constants
    for _ in 0..=const_items.len().min(16) {
        let mut progress = false;
        for c in &const_items {
            if const_types.contains_key(&c.name) {
                continue;
            }
            match &c.value {
                Expr::StringLit(_, _) => {
                    const_types.insert(c.name.clone(), Ty::StringTy);
                    progress = true;
                }
                Expr::BoolLit(_, _) => {
                    const_types.insert(c.name.clone(), Ty::Bool);
                    progress = true;
                }
                _ => {
                    if let Some(iv) = eval_const_int(&c.value, &const_ints) {
                        const_ints.insert(c.name.clone(), iv);
                        if iv >= 0 {
                            consts.insert(c.name.clone(), iv as usize);
                        }
                        const_types.insert(c.name.clone(), Ty::Int);
                        progress = true;
                    } else if let Some(fv) = eval_const_float(&c.value, &const_ints, &const_floats) {
                        const_floats.insert(c.name.clone(), fv);
                        const_types.insert(c.name.clone(), Ty::Float64);
                        progress = true;
                    }
                }
            }
        }
        if !progress {
            break;
        }
    }
    for c in &const_items {
        if !const_types.contains_key(&c.name) {
            let ty = c
                .ty
                .as_ref()
                .map(|te| resolve_type(te, &consts, &mut diags, c.span))
                .unwrap_or(Ty::Int);
            const_types.insert(c.name.clone(), ty);
        } else if let Some(te) = &c.ty {
            let declared_ty = resolve_type(te, &consts, &mut diags, c.span);
            let actual_ty = &const_types[&c.name];
            if !types_compatible(&declared_ty, actual_ty) {
                diags.push(Diagnostic::error(
                    "E0310",
                    format!(
                        "constant `{}` declared as `{}` but initialized with `{}`",
                        c.name, declared_ty, actual_ty
                    ),
                    c.span,
                ));
            }
        }
    }

    // 1b. Collect struct definitions and check duplicate struct / field names
    let mut seen_structs: HashMap<String, Span> = HashMap::new();
    for item in &ast.items {
        if let TopLevelDecl::Struct(s) = item {
            if let Some(&prev_span) = seen_structs.get(&s.name) {
                diags.push(
                    Diagnostic::error(
                        "E0309",
                        format!("duplicate struct declaration `{}`", s.name),
                        s.span,
                    )
                    .with_label(Label::secondary(prev_span, "first declared here")),
                );
                continue;
            }
            seen_structs.insert(s.name.clone(), s.span);
            let mut fields = Vec::new();
            let mut seen_fields: HashMap<String, Span> = HashMap::new();
            for f in &s.fields {
                if let Some(&prev_f) = seen_fields.get(&f.name) {
                    diags.push(
                        Diagnostic::error(
                            "E0309",
                            format!("duplicate field `{}` in struct `{}`", f.name, s.name),
                            f.span,
                        )
                        .with_label(Label::secondary(prev_f, "first declared here")),
                    );
                    continue;
                }
                seen_fields.insert(f.name.clone(), f.span);
                let fty = resolve_type(&f.ty, &consts, &mut diags, f.span);
                fields.push((f.name.clone(), fty));
            }
            structs.insert(s.name.clone(), fields);
        }
    }

    // 1c. Collect interface definitions for structural satisfaction checking (E0315)
    let mut interfaces: HashMap<String, Vec<(String, Vec<Ty>, Ty)>> = HashMap::new();
    for item in &ast.items {
        if let TopLevelDecl::Interface(iface) = item {
            let mut methods = Vec::new();
            for m in &iface.methods {
                let mparams = m
                    .params
                    .iter()
                    .map(|p| resolve_type(p, &consts, &mut diags, m.span))
                    .collect();
                let mret = m
                    .ret_ty
                    .as_ref()
                    .map(|r| resolve_type(r, &consts, &mut diags, m.span))
                    .unwrap_or(Ty::Void);
                methods.push((m.name.clone(), mparams, mret));
            }
            interfaces.insert(iface.name.clone(), methods);
        }
    }

    // 2. Collect top-level function signatures and detect duplicate declarations
    let mut seen_funcs: HashMap<String, Span> = HashMap::new();
    for item in &ast.items {
        if let TopLevelDecl::Func(f) = item {
            if let Some(&prev_span) = seen_funcs.get(&f.name) {
                diags.push(
                    Diagnostic::error(
                        "E0309",
                        format!("duplicate function declaration `{}`", f.name),
                        f.span,
                    )
                    .with_label(Label::secondary(prev_span, "first declared here")),
                );
            } else {
                seen_funcs.insert(f.name.clone(), f.span);
            }
            let mut params = Vec::new();
            let mut seen_params: HashMap<String, Span> = HashMap::new();
            for p in &f.params {
                if let Some(&prev_p) = seen_params.get(&p.name) {
                    diags.push(
                        Diagnostic::error(
                            "E0309",
                            format!("duplicate parameter `{}` in function `{}`", p.name, f.name),
                            p.span,
                        )
                        .with_label(Label::secondary(prev_p, "first declared here")),
                    );
                } else {
                    seen_params.insert(p.name.clone(), p.span);
                }
                let ty = resolve_type(&p.ty, &consts, &mut diags, p.span);
                params.push((p.name.clone(), ty));
            }
            let ret_ty = f
                .ret_ty
                .as_ref()
                .map(|t| resolve_type(t, &consts, &mut diags, f.span))
                .unwrap_or(Ty::Void);
            funcs.insert(
                f.name.clone(),
                FuncSig {
                    name: f.name.clone(),
                    params,
                    purity: f.purity,
                    ret_ty,
                    span: f.span,
                    is_builtin: false,
                },
            );
            func_decls.insert(f.name.clone(), f);
        }
    }

    // 3. Check each function body (Types, Scopes, Purity, Aliasing, CFG Ancilla Lifecycle, Conjugation Guard)
    for item in &ast.items {
        if let TopLevelDecl::Func(f) = item {
            let sig_ret = funcs
                .get(&f.name)
                .map(|s| s.ret_ty.clone())
                .unwrap_or(Ty::Void);
            let mut checker = FuncChecker {
                func: f,
                ret_ty: sig_ret,
                consts: &consts,
                const_types: &const_types,
                structs: &structs,
                interfaces: &interfaces,
                funcs: &funcs,
                func_decls: &func_decls,
                scopes: vec![HashMap::new()],
                active_conjugations: Vec::new(),
                diags: &mut diags,
            };
            checker.check();
        }
    }

    (
        HirModule {
            package: ast.package.clone(),
            consts,
            const_ints,
            const_floats,
            const_types,
            structs,
            funcs,
            ast: ast.clone(),
        },
        diags,
    )
}

fn builtin_gate_signatures() -> HashMap<String, FuncSig> {
    let mut m = HashMap::new();
    let dummy = Span::dummy();

    let mut add = |name: &str, params: Vec<(&str, Ty)>, purity: PurityMod, ret_ty: Ty| {
        m.insert(
            name.to_owned(),
            FuncSig {
                name: name.to_owned(),
                params: params.into_iter().map(|(n, t)| (n.to_owned(), t)).collect(),
                purity,
                ret_ty,
                span: dummy,
                is_builtin: true,
            },
        );
    };

    // qfree reversible basis-permutation gates
    for g in ["X", "NOT"] {
        add(g, vec![("q", Ty::Qubit)], PurityMod::QFree, Ty::Void);
    }
    for g in ["CX", "CNOT", "Swap", "SWAP"] {
        add(g, vec![("q0", Ty::Qubit), ("q1", Ty::Qubit)], PurityMod::QFree, Ty::Void);
    }
    for g in ["CCX", "Toffoli"] {
        add(
            g,
            vec![("c0", Ty::Qubit), ("c1", Ty::Qubit), ("target", Ty::Qubit)],
            PurityMod::QFree,
            Ty::Void,
        );
    }

    // Unitary single-qubit superposition / phase gates
    for g in ["H", "Y", "Z", "S", "Sdg", "T", "Tdg"] {
        add(g, vec![("q", Ty::Qubit)], PurityMod::Unitary, Ty::Void);
    }
    add("CZ", vec![("c", Ty::Qubit), ("t", Ty::Qubit)], PurityMod::Unitary, Ty::Void);

    // Parameterized unitary rotation gates
    for g in ["Rx", "Ry", "Rz", "Phase", "P"] {
        add(g, vec![("theta", Ty::Float64), ("q", Ty::Qubit)], PurityMod::Unitary, Ty::Void);
    }
    for g in ["CP", "CRz"] {
        add(
            g,
            vec![("theta", Ty::Float64), ("ctrl", Ty::Qubit), ("target", Ty::Qubit)],
            PurityMod::Unitary,
            Ty::Void,
        );
    }

    // Reversible arithmetic intrinsics (polymorphic width checked in `check_builtin_call`)
    for g in ["CuccaroAdd", "CuccaroSub"] {
        add(g, vec![("a", Ty::QInt(0)), ("b", Ty::QInt(0))], PurityMod::QFree, Ty::Void);
    }
    for g in ["DraperAdd", "DraperSub"] {
        add(g, vec![("a", Ty::QInt(0)), ("b", Ty::QInt(0))], PurityMod::Unitary, Ty::Void);
    }

    add("reset", vec![("q", Ty::Qubit)], PurityMod::Hybrid, Ty::Void);

    // Classical & Hybrid Built-in Functions (including type conversions & math/complex/map helpers)
    add("len", vec![("v", Ty::Error)], PurityMod::QFree, Ty::Int);
    add("append", vec![("s", Ty::Error), ("v", Ty::Error)], PurityMod::QFree, Ty::Error);
    add("delete", Vec::new(), PurityMod::QFree, Ty::Void);
    add("int", Vec::new(), PurityMod::QFree, Ty::Int);
    add("int32", Vec::new(), PurityMod::QFree, Ty::Int32);
    add("int64", Vec::new(), PurityMod::QFree, Ty::Int64);
    add("uint", Vec::new(), PurityMod::QFree, Ty::Uint);
    add("uint64", Vec::new(), PurityMod::QFree, Ty::Uint64);
    add("byte", Vec::new(), PurityMod::QFree, Ty::Byte);
    add("rune", Vec::new(), PurityMod::QFree, Ty::Rune);
    add("float32", Vec::new(), PurityMod::QFree, Ty::Float32);
    add("float64", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("string", Vec::new(), PurityMod::QFree, Ty::StringTy);
    add("bool", Vec::new(), PurityMod::QFree, Ty::Bool);
    add("complex", Vec::new(), PurityMod::QFree, Ty::Complex128);
    add("real", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("imag", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("sin", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("cos", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("tan", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("sqrt", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("abs", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("pow", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("exp", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("log", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("atan2", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("floor", Vec::new(), PurityMod::QFree, Ty::Float64);
    add("ceil", Vec::new(), PurityMod::QFree, Ty::Float64);

    for (name, ret) in [
        ("int_to_str", Ty::StringTy),
        ("float_to_str", Ty::StringTy),
        ("char_at", Ty::StringTy),
        ("from_byte", Ty::StringTy),
        ("substr", Ty::StringTy),
        ("trim", Ty::StringTy),
        ("join", Ty::StringTy),
        ("replace", Ty::StringTy),
        ("str_to_int", Ty::Int),
        ("byte_at", Ty::Int),
        ("ord", Ty::Int),
        ("contains", Ty::Bool),
        ("starts_with", Ty::Bool),
        ("ends_with", Ty::Bool),
        ("split", Ty::Slice(Box::new(Ty::StringTy))),
        ("str_to_lower", Ty::StringTy),
        ("str_to_upper", Ty::StringTy),
        ("str_index_of", Ty::Int),
        ("crypto_sha256", Ty::StringTy),
        ("crypto_hmac_sha256", Ty::StringTy),
        ("crypto_base64_encode", Ty::StringTy),
        ("crypto_base64_decode", Ty::StringTy),
    ] {
        add(name, Vec::new(), PurityMod::QFree, ret);
    }

    for (name, ret) in [
        ("print", Ty::Void),
        ("println", Ty::Void),
        ("eprintln", Ty::Void),
        ("format", Ty::StringTy),
        ("read_file", Ty::StringTy),
        ("write_file", Ty::Bool),
        ("args", Ty::Slice(Box::new(Ty::StringTy))),
        ("assert", Ty::Void),
        ("assert_eq", Ty::Void),
        ("prob_zero", Ty::Float64),
        ("prob_basis", Ty::Float64),
        ("peek_uint", Ty::Int),
        ("gc_collect", Ty::Int),
        ("gc_live_objects", Ty::Int),
        ("gc_total_swept", Ty::Int),
        ("gc_live_bytes", Ty::Int),
        ("qpool_recycled_count", Ty::Int),
        ("qpool_peak_qubits", Ty::Int),
        ("exit", Ty::Void),
        // Hybrid TCP / TLS / HTTP networking intrinsics (forbidden in `unitary`/`qfree`)
        ("net_dial", Ty::Int),
        ("net_dial_tls", Ty::Int),
        ("net_listen", Ty::Int),
        ("net_listen_tls", Ty::Int),
        ("net_local_addr", Ty::StringTy),
        ("net_accept", Ty::Int),
        ("net_read", Ty::StringTy),
        ("net_read_all", Ty::StringTy),
        ("net_write", Ty::Int),
        ("net_close", Ty::Bool),
        ("net_last_error", Ty::StringTy),
        ("http_request_raw", Ty::Slice(Box::new(Ty::StringTy))),
        // Concurrency & error handling intrinsics (`hybrid` only)
        ("close", Ty::Void),
        ("panic", Ty::Void),
        ("recover", Ty::StringTy),
        // System OS, Time & Random intrinsics (`hybrid` only)
        ("os_getenv", Ty::StringTy),
        ("os_setenv", Ty::Bool),
        ("os_cwd", Ty::StringTy),
        ("os_mkdir_all", Ty::Bool),
        ("os_remove", Ty::Bool),
        ("os_file_exists", Ty::Bool),
        ("os_read_dir", Ty::Slice(Box::new(Ty::StringTy))),
        ("os_exec", Ty::Slice(Box::new(Ty::StringTy))),
        ("time_now_ms", Ty::Int),
        ("time_now_ns", Ty::Int),
        ("time_sleep_ms", Ty::Void),
        ("crypto_random_hex", Ty::StringTy),
    ] {
        add(name, Vec::new(), PurityMod::Hybrid, ret);
    }

    m
}

pub fn resolve_type(
    te: &TypeExpr,
    consts: &HashMap<String, usize>,
    diags: &mut Vec<Diagnostic>,
    span: Span,
) -> Ty {
    match te {
        TypeExpr::Bool => Ty::Bool,
        TypeExpr::Int => Ty::Int,
        TypeExpr::Int32 => Ty::Int32,
        TypeExpr::Int64 => Ty::Int64,
        TypeExpr::Uint => Ty::Uint,
        TypeExpr::Uint64 => Ty::Uint64,
        TypeExpr::Byte => Ty::Byte,
        TypeExpr::Rune => Ty::Rune,
        TypeExpr::Float32 => Ty::Float32,
        TypeExpr::Float64 => Ty::Float64,
        TypeExpr::Complex128 => Ty::Complex128,
        TypeExpr::StringTy => Ty::StringTy,
        TypeExpr::Qubit => Ty::Qubit,
        TypeExpr::QReg(c) => Ty::QReg(resolve_const(c, consts, diags, span)),
        TypeExpr::QInt(c) => Ty::QInt(resolve_const(c, consts, diags, span)),
        TypeExpr::QFixed(c1, c2) => {
            let n = resolve_const(c1, consts, diags, span);
            let m = resolve_const(c2, consts, diags, span);
            Ty::QFixed(n, m)
        }
        TypeExpr::Array(c, inner) => {
            let n = resolve_const(c, consts, diags, span);
            Ty::Array(n, Box::new(resolve_type(inner, consts, diags, span)))
        }
        TypeExpr::Slice(inner) => Ty::Slice(Box::new(resolve_type(inner, consts, diags, span))),
        TypeExpr::Map(k, v) => Ty::Map(
            Box::new(resolve_type(k, consts, diags, span)),
            Box::new(resolve_type(v, consts, diags, span)),
        ),
        TypeExpr::Chan(inner) => Ty::Chan(Box::new(resolve_type(inner, consts, diags, span))),
        TypeExpr::Tuple(ts) => Ty::Tuple(
            ts.iter()
                .map(|t| resolve_type(t, consts, diags, span))
                .collect(),
        ),
        TypeExpr::Func {
            params,
            purity,
            ret_ty,
        } => Ty::Func {
            params: params
                .iter()
                .map(|p| resolve_type(p, consts, diags, span))
                .collect(),
            purity: *purity,
            ret_ty: Box::new(
                ret_ty
                    .as_ref()
                    .map(|r| resolve_type(r, consts, diags, span))
                    .unwrap_or(Ty::Void),
            ),
        },
        TypeExpr::Named(s) => Ty::Struct(s.clone()),
    }
}

fn resolve_const(
    c: &ConstExpr,
    consts: &HashMap<String, usize>,
    diags: &mut Vec<Diagnostic>,
    span: Span,
) -> usize {
    match c.resolve_static(consts) {
        Some(n) => n,
        None => {
            diags.push(Diagnostic::error(
                "E0300",
                format!("unresolved compile-time constant `{}`", c),
                span,
            ));
            1
        }
    }
}

fn is_diagonal_gate(name: &str) -> bool {
    matches!(name, "Z" | "S" | "Sdg" | "T" | "Tdg" | "Rz" | "Phase" | "P" | "CP" | "CRz")
}

type InterfaceMethodSig = (String, Vec<Ty>, Ty);

struct FuncChecker<'a> {
    func: &'a FuncDecl,
    ret_ty: Ty,
    consts: &'a HashMap<String, usize>,
    const_types: &'a HashMap<String, Ty>,
    structs: &'a HashMap<String, Vec<(String, Ty)>>,
    interfaces: &'a HashMap<String, Vec<InterfaceMethodSig>>,
    funcs: &'a HashMap<String, FuncSig>,
    func_decls: &'a HashMap<String, &'a FuncDecl>,
    scopes: Vec<HashMap<String, VarInfo>>,
    active_conjugations: Vec<ActiveConjugation>,
    diags: &'a mut Vec<Diagnostic>,
}

impl<'a> FuncChecker<'a> {
    fn lookup_var(&self, name: &str) -> Option<&VarInfo> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn lookup_var_mut(&mut self, name: &str) -> Option<&mut VarInfo> {
        for scope in self.scopes.iter_mut().rev() {
            if let Some(v) = scope.get_mut(name) {
                return Some(v);
            }
        }
        None
    }

    fn declare_var(&mut self, info: VarInfo) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(info.name.clone(), info);
        }
    }

    fn check_assignable(&mut self, expected: &Ty, actual: &Ty, span: Span, err_code: &str, msg: String) {
        if types_compatible(expected, actual) {
            return;
        }
        if let (Ty::Struct(iname), Ty::Struct(sname)) = (expected, actual) {
            if let Some(req_methods) = self.interfaces.get(iname) {
                for (mname, mparams, mret) in req_methods {
                    let mangled = format!("{}__{}", sname, mname);
                    let Some(sig) = self.funcs.get(&mangled) else {
                        self.diags.push(Diagnostic::error(
                            "E0315",
                            format!(
                                "InterfaceNotSatisfied: struct `{}` does not implement interface `{}` (missing method `{}`)",
                                sname, iname, mname
                            ),
                            span,
                        ));
                        return;
                    };
                    // Receiver is param 0; remaining params must match interface signature
                    let impl_params = if sig.params.is_empty() {
                        &[][..]
                    } else {
                        &sig.params[1..]
                    };
                    if impl_params.len() != mparams.len()
                        || !impl_params
                            .iter()
                            .zip(mparams.iter())
                            .all(|((_, a), b)| types_compatible(b, a))
                        || !types_compatible(mret, &sig.ret_ty)
                    {
                        self.diags.push(Diagnostic::error(
                            "E0315",
                            format!(
                                "InterfaceNotSatisfied: method `{}.{}` signature does not match interface `{}`",
                                sname, mname, iname
                            ),
                            span,
                        ));
                        return;
                    }
                }
                return;
            }
        }
        self.diags.push(Diagnostic::error(err_code, msg, span));
    }

    fn check(&mut self) {
        for p in &self.func.params {
            let ty = resolve_type(&p.ty, self.consts, self.diags, p.span);
            if let Ty::Struct(ref sname) = ty {
                if !self.structs.contains_key(sname) && !self.interfaces.contains_key(sname) {
                    self.diags.push(Diagnostic::error(
                        "E0307",
                        format!("unknown type `{}` in parameter `{}`", sname, p.name),
                        p.span,
                    ));
                }
            }
            self.declare_var(VarInfo {
                name: p.name.clone(),
                ty,
                is_param: true,
                is_local_qalloc: false,
                state: QubitState::Active,
                has_defer_uncompute: false,
                decl_span: p.span,
            });
        }

        let always_returns = self.check_block(&self.func.body, &[], false);

        // Check non-void functions return a value on all control-flow paths
        if !matches!(self.ret_ty, Ty::Void | Ty::Error) && !always_returns {
            self.diags.push(Diagnostic::error(
                "E0312",
                format!(
                    "function `{}` declares return type `{}` but not all control-flow paths return a value",
                    self.func.name, self.ret_ty
                ),
                self.func.span,
            ));
        }

        // Check top-level scope ancillas
        let root_scope = self.scopes.pop().unwrap_or_default();
        self.check_scope_exit_ancillas(&root_scope);
    }

    fn check_scope_exit_ancillas(&mut self, scope: &HashMap<String, VarInfo>) {
        if !matches!(self.func.purity, PurityMod::Unitary | PurityMod::QFree) {
            return;
        }
        for var in scope.values() {
            if var.is_local_qalloc
                && var.state == QubitState::Active
                && !var.has_defer_uncompute
            {
                self.diags.push(
                    Diagnostic::error(
                        "E0401",
                        format!(
                            "EntangledAncillaLeak: local quantum variable `{}` is in `Active` state at exit of `{}` function `{}`",
                            var.name, self.func.purity, self.func.name
                        ),
                        var.decl_span,
                    )
                    .with_note(format!(
                        "uncompute `{0}` back to |0> using `defer adj <Oracle>(...) -> {0}` or return it",
                        var.name
                    ))
                    .with_suggestion(Suggestion::new(
                        var.decl_span,
                        format!("defer adj Oracle(..., {0}) -> {0}", var.name),
                        format!("add `defer adj` to uncompute `{}` before scope exit", var.name),
                    )),
                );
            }
        }
    }

    /// Checks a block of statements, returning `true` if control flow unconditionally returns.
    fn check_block(
        &mut self,
        block: &Block,
        enclosing_ctrls: &[QuantumBorrow],
        push_new_scope: bool,
    ) -> bool {
        if push_new_scope {
            self.scopes.push(HashMap::new());
        }
        let prev_conj_len = self.active_conjugations.len();
        let mut always_returns = false;
        let stmts = &block.stmts;

        // Track when active conjugations expire (at the last statement referencing `target`, matching MIR Pass 3.1)
        let mut conj_end_indices: Vec<(usize, usize)> = Vec::new(); // (conj_idx, end_stmt_idx)

        for (idx, stmt) in stmts.iter().enumerate() {
            // Expire any conjugation whose active action region ended before `idx`
            while let Some(&(cidx, end_idx)) = conj_end_indices.last() {
                if idx >= end_idx && self.active_conjugations.len() > cidx {
                    self.active_conjugations.truncate(cidx);
                    conj_end_indices.pop();
                } else {
                    break;
                }
            }

            if let Stmt::DeferAdj { call, target, span } = stmt {
                let cidx = self.active_conjugations.len();
                let end_idx = if let Some(tname) = target {
                    stmts[idx + 1..]
                        .iter()
                        .rposition(|s| stmt_refs_ident(s, tname))
                        .map(|rel| idx + 1 + rel + 1)
                        .unwrap_or(stmts.len())
                } else {
                    stmts.len()
                };
                self.check_defer_adj(call, target.as_deref(), *span, enclosing_ctrls);
                if self.active_conjugations.len() > cidx {
                    conj_end_indices.push((cidx, end_idx));
                }
                continue;
            }

            if self.check_stmt(stmt, enclosing_ctrls) {
                always_returns = true;
            }
        }

        self.active_conjugations.truncate(prev_conj_len);
        if push_new_scope {
            if let Some(scope) = self.scopes.pop() {
                self.check_scope_exit_ancillas(&scope);
            }
        }
        always_returns
    }

    fn check_defer_adj(
        &mut self,
        call: &Expr,
        target: Option<&str>,
        span: Span,
        enclosing_ctrls: &[QuantumBorrow],
    ) {
        self.check_expr(call, enclosing_ctrls);
        let mut callee_name = String::new();
        let mut input_borrows: Vec<QuantumBorrow> = Vec::new();
        let mut is_qfree_compute = false;

        if let Expr::Call { callee, args, .. } = call {
            callee_name = callee.clone();
            if let Some(sig) = self.funcs.get(callee) {
                if sig.purity == PurityMod::Hybrid {
                    self.diags.push(Diagnostic::error(
                        "E0313",
                        format!(
                            "cannot use `defer adj` on non-unitary hybrid function `{}`",
                            callee
                        ),
                        span,
                    ));
                }
                is_qfree_compute = sig.purity == PurityMod::QFree;
            }

            // Collect exact input borrows read by `Compute(...)` (excluding the ancilla `target` itself)
            for (arg_idx, arg) in args.iter().enumerate() {
                if let Some(b) = self.extract_borrow(arg) {
                    if target == Some(b.var.as_str()) {
                        continue;
                    }
                    // Refine to exact sub-wires accessed inside user function if possible
                    if let Some(fdecl) = self.func_decls.get(callee).copied() {
                        if let Some(param) = fdecl.params.get(arg_idx) {
                            let param_wires = collect_param_static_indices(&fdecl.body, &param.name);
                            if !param_wires.is_empty() {
                                for wi in param_wires {
                                    input_borrows.push(QuantumBorrow {
                                        var: b.var.clone(),
                                        range: BorrowRange::Static(wi, wi + 1),
                                        span: b.span,
                                    });
                                }
                                continue;
                            }
                        }
                    }
                    input_borrows.push(b);
                }
            }
        }

        if let Some(tname) = target {
            if let Some(v) = self.lookup_var_mut(tname) {
                v.has_defer_uncompute = true;
                v.state = QubitState::Zeroed;
            } else {
                self.diags.push(Diagnostic::error(
                    "E0304",
                    format!("undeclared target `{}` in `defer adj` statement", tname),
                    span,
                ));
            }
        } else if let Expr::Call { args, .. } = call {
            if let Some(Expr::Ident(last_name, _)) = args.last() {
                if let Some(v) = self.lookup_var_mut(last_name) {
                    if v.is_local_qalloc {
                        v.has_defer_uncompute = true;
                        v.state = QubitState::Zeroed;
                    }
                }
            }
        }

        if !input_borrows.is_empty() {
            self.active_conjugations.push(ActiveConjugation {
                callee: callee_name,
                input_borrows,
                target: target.map(str::to_owned),
                is_qfree_compute,
                span,
            });
        }
    }

    fn check_active_conjugation_mutation(
        &mut self,
        op_name: &str,
        mutated_borrows: &[QuantumBorrow],
        is_measure: bool,
    ) {
        if self.active_conjugations.is_empty() || mutated_borrows.is_empty() {
            return;
        }
        let mut violations: Vec<(Span, Span, String, String)> = Vec::new();
        for conj in &self.active_conjugations {
            // Diagonal gates commute with `qfree` basis-preserving compute oracles
            if !is_measure && conj.is_qfree_compute && is_diagonal_gate(op_name) {
                continue;
            }
            for mb in mutated_borrows {
                if conj.target.as_deref() == Some(mb.var.as_str()) {
                    continue;
                }
                for ib in &conj.input_borrows {
                    if mb.overlaps(ib) {
                        violations.push((
                            mb.span,
                            conj.span,
                            mb.var.clone(),
                            conj.callee.clone(),
                        ));
                    }
                }
            }
        }
        for (mspan, cspan, var_name, callee) in violations {
            self.diags.push(
                Diagnostic::error(
                    "E0404",
                    format!(
                        "ActiveConjugationMutation: `{}` mutates input quantum register `{}` while `defer adj {}` is active",
                        op_name, var_name, callee
                    ),
                    mspan,
                )
                .with_label(Label::secondary(
                    cspan,
                    format!("`defer adj {}` relies on `{}` remaining invariant until uncomputation", callee, var_name),
                ))
                .with_note("mutating compute inputs before uncomputation corrupts ancilla disentanglement"),
            );
        }
    }

    fn check_linear_copy(&mut self, expr: &Expr) {
        match expr {
            Expr::Ident(src_var, id_span) => {
                if let Some(vinfo) = self.lookup_var(src_var).cloned() {
                    if vinfo.ty.is_quantum_with(self.structs) {
                        self.diags.push(
                            Diagnostic::error(
                                "E0402",
                                format!(
                                    "LinearTypeCopy: cannot copy quantum linear variable `{}` of type `{}`",
                                    src_var, vinfo.ty
                                ),
                                *id_span,
                            )
                            .with_label(Label::secondary(
                                vinfo.decl_span,
                                format!("`{}` declared here as linear quantum resource", src_var),
                            ))
                            .with_note("quantum types obey the No-Cloning Theorem and must be mutated in-place"),
                        );
                    }
                }
            }
            Expr::Index { base, span, .. } | Expr::Slice { base, span, .. } => {
                if self.expr_touches_quantum(base) {
                    self.diags.push(
                        Diagnostic::error(
                            "E0402",
                            "LinearTypeCopy: cannot copy a qubit or quantum register slice by value",
                            *span,
                        )
                        .with_note("pass qubit slices directly to gates or functions instead of copying them"),
                    );
                }
            }
            _ => {}
        }
    }

    fn check_stmt(&mut self, stmt: &Stmt, enclosing_ctrls: &[QuantumBorrow]) -> bool {
        match stmt {
            Stmt::Decl {
                name,
                ty,
                init,
                span,
            } => {
                self.check_linear_copy(init);

                let inferred_ty = self.check_expr(init, enclosing_ctrls);
                let final_ty = if let Some(te) = ty {
                    let resolved = resolve_type(te, self.consts, self.diags, *span);
                    if !types_compatible(&resolved, &inferred_ty) {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!(
                                "type mismatch in declaration of `{}`: expected `{}`, found `{}`",
                                name, resolved, inferred_ty
                            ),
                            *span,
                        ));
                    }
                    resolved
                } else {
                    inferred_ty
                };

                let is_q = final_ty.is_quantum_with(self.structs);
                let is_local_qalloc = matches!(init, Expr::QAlloc { .. })
                    || (is_q && matches!(init, Expr::Call { .. }));
                let initial_state = if matches!(init, Expr::QAlloc { .. }) {
                    QubitState::Zeroed
                } else if is_q {
                    QubitState::Active
                } else {
                    QubitState::Unallocated
                };

                self.declare_var(VarInfo {
                    name: name.clone(),
                    ty: final_ty,
                    is_param: false,
                    is_local_qalloc,
                    state: initial_state,
                    has_defer_uncompute: false,
                    decl_span: *span,
                });
                false
            }
            Stmt::Assign {
                target,
                value,
                span,
            } => {
                let addressable = matches!(
                    target,
                    Expr::Ident(_, _) | Expr::Index { .. } | Expr::FieldAccess { .. }
                );
                if !addressable {
                    self.diags.push(Diagnostic::error(
                        "E0314",
                        "invalid assignment target: left-hand side is not addressable",
                        target.span(),
                    ));
                }
                let lhs_ty = self.check_expr(target, enclosing_ctrls);
                let rhs_ty = self.check_expr(value, enclosing_ctrls);

                // Disallow copying a quantum value via `q2 = q1` unless it's in-place reversible arithmetic `a += b`
                let is_quantum_inplace_arith = lhs_ty.is_quantum_register()
                    && matches!(
                        value,
                        Expr::Binary {
                            op: BinOp::Add | BinOp::Sub | BinOp::BitXor,
                            ..
                        }
                    );
                if lhs_ty.is_quantum_with(self.structs) && !is_quantum_inplace_arith {
                    self.check_linear_copy(value);
                }

                if !types_compatible(&lhs_ty, &rhs_ty) {
                    self.diags.push(Diagnostic::error(
                        "E0310",
                        format!(
                            "type mismatch in assignment: cannot assign `{}` to `{}`",
                            rhs_ty, lhs_ty
                        ),
                        *span,
                    ));
                }

                if lhs_ty.is_quantum_with(self.structs) {
                    if let Some(b) = self.extract_borrow(target) {
                        self.check_active_conjugation_mutation("assign", std::slice::from_ref(&b), false);
                        if let Some(v) = self.lookup_var_mut(&b.var) {
                            v.state = QubitState::Active;
                        }
                    }
                }
                false
            }
            Stmt::DeferAdj { call, target, span } => {
                self.check_defer_adj(call, target.as_deref(), *span, enclosing_ctrls);
                false
            }
            Stmt::Go { call, span } => {
                if self.func.purity != PurityMod::Hybrid {
                    let code = if self.func.purity == PurityMod::QFree {
                        "E0301"
                    } else {
                        "E0303"
                    };
                    self.diags.push(Diagnostic::error(
                        code,
                        format!(
                            "cannot spawn goroutine `go` inside `{}` function `{}`",
                            self.func.purity, self.func.name
                        ),
                        *span,
                    ));
                }
                // Quantum Thread Escape invariant (E0405): forbid passing linear quantum values into `go`
                if let Expr::Call { args, .. } | Expr::MethodCall { args, .. } = call {
                    for arg in args {
                        let aty = self.check_expr(arg, &[]);
                        if aty.is_quantum_with(self.structs) {
                            self.diags.push(Diagnostic::error(
                                "E0405",
                                format!(
                                    "QuantumThreadEscape: cannot pass linear quantum value of type `{}` to `go` goroutine",
                                    aty
                                ),
                                arg.span(),
                            ));
                        }
                    }
                }
                self.check_expr(call, enclosing_ctrls);
                false
            }
            Stmt::ChanSend { chan, value, span } => {
                if self.func.purity != PurityMod::Hybrid {
                    let code = if self.func.purity == PurityMod::QFree {
                        "E0301"
                    } else {
                        "E0303"
                    };
                    self.diags.push(Diagnostic::error(
                        code,
                        format!(
                            "cannot send on channel inside `{}` function `{}`",
                            self.func.purity, self.func.name
                        ),
                        *span,
                    ));
                }
                let cty = self.check_expr(chan, enclosing_ctrls);
                let vty = self.check_expr(value, enclosing_ctrls);
                if vty.is_quantum_with(self.structs) {
                    self.diags.push(Diagnostic::error(
                        "E0405",
                        format!(
                            "QuantumThreadEscape: cannot send linear quantum type `{}` across a channel",
                            vty
                        ),
                        value.span(),
                    ));
                }
                match cty {
                    Ty::Chan(elem) => {
                        self.check_assignable(
                            &elem,
                            &vty,
                            value.span(),
                            "E0310",
                            format!(
                                "channel send type mismatch: cannot send `{}` on `chan {}`",
                                vty, elem
                            ),
                        );
                    }
                    Ty::Error => {}
                    other => {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("cannot send to non-channel type `{}`", other),
                            chan.span(),
                        ));
                    }
                }
                false
            }
            Stmt::Select {
                cases,
                default_block,
                span,
            } => {
                if self.func.purity != PurityMod::Hybrid {
                    let code = if self.func.purity == PurityMod::QFree {
                        "E0301"
                    } else {
                        "E0303"
                    };
                    self.diags.push(Diagnostic::error(
                        code,
                        format!(
                            "cannot use `select` inside `{}` function `{}`",
                            self.func.purity, self.func.name
                        ),
                        *span,
                    ));
                }
                for c in cases {
                    self.scopes.push(HashMap::new());
                    match &c.kind {
                        qgo_syntax::SelectCaseKind::Recv { var, chan } => {
                            let cty = self.check_expr(chan, enclosing_ctrls);
                            let elem_ty = match cty {
                                Ty::Chan(e) => *e,
                                _ => Ty::Error,
                            };
                            if let Some(vn) = var {
                                if vn != "_" {
                                    self.declare_var(VarInfo {
                                        name: vn.clone(),
                                        ty: elem_ty,
                                        is_param: false,
                                        is_local_qalloc: false,
                                        state: QubitState::Unallocated,
                                        has_defer_uncompute: false,
                                        decl_span: c.span,
                                    });
                                }
                            }
                        }
                        qgo_syntax::SelectCaseKind::Send { chan, value } => {
                            let _ = self.check_expr(chan, enclosing_ctrls);
                            let _ = self.check_expr(value, enclosing_ctrls);
                        }
                    }
                    for s in &c.body {
                        self.check_stmt(s, enclosing_ctrls);
                    }
                    self.scopes.pop();
                }
                if let Some(def) = default_block {
                    self.scopes.push(HashMap::new());
                    for s in def {
                        self.check_stmt(s, enclosing_ctrls);
                    }
                    self.scopes.pop();
                }
                false
            }
            Stmt::QuantumMod { kind, body, span } => {
                // Verify the modified statement is unitary/qfree (no measure/reset/hybrid calls)
                self.verify_unitary_modifiable_stmt(body, kind, *span);

                let mut combined_ctrls = enclosing_ctrls.to_vec();
                if let ModKind::Ctrl(ctrl_exprs) = kind {
                    for ce in ctrl_exprs {
                        // Support negative control `ctrl(!c)` where `!` acts on a quantum wire
                        let inner_ce = match ce {
                            Expr::Unary { op: UnOp::Not, expr, .. } => expr.as_ref(),
                            other => other,
                        };
                        let cty = self.check_expr(inner_ce, &[]);
                        if !matches!(cty, Ty::Error) && !cty.is_quantum() {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("`ctrl(...)` requires quantum control wire(s), found `{}`", cty),
                                ce.span(),
                            ));
                        }
                        if let Some(b) = self.extract_borrow(inner_ce) {
                            for prev in &combined_ctrls {
                                if b.overlaps(prev) {
                                    self.diags.push(
                                        Diagnostic::error(
                                            "E0400",
                                            format!(
                                                "QuantumAliasingViolation: control qubit `{}` overlaps with existing control on `{}`",
                                                b.var, prev.var
                                            ),
                                            *span,
                                        )
                                        .with_label(Label::secondary(prev.span, "first borrowed as control here")),
                                    );
                                }
                            }
                            combined_ctrls.push(b);
                        }
                    }
                }
                self.check_stmt(body, &combined_ctrls)
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                let cond_ty = self.check_expr(cond, enclosing_ctrls);
                if !matches!(cond_ty, Ty::Bool | Ty::Error) {
                    self.diags.push(Diagnostic::error(
                        "E0310",
                        format!("`if` condition must be `bool`, found `{}`", cond_ty),
                        cond.span(),
                    ));
                }

                // CFG branch-sensitive state join for ancilla liveness!
                let pre_scopes = self.scopes.clone();
                let then_ret = self.check_block(then_block, enclosing_ctrls, true);
                let post_then_scopes = self.scopes.clone();

                let else_ret = if let Some(eb) = else_block {
                    self.scopes = pre_scopes;
                    let r = self.check_block(eb, enclosing_ctrls, true);
                    self.join_scopes(&post_then_scopes);
                    r
                } else {
                    self.join_scopes(&pre_scopes);
                    false
                };

                then_ret && else_ret
            }
            Stmt::For {
                init,
                cond,
                post,
                body,
                ..
            } => {
                self.scopes.push(HashMap::new());
                if let Some(i) = init {
                    self.check_stmt(i, enclosing_ctrls);
                }
                if let Some(c) = cond {
                    let cty = self.check_expr(c, enclosing_ctrls);
                    if !matches!(cty, Ty::Bool | Ty::Error) {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("`for` loop condition must be `bool`, found `{}`", cty),
                            c.span(),
                        ));
                    }
                }
                if let Some(p) = post {
                    self.check_stmt(p, enclosing_ctrls);
                }
                let _ = self.check_block(body, enclosing_ctrls, true);
                if let Some(loop_scope) = self.scopes.pop() {
                    self.check_scope_exit_ancillas(&loop_scope);
                }
                false
            }
            Stmt::Return { value, span } => {
                match (&self.ret_ty.clone(), value) {
                    (Ty::Void, Some(v)) => {
                        let vty = self.check_expr(v, enclosing_ctrls);
                        if !matches!(vty, Ty::Void | Ty::Error) {
                            self.diags.push(Diagnostic::error(
                                "E0312",
                                format!(
                                    "void function `{}` cannot return a value of type `{}`",
                                    self.func.name, vty
                                ),
                                *span,
                            ));
                        }
                    }
                    (expected, Some(v)) => {
                        let vty = self.check_expr(v, enclosing_ctrls);
                        if !types_compatible(expected, &vty) {
                            self.diags.push(Diagnostic::error(
                                "E0312",
                                format!(
                                    "return type mismatch in `{}`: expected `{}`, found `{}`",
                                    self.func.name, expected, vty
                                ),
                                *span,
                            ));
                        }
                        if let Expr::Ident(vname, _) = v {
                            if let Some(var) = self.lookup_var_mut(vname) {
                                var.has_defer_uncompute = true;
                                var.state = QubitState::Freed;
                            }
                        }
                    }
                    (expected, None) if !matches!(expected, Ty::Void | Ty::Error) => {
                        self.diags.push(Diagnostic::error(
                            "E0312",
                            format!(
                                "function `{}` must return a value of type `{}`",
                                self.func.name, expected
                            ),
                            *span,
                        ));
                    }
                    _ => {}
                }
                // Check all enclosing scopes for leaked ancillas on early return
                let snapshot = self.scopes.clone();
                for sc in &snapshot {
                    self.check_scope_exit_ancillas(sc);
                }
                true
            }
            Stmt::MultiDecl { names, init, span } => {
                let init_ty = self.check_expr(init, enclosing_ctrls);
                let elem_tys: Vec<Ty> = match init_ty {
                    Ty::Tuple(ts) => ts,
                    other => vec![other; names.len()],
                };
                for (i, name) in names.iter().enumerate() {
                    let vty = elem_tys.get(i).cloned().unwrap_or(Ty::Error);
                    if name == "_" {
                        continue;
                    }
                    self.declare_var(VarInfo {
                        name: name.clone(),
                        ty: vty,
                        is_param: false,
                        is_local_qalloc: false,
                        state: QubitState::Unallocated,
                        has_defer_uncompute: false,
                        decl_span: *span,
                    });
                }
                false
            }
            Stmt::MultiAssign { targets, value, .. } => {
                let val_ty = self.check_expr(value, enclosing_ctrls);
                let elem_tys: Vec<Ty> = match val_ty {
                    Ty::Tuple(ts) => ts,
                    other => vec![other; targets.len()],
                };
                for (i, target) in targets.iter().enumerate() {
                    if matches!(target, Expr::Ident(n, _) if n == "_") {
                        continue;
                    }
                    let lty = self.check_expr(target, enclosing_ctrls);
                    let rty = elem_tys.get(i).cloned().unwrap_or(Ty::Error);
                    if !types_compatible(&lty, &rty) {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("type mismatch in multi-assignment: cannot assign `{}` to `{}`", rty, lty),
                            target.span(),
                        ));
                    }
                }
                false
            }
            Stmt::DeferCall { call, span } => {
                if matches!(self.func.purity, PurityMod::Unitary | PurityMod::QFree) {
                    self.diags.push(Diagnostic::error(
                        "E0303",
                        "classical `defer` is only permitted in hybrid functions; use `defer adj` in unitary/qfree functions",
                        *span,
                    ));
                }
                self.check_expr(call, enclosing_ctrls);
                false
            }
            Stmt::Switch {
                tag,
                cases,
                default_block,
                ..
            } => {
                let tag_ty = tag
                    .as_ref()
                    .map(|e| self.check_expr(e, enclosing_ctrls))
                    .unwrap_or(Ty::Bool);
                let mut all_return = default_block.is_some();
                for c in cases {
                    for v in &c.values {
                        let vty = self.check_expr(v, enclosing_ctrls);
                        if !types_compatible(&tag_ty, &vty) {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("switch case type `{}` does not match tag type `{}`", vty, tag_ty),
                                v.span(),
                            ));
                        }
                    }
                    let blk = Block { stmts: c.body.clone(), span: c.span };
                    if !self.check_block(&blk, enclosing_ctrls, true) {
                        all_return = false;
                    }
                }
                if let Some(def) = default_block {
                    let blk = Block { stmts: def.clone(), span: self.func.span };
                    if !self.check_block(&blk, enclosing_ctrls, true) {
                        all_return = false;
                    }
                }
                all_return
            }
            Stmt::ForRange {
                key,
                val,
                iter,
                body,
                span,
            } => {
                let iter_ty = self.check_expr(iter, enclosing_ctrls);
                let (k_ty, v_ty) = match iter_ty {
                    Ty::Slice(elem) | Ty::Array(_, elem) => (Ty::Int, *elem),
                    Ty::Map(k, v) => (*k, *v),
                    Ty::StringTy => (Ty::Int, Ty::Int),
                    Ty::QReg(_) | Ty::QInt(_) | Ty::QFixed(_, _) => (Ty::Int, Ty::Qubit),
                    _ => (Ty::Int, Ty::Error),
                };
                self.scopes.push(HashMap::new());
                if key != "_" {
                    self.declare_var(VarInfo {
                        name: key.clone(),
                        ty: k_ty,
                        is_param: false,
                        is_local_qalloc: false,
                        state: QubitState::Unallocated,
                        has_defer_uncompute: false,
                        decl_span: *span,
                    });
                }
                if let Some(vname) = val {
                    if vname != "_" {
                        self.declare_var(VarInfo {
                            name: vname.clone(),
                            ty: v_ty,
                            is_param: false,
                            is_local_qalloc: false,
                            state: QubitState::Unallocated,
                            has_defer_uncompute: false,
                            decl_span: *span,
                        });
                    }
                }
                let _ = self.check_block(body, enclosing_ctrls, true);
                if let Some(sc) = self.scopes.pop() {
                    self.check_scope_exit_ancillas(&sc);
                }
                false
            }
            Stmt::Break(_) | Stmt::Continue(_) => false,
            Stmt::Block(b) => self.check_block(b, enclosing_ctrls, true),
            Stmt::Expr { expr, .. } => {
                self.check_expr(expr, enclosing_ctrls);
                false
            }
        }
    }

    /// Merges variable quantum states from `other_scopes` into `self.scopes` conservatively:
    /// if an ancilla is `Active` on EITHER branch, it remains `Active` after the branch join.
    fn join_scopes(&mut self, other_scopes: &[HashMap<String, VarInfo>]) {
        for (curr, other) in self.scopes.iter_mut().zip(other_scopes.iter()) {
            for (name, v_curr) in curr.iter_mut() {
                if let Some(v_other) = other.get(name) {
                    if v_other.state == QubitState::Active || v_curr.state == QubitState::Active {
                        v_curr.state = QubitState::Active;
                    }
                    v_curr.has_defer_uncompute =
                        v_curr.has_defer_uncompute && v_other.has_defer_uncompute;
                }
            }
        }
    }

    fn verify_unitary_modifiable_stmt(&mut self, stmt: &Stmt, kind: &ModKind, mod_span: Span) {
        let mod_name = match kind {
            ModKind::Adj => "adj",
            ModKind::Ctrl(_) => "ctrl",
        };
        match stmt {
            Stmt::Expr { expr, .. } => self.verify_unitary_modifiable_expr(expr, mod_name, mod_span),
            Stmt::QuantumMod { body, .. } => self.verify_unitary_modifiable_stmt(body, kind, mod_span),
            Stmt::Block(b) => {
                for s in &b.stmts {
                    self.verify_unitary_modifiable_stmt(s, kind, mod_span);
                }
            }
            _ => {}
        }
    }

    fn verify_unitary_modifiable_expr(&mut self, expr: &Expr, mod_name: &str, mod_span: Span) {
        match expr {
            Expr::Measure { span, .. } => {
                self.diags.push(Diagnostic::error(
                    "E0313",
                    format!(
                        "NonUnitaryModifier: cannot apply `{}` to non-unitary `measure` operation",
                        mod_name
                    ),
                    *span,
                ));
            }
            Expr::Call { callee, span, .. } => {
                if let Some(sig) = self.funcs.get(callee) {
                    if sig.purity == PurityMod::Hybrid {
                        self.diags.push(
                            Diagnostic::error(
                                "E0313",
                                format!(
                                    "NonUnitaryModifier: cannot apply `{}` to hybrid function `{}`",
                                    mod_name, callee
                                ),
                                *span,
                            )
                            .with_label(Label::secondary(mod_span, format!("`{}` modifier applied here", mod_name)))
                            .with_note("only `unitary` and `qfree` functions can be inverted with `adj` or controlled with `ctrl`"),
                        );
                    }
                }
            }
            Expr::QuantumMod { expr: inner, .. } => {
                self.verify_unitary_modifiable_expr(inner, mod_name, mod_span);
            }
            _ => {}
        }
    }

    fn check_expr(&mut self, expr: &Expr, enclosing_ctrls: &[QuantumBorrow]) -> Ty {
        match expr {
            Expr::Ident(name, span) => {
                if let Some(v) = self.lookup_var(name) {
                    v.ty.clone()
                } else if let Some(cty) = self.const_types.get(name) {
                    cty.clone()
                } else if self.consts.contains_key(name) {
                    Ty::Int
                } else if let Some(fsig) = self.funcs.get(name) {
                    Ty::Func {
                        params: fsig.params.iter().map(|(_, t)| t.clone()).collect(),
                        purity: fsig.purity,
                        ret_ty: Box::new(fsig.ret_ty.clone()),
                    }
                } else {
                    self.diags.push(Diagnostic::error(
                        "E0305",
                        format!("use of undeclared identifier `{}`", name),
                        *span,
                    ));
                    Ty::Error
                }
            }
            Expr::IntLit(_, _) => Ty::Int,
            Expr::FloatLit(_, _) => Ty::Float64,
            Expr::BoolLit(_, _) => Ty::Bool,
            Expr::StringLit(_, _) => Ty::StringTy,
            Expr::NilLit(_) => Ty::Error,
            Expr::MapLit {
                key_ty,
                val_ty,
                entries,
                span,
            } => {
                let kty = resolve_type(key_ty, self.consts, self.diags, *span);
                let vty = resolve_type(val_ty, self.consts, self.diags, *span);
                for (k, v) in entries {
                    let ak = self.check_expr(k, enclosing_ctrls);
                    let av = self.check_expr(v, enclosing_ctrls);
                    if !types_compatible(&kty, &ak) {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("map key type mismatch: expected `{}`, found `{}`", kty, ak),
                            k.span(),
                        ));
                    }
                    if !types_compatible(&vty, &av) {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("map value type mismatch: expected `{}`, found `{}`", vty, av),
                            v.span(),
                        ));
                    }
                }
                Ty::Map(Box::new(kty), Box::new(vty))
            }
            Expr::TupleLit { elems, .. } => {
                let ts: Vec<Ty> = elems
                    .iter()
                    .map(|e| self.check_expr(e, enclosing_ctrls))
                    .collect();
                Ty::Tuple(ts)
            }
            Expr::FuncLit {
                params,
                purity,
                ret_ty,
                body,
                span,
            } => {
                let mut ptys = Vec::new();
                self.scopes.push(HashMap::new());
                for p in params {
                    let pty = resolve_type(&p.ty, self.consts, self.diags, p.span);
                    ptys.push(pty.clone());
                    self.declare_var(VarInfo {
                        name: p.name.clone(),
                        ty: pty,
                        is_param: true,
                        is_local_qalloc: false,
                        state: if p.ty.is_quantum() { QubitState::Active } else { QubitState::Unallocated },
                        has_defer_uncompute: false,
                        decl_span: p.span,
                    });
                }
                let rty = ret_ty
                    .as_ref()
                    .map(|t| resolve_type(t, self.consts, self.diags, *span))
                    .unwrap_or(Ty::Void);
                let prev_ret = std::mem::replace(&mut self.ret_ty, rty.clone());
                let _ = self.check_block(body, &[], false);
                self.ret_ty = prev_ret;
                let _ = self.scopes.pop();
                Ty::Func {
                    params: ptys,
                    purity: *purity,
                    ret_ty: Box::new(rty),
                }
            }
            Expr::GenericCall { callee, args, span, .. } => {
                for a in args {
                    self.check_expr(a, &[]);
                }
                if let Some(sig) = self.funcs.get(callee) {
                    sig.ret_ty.clone()
                } else {
                    self.diags.push(Diagnostic::error(
                        "E0306",
                        format!("call to undeclared generic function `{}`", callee),
                        *span,
                    ));
                    Ty::Error
                }
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
                span,
                ..
            } => {
                // Handle package-qualified calls `pkg.Func(...)` or unresolved method calls
                for a in args {
                    self.check_expr(a, &[]);
                }
                if let Expr::Ident(pkg_or_var, _) = receiver.as_ref() {
                    if self.lookup_var(pkg_or_var).is_none() {
                        // Package-qualified call `pkg.Func(...)` -> check mangled `pkg__Func` or bare `Func`
                        let qualified = format!("{}__{}", pkg_or_var, method);
                        if let Some(sig) = self.funcs.get(&qualified).or_else(|| self.funcs.get(method)) {
                            return sig.ret_ty.clone();
                        }
                    }
                }
                let _rty = self.check_expr(receiver, enclosing_ctrls);
                let _ = span;
                Ty::Error
            }
            Expr::StructLit {
                name, fields, span, ..
            } => {
                let mut field_vals = Vec::new();
                for (fname, fexpr) in fields {
                    self.check_linear_copy(fexpr);
                    let fty = self.check_expr(fexpr, enclosing_ctrls);
                    field_vals.push((fname.clone(), fty, fexpr.span()));
                }
                if let Some(def_fields) = self.structs.get(name) {
                    let mut seen = HashSet::new();
                    for (idx, (fname, actual_ty, fspan)) in field_vals.iter().enumerate() {
                        if let Some(pos_str) = fname.strip_prefix('_') {
                            if let Ok(pidx) = pos_str.parse::<usize>() {
                                if let Some((df_name, df_ty)) = def_fields.get(pidx) {
                                    if !types_compatible(df_ty, actual_ty) {
                                        self.diags.push(Diagnostic::error(
                                            "E0310",
                                            format!(
                                                "field `{}` of struct `{}` expects `{}`, found `{}`",
                                                df_name, name, df_ty, actual_ty
                                            ),
                                            *fspan,
                                        ));
                                    }
                                } else {
                                    self.diags.push(Diagnostic::error(
                                        "E0308",
                                        format!(
                                            "too many positional fields ({}) in struct literal `{}` (has {})",
                                            idx + 1,
                                            name,
                                            def_fields.len()
                                        ),
                                        *fspan,
                                    ));
                                }
                                continue;
                            }
                        }
                        if !seen.insert(fname.clone()) {
                            self.diags.push(Diagnostic::error(
                                "E0309",
                                format!("duplicate field `{}` in struct literal `{}`", fname, name),
                                *fspan,
                            ));
                        }
                        if let Some((_, expected_ty)) = def_fields.iter().find(|(n, _)| n == fname) {
                            if !types_compatible(expected_ty, actual_ty) {
                                self.diags.push(Diagnostic::error(
                                    "E0310",
                                    format!(
                                        "field `{}` of struct `{}` expects `{}`, found `{}`",
                                        fname, name, expected_ty, actual_ty
                                    ),
                                    *fspan,
                                ));
                            }
                        } else {
                            self.diags.push(Diagnostic::error(
                                "E0308",
                                format!("struct `{}` has no field `{}`", name, fname),
                                *fspan,
                            ));
                        }
                    }
                    Ty::Struct(name.clone())
                } else {
                    self.diags.push(Diagnostic::error(
                        "E0307",
                        format!("unknown struct type `{}`", name),
                        *span,
                    ));
                    Ty::Error
                }
            }
            Expr::SliceLit {
                elem_ty,
                elems,
                span,
            } => {
                let ety = resolve_type(elem_ty, self.consts, self.diags, *span);
                for e in elems {
                    self.check_linear_copy(e);
                    let actual = self.check_expr(e, enclosing_ctrls);
                    if !types_compatible(&ety, &actual) {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!(
                                "slice literal element type mismatch: expected `{}`, found `{}`",
                                ety, actual
                            ),
                            e.span(),
                        ));
                    }
                }
                Ty::Slice(Box::new(ety))
            }
            Expr::QAlloc {
                size,
                ty_override,
                span,
            } => {
                if let Some(te) = ty_override {
                    resolve_type(te, self.consts, self.diags, *span)
                } else if let Some(c) = size {
                    let n = resolve_const(c, self.consts, self.diags, *span);
                    Ty::QReg(n)
                } else {
                    Ty::Qubit
                }
            }
            Expr::Measure { arg, span } => {
                if matches!(self.func.purity, PurityMod::Unitary | PurityMod::QFree) {
                    self.diags.push(
                        Diagnostic::error(
                            "E0302",
                            format!(
                                "MeasurementInPureFunction: non-unitary `measure` is forbidden inside `{}` function `{}`",
                                self.func.purity, self.func.name
                            ),
                            *span,
                        )
                        .with_note("remove `unitary`/`qfree` modifier to make this a hybrid quantum-classical function"),
                    );
                }
                let arg_ty = self.check_expr(arg, enclosing_ctrls);
                if !matches!(arg_ty, Ty::Error) && !arg_ty.is_quantum() {
                    self.diags.push(Diagnostic::error(
                        "E0310",
                        format!("`measure(...)` expects a quantum argument, found `{}`", arg_ty),
                        arg.span(),
                    ));
                }
                if let Some(b) = self.extract_borrow(arg) {
                    self.check_active_conjugation_mutation("measure", std::slice::from_ref(&b), true);
                    if let Some(v) = self.lookup_var_mut(&b.var) {
                        v.state = QubitState::Measured;
                    }
                }
                Ty::Int
            }
            Expr::Call { callee, args, span } => {
                let mut arg_tys = Vec::with_capacity(args.len());
                let mut arg_borrows: Vec<QuantumBorrow> = enclosing_ctrls.to_vec();
                let mut mutated_borrows: Vec<QuantumBorrow> = Vec::new();

                for (aidx, arg) in args.iter().enumerate() {
                    let aty = self.check_expr(arg, &[]);
                    arg_tys.push(aty);
                    if let Some(b) = self.extract_borrow(arg) {
                        // Pass 2.1: Disjoint Aliasing Invariant
                        for prev in &arg_borrows {
                            if b.overlaps(prev) {
                                self.diags.push(
                                    Diagnostic::error(
                                        "E0400",
                                        format!(
                                            "QuantumAliasingViolation: overlapping quantum register/qubit borrow on `{}` in call to `{}`",
                                            b.var, callee
                                        ),
                                        b.span,
                                    )
                                    .with_label(Label::secondary(
                                        prev.span,
                                        format!("`{}` previously borrowed in the same operation here", prev.var),
                                    ))
                                    .with_note("quantum gates require mutually disjoint qubit arguments (No-Cloning Theorem)"),
                                );
                            }
                        }
                        if let Some(v) = self.lookup_var_mut(&b.var) {
                            if v.state == QubitState::Zeroed {
                                v.state = QubitState::Active;
                            }
                        }
                        // For CX/CCX/CP/CRz, control wires are read-only in computational basis; only targets mutate!
                        let is_readonly_ctrl_arg = match callee.as_str() {
                            "CX" | "CNOT" => aidx == 0,
                            "CCX" | "Toffoli" => aidx < 2,
                            "CP" | "CRz" => aidx == 1,
                            _ => false,
                        };
                        if !is_readonly_ctrl_arg {
                            mutated_borrows.push(b.clone());
                        }
                        arg_borrows.push(b);
                    }
                }

                // Active conjugation mutation check
                if !matches!(
                    callee.as_str(),
                    "prob_zero" | "prob_basis" | "peek_uint" | "assert" | "assert_eq"
                ) {
                    self.check_active_conjugation_mutation(callee, &mutated_borrows, false);
                }

                // Polymorphic built-ins
                if callee == "append" {
                    if args.len() < 2 {
                        self.diags.push(Diagnostic::error(
                            "E0311",
                            format!("`append` expects at least 2 arguments, found {}", args.len()),
                            *span,
                        ));
                        return Ty::Error;
                    }
                    if let Ty::Slice(elem) = &arg_tys[0] {
                        for (i, aty) in arg_tys.iter().enumerate().skip(1) {
                            if !types_compatible(elem, aty) {
                                self.diags.push(Diagnostic::error(
                                    "E0310",
                                    format!(
                                        "`append` element mismatch: slice expects `{}`, found `{}`",
                                        elem, aty
                                    ),
                                    args[i].span(),
                                ));
                            }
                        }
                        return arg_tys[0].clone();
                    }
                    return arg_tys[0].clone();
                }

                if callee == "reset" {
                    if let Some(first) = args.first() {
                        if let Some(b) = self.extract_borrow(first) {
                            if let Some(v) = self.lookup_var_mut(&b.var) {
                                v.state = QubitState::Zeroed;
                                v.has_defer_uncompute = true;
                            }
                        }
                    }
                }

                if let Some(sig) = self.funcs.get(callee).cloned() {
                    // Check Purity Hierarchy
                    if self.func.purity == PurityMod::QFree && sig.purity != PurityMod::QFree {
                        self.diags.push(
                            Diagnostic::error(
                                "E0301",
                                format!(
                                    "ImpureOperationInQFree: `{}` function `{}` cannot call `{}` operation `{}`",
                                    self.func.purity, self.func.name, sig.purity, callee
                                ),
                                *span,
                            )
                            .with_note("`qfree` functions only permit classical-reversible basis permutations (X, CX, CCX, Swap)"),
                        );
                    } else if self.func.purity == PurityMod::Unitary
                        && sig.purity == PurityMod::Hybrid
                    {
                        self.diags.push(Diagnostic::error(
                            "E0303",
                            format!(
                                "HybridCallInUnitary: `unitary` function `{}` cannot call hybrid function `{}`",
                                self.func.name, callee
                            ),
                            *span,
                        ));
                    }

                    // Check arity and argument types
                    self.check_call_arguments(&sig, args, &arg_tys, *span);

                    sig.ret_ty
                } else if let Some(vinfo) = self.lookup_var(callee).cloned() {
                    // First-class function/closure invocation via local variable or parameter!
                    if let Ty::Func { params, purity, ret_ty } = vinfo.ty {
                        if self.func.purity == PurityMod::QFree && purity != PurityMod::QFree {
                            self.diags.push(Diagnostic::error(
                                "E0301",
                                format!("`qfree` function `{}` cannot call `{}` closure `{}`", self.func.name, purity, callee),
                                *span,
                            ));
                        } else if self.func.purity == PurityMod::Unitary && purity == PurityMod::Hybrid {
                            self.diags.push(Diagnostic::error(
                                "E0303",
                                format!("`unitary` function `{}` cannot call hybrid closure `{}`", self.func.name, callee),
                                *span,
                            ));
                        }
                        if args.len() != params.len() {
                            self.diags.push(Diagnostic::error(
                                "E0311",
                                format!("closure `{}` expects {} argument(s), found {}", callee, params.len(), args.len()),
                                *span,
                            ));
                        } else {
                            for (i, (expected, actual)) in params.iter().zip(arg_tys.iter()).enumerate() {
                                if !types_compatible(expected, actual) {
                                    self.diags.push(Diagnostic::error(
                                        "E0310",
                                        format!("closure `{}` argument {} expects `{}`, found `{}`", callee, i + 1, expected, actual),
                                        args[i].span(),
                                    ));
                                }
                            }
                        }
                        *ret_ty
                    } else {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("variable `{}` of type `{}` is not callable", callee, vinfo.ty),
                            *span,
                        ));
                        Ty::Error
                    }
                } else {
                    self.diags.push(Diagnostic::error(
                        "E0306",
                        format!("call to undeclared function or gate `{}`", callee),
                        *span,
                    ));
                    Ty::Error
                }
            }
            Expr::Index { base, index, span } => {
                let bty = self.check_expr(base, enclosing_ctrls);
                let ity = self.check_expr(index, enclosing_ctrls);
                if let Ty::Map(kty, vty) = bty {
                    if !types_compatible(&kty, &ity) {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("map index expects key type `{}`, found `{}`", kty, ity),
                            index.span(),
                        ));
                    }
                    return *vty;
                }
                if !matches!(ity, Ty::Error) && !ity.is_integer() {
                    self.diags.push(Diagnostic::error(
                        "E0310",
                        format!("index expression must be an integer, found `{}`", ity),
                        index.span(),
                    ));
                }
                match bty {
                    Ty::QReg(n) | Ty::QInt(n) | Ty::QFixed(n, _) => {
                        if let Expr::IntLit(idx, _) = index.as_ref() {
                            if *idx < 0 || (*idx as usize) >= n {
                                self.diags.push(Diagnostic::error(
                                    "E0403",
                                    format!(
                                        "QuantumIndexOutOfBounds: index `{}` is out of bounds for quantum register of width `{}`",
                                        idx, n
                                    ),
                                    *span,
                                ));
                            }
                        }
                        Ty::Qubit
                    }
                    Ty::Array(_, inner) | Ty::Slice(inner) => *inner,
                    Ty::StringTy => Ty::Int,
                    Ty::Error => Ty::Error,
                    other => {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("cannot index into value of type `{}`", other),
                            *span,
                        ));
                        Ty::Error
                    }
                }
            }
            Expr::Slice {
                base,
                start,
                end,
                span,
            } => {
                let bty = self.check_expr(base, enclosing_ctrls);
                if let Some(s) = start {
                    let sty = self.check_expr(s, enclosing_ctrls);
                    if !matches!(sty, Ty::Error) && !sty.is_integer() {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("slice start index must be integer, found `{}`", sty),
                            s.span(),
                        ));
                    }
                }
                if let Some(e) = end {
                    let ety = self.check_expr(e, enclosing_ctrls);
                    if !matches!(ety, Ty::Error) && !ety.is_integer() {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("slice end index must be integer, found `{}`", ety),
                            e.span(),
                        ));
                    }
                }
                match bty {
                    Ty::QReg(n) | Ty::QInt(n) | Ty::QFixed(n, _) => {
                        let s_val = match start.as_deref() {
                            None => Some(0isize),
                            Some(Expr::IntLit(i, _)) => Some(*i as isize),
                            _ => None,
                        };
                        let e_val = match end.as_deref() {
                            None => Some(n as isize),
                            Some(Expr::IntLit(i, _)) => Some(*i as isize),
                            _ => None,
                        };
                        if let (Some(sv), Some(ev)) = (s_val, e_val) {
                            if sv < 0 || ev < sv || (ev as usize) > n {
                                self.diags.push(Diagnostic::error(
                                    "E0403",
                                    format!(
                                        "QuantumIndexOutOfBounds: slice `{}..{}` is out of bounds for register width `{}`",
                                        sv, ev, n
                                    ),
                                    *span,
                                ));
                                return Ty::QReg(n);
                            }
                            return Ty::QReg((ev - sv) as usize);
                        }
                        Ty::QReg(n)
                    }
                    Ty::Array(_, inner) | Ty::Slice(inner) => Ty::Slice(inner),
                    Ty::StringTy => Ty::StringTy,
                    Ty::Error => Ty::Error,
                    other => {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("cannot slice value of type `{}`", other),
                            *span,
                        ));
                        Ty::Error
                    }
                }
            }
            Expr::Binary { op, lhs, rhs, span } => {
                let lty = self.check_expr(lhs, enclosing_ctrls);
                let rty = self.check_expr(rhs, enclosing_ctrls);
                if matches!(lty, Ty::Error) || matches!(rty, Ty::Error) {
                    return match op {
                        BinOp::Eq
                        | BinOp::NotEq
                        | BinOp::Lt
                        | BinOp::LtEq
                        | BinOp::Gt
                        | BinOp::GtEq
                        | BinOp::And
                        | BinOp::Or => Ty::Bool,
                        _ => Ty::Error,
                    };
                }
                match op {
                    BinOp::And | BinOp::Or => {
                        if lty != Ty::Bool || rty != Ty::Bool {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("logical `{}` requires `bool` operands, found `{}` and `{}`", op, lty, rty),
                                *span,
                            ));
                        }
                        Ty::Bool
                    }
                    BinOp::Eq | BinOp::NotEq => {
                        let ok = types_compatible(&lty, &rty)
                            || (lty.is_quantum_register() && rty.is_integer())
                            || (lty.is_numeric() && rty.is_numeric());
                        if !ok {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("cannot compare `{}` and `{}` with `{}`", lty, rty, op),
                                *span,
                            ));
                        }
                        Ty::Bool
                    }
                    BinOp::Lt | BinOp::LtEq | BinOp::Gt | BinOp::GtEq => {
                        let ok = (lty.is_numeric() && rty.is_numeric())
                            || (lty == Ty::StringTy && rty == Ty::StringTy)
                            || (lty.is_quantum_register() && (rty.is_integer() || types_compatible(&lty, &rty)));
                        if !ok {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("cannot order-compare `{}` and `{}` with `{}`", lty, rty, op),
                                *span,
                            ));
                        }
                        Ty::Bool
                    }
                    BinOp::Add => {
                        if lty == Ty::StringTy && rty == Ty::StringTy {
                            Ty::StringTy
                        } else if lty == Ty::Complex128 && rty == Ty::Complex128 {
                            Ty::Complex128
                        } else if lty.is_quantum_register() && (types_compatible(&lty, &rty) || rty.is_integer()) {
                            lty
                        } else if lty == Ty::Float64 || rty == Ty::Float64 {
                            if !lty.is_numeric() || !rty.is_numeric() {
                                self.diags.push(Diagnostic::error(
                                    "E0310",
                                    format!("invalid operands `{}` + `{}`", lty, rty),
                                    *span,
                                ));
                                Ty::Error
                            } else {
                                Ty::Float64
                            }
                        } else if lty.is_integer() && rty.is_integer() {
                            lty
                        } else {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("invalid operands `{}` + `{}`", lty, rty),
                                *span,
                            ));
                            Ty::Error
                        }
                    }
                    BinOp::Sub | BinOp::Mul | BinOp::Div => {
                        if lty.is_quantum_register() && (types_compatible(&lty, &rty) || rty.is_integer()) {
                            lty
                        } else if lty.is_numeric() && rty.is_numeric() {
                            if lty == Ty::Float64 || rty == Ty::Float64 {
                                Ty::Float64
                            } else {
                                lty
                            }
                        } else {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("invalid operands `{}` {} `{}`", lty, op, rty),
                                *span,
                            ));
                            Ty::Error
                        }
                    }
                    BinOp::Rem | BinOp::BitXor | BinOp::BitAnd | BinOp::BitOr | BinOp::Shl | BinOp::Shr => {
                        if (*op == BinOp::BitXor && lty.is_quantum_register() && types_compatible(&lty, &rty))
                            || (lty.is_integer() && rty.is_integer())
                        {
                            lty
                        } else {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("operator `{}` requires integer operands, found `{}` and `{}`", op, lty, rty),
                                *span,
                            ));
                            Ty::Error
                        }
                    }
                }
            }
            Expr::Unary { op, expr: inner, span } => {
                let ity = self.check_expr(inner, enclosing_ctrls);
                if matches!(ity, Ty::Error) {
                    return Ty::Error;
                }
                match op {
                    UnOp::Not => {
                        if ity != Ty::Bool {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("logical `!` requires `bool` operand, found `{}`", ity),
                                *span,
                            ));
                        }
                        Ty::Bool
                    }
                    UnOp::Neg => {
                        if !ity.is_numeric() {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("unary `-` requires numeric operand, found `{}`", ity),
                                *span,
                            ));
                            return Ty::Error;
                        }
                        ity
                    }
                    UnOp::BitNot => {
                        if !ity.is_integer() {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("bitwise `~` requires integer operand, found `{}`", ity),
                                *span,
                            ));
                            return Ty::Error;
                        }
                        ity
                    }
                }
            }
            Expr::QuantumMod { kind, expr, span } => {
                let mod_name = match kind {
                    ModKind::Adj => "adj",
                    ModKind::Ctrl(_) => "ctrl",
                };
                self.verify_unitary_modifiable_expr(expr, mod_name, *span);

                let mut combined = enclosing_ctrls.to_vec();
                if let ModKind::Ctrl(cs) = kind {
                    for c in cs {
                        let inner_c = match c {
                            Expr::Unary { op: UnOp::Not, expr, .. } => expr.as_ref(),
                            other => other,
                        };
                        let cty = self.check_expr(inner_c, &[]);
                        if !matches!(cty, Ty::Error) && !cty.is_quantum() {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("`ctrl(...)` requires quantum control wire(s), found `{}`", cty),
                                c.span(),
                            ));
                        }
                        if let Some(b) = self.extract_borrow(inner_c) {
                            for prev in &combined {
                                if b.overlaps(prev) {
                                    self.diags.push(Diagnostic::error(
                                        "E0400",
                                        format!(
                                            "QuantumAliasingViolation: control qubit `{}` overlaps with existing control on `{}`",
                                            b.var, prev.var
                                        ),
                                        *span,
                                    ));
                                }
                            }
                            combined.push(b);
                        }
                    }
                }
                self.check_expr(expr, &combined)
            }
            Expr::FieldAccess { base, field, span } => {
                let bty = self.check_expr(base, enclosing_ctrls);
                match bty {
                    Ty::Struct(sname) => {
                        if let Some(fields) = self.structs.get(&sname) {
                            if let Some((_, fty)) = fields.iter().find(|(n, _)| n == field) {
                                return fty.clone();
                            }
                            self.diags.push(Diagnostic::error(
                                "E0308",
                                format!("struct `{}` has no field `{}`", sname, field),
                                *span,
                            ));
                        } else {
                            self.diags.push(Diagnostic::error(
                                "E0307",
                                format!("unknown struct type `{}`", sname),
                                *span,
                            ));
                        }
                        Ty::Error
                    }
                    Ty::Error => Ty::Error,
                    other => {
                        self.diags.push(Diagnostic::error(
                            "E0308",
                            format!("cannot access field `{}` on non-struct type `{}`", field, other),
                            *span,
                        ));
                        Ty::Error
                    }
                }
            }
            Expr::ChanRecv { chan, span } => {
                if self.func.purity != PurityMod::Hybrid {
                    let code = if self.func.purity == PurityMod::QFree {
                        "E0301"
                    } else {
                        "E0303"
                    };
                    self.diags.push(Diagnostic::error(
                        code,
                        format!(
                            "cannot receive from channel inside `{}` function `{}`",
                            self.func.purity, self.func.name
                        ),
                        *span,
                    ));
                }
                match self.check_expr(chan, enclosing_ctrls) {
                    Ty::Chan(inner) => *inner,
                    Ty::Error => Ty::Error,
                    other => {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("cannot receive from non-channel type `{}`", other),
                            *span,
                        ));
                        Ty::Error
                    }
                }
            }
            Expr::MakeChan { elem_ty, cap, span } => {
                let inner = resolve_type(elem_ty, self.consts, self.diags, *span);
                if inner.is_quantum_with(self.structs) {
                    self.diags.push(Diagnostic::error(
                        "E0405",
                        format!(
                            "QuantumThreadEscape: cannot create channel `chan {}` with linear quantum element type",
                            inner
                        ),
                        *span,
                    ));
                }
                if let Some(c) = cap {
                    let cty = self.check_expr(c, enclosing_ctrls);
                    if !matches!(cty, Ty::Error) && !cty.is_integer() {
                        self.diags.push(Diagnostic::error(
                            "E0310",
                            format!("channel capacity must be integer, found `{}`", cty),
                            c.span(),
                        ));
                    }
                }
                Ty::Chan(Box::new(inner))
            }
        }
    }

    fn check_call_arguments(&mut self, sig: &FuncSig, args: &[Expr], arg_tys: &[Ty], span: Span) {
        if sig.is_builtin {
            // Variadic / polymorphic built-ins
            if sig.params.is_empty() {
                match sig.name.as_str() {
                    "assert" => {
                        if args.is_empty() || args.len() > 2 {
                            self.diags.push(Diagnostic::error(
                                "E0311",
                                format!("`assert` expects 1 or 2 arguments, found {}", args.len()),
                                span,
                            ));
                        } else if !matches!(arg_tys[0], Ty::Bool | Ty::Error) {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("`assert` condition must be `bool`, found `{}`", arg_tys[0]),
                                args[0].span(),
                            ));
                        }
                    }
                    "assert_eq" => {
                        if args.len() < 2 || args.len() > 3 {
                            self.diags.push(Diagnostic::error(
                                "E0311",
                                format!("`assert_eq` expects 2 or 3 arguments, found {}", args.len()),
                                span,
                            ));
                        }
                    }
                    "prob_zero" => {
                        if args.len() != 1 {
                            self.diags.push(Diagnostic::error(
                                "E0311",
                                format!("`prob_zero` expects 1 argument, found {}", args.len()),
                                span,
                            ));
                        } else if !matches!(arg_tys[0], Ty::Error) && !arg_tys[0].is_quantum() {
                            self.diags.push(Diagnostic::error(
                                "E0310",
                                format!("`prob_zero` expects a quantum wire, found `{}`", arg_tys[0]),
                                args[0].span(),
                            ));
                        }
                    }
                    "prob_basis" => {
                        if args.len() != 2 {
                            self.diags.push(Diagnostic::error(
                                "E0311",
                                format!("`prob_basis` expects 2 arguments, found {}", args.len()),
                                span,
                            ));
                        }
                    }
                    "peek_uint" => {
                        if args.len() != 1 {
                            self.diags.push(Diagnostic::error(
                                "E0311",
                                format!("`peek_uint` expects 1 argument, found {}", args.len()),
                                span,
                            ));
                        }
                    }
                    _ => {}
                }
                return;
            }

            // Reversible arithmetic intrinsics: accept any matching-width quantum registers
            if matches!(
                sig.name.as_str(),
                "CuccaroAdd" | "CuccaroSub" | "DraperAdd" | "DraperSub"
            ) {
                if args.len() != 2 {
                    self.diags.push(Diagnostic::error(
                        "E0311",
                        format!("`{}` expects 2 quantum register arguments, found {}", sig.name, args.len()),
                        span,
                    ));
                    return;
                }
                if !matches!(arg_tys[0], Ty::Error) && !arg_tys[0].is_quantum() {
                    self.diags.push(Diagnostic::error(
                        "E0310",
                        format!("`{}` expects quantum register, found `{}`", sig.name, arg_tys[0]),
                        args[0].span(),
                    ));
                }
                if !matches!(arg_tys[1], Ty::Error) && !arg_tys[1].is_quantum() {
                    self.diags.push(Diagnostic::error(
                        "E0310",
                        format!("`{}` expects quantum register, found `{}`", sig.name, arg_tys[1]),
                        args[1].span(),
                    ));
                }
                if arg_tys[0].is_quantum() && arg_tys[1].is_quantum()
                    && arg_tys[0].qubit_width() != arg_tys[1].qubit_width()
                {
                    self.diags.push(Diagnostic::error(
                        "E0310",
                        format!(
                            "`{}` register width mismatch: `{}` vs `{}`",
                            sig.name, arg_tys[0], arg_tys[1]
                        ),
                        span,
                    ));
                }
                return;
            }

            // Built-in quantum gates support slice broadcasting (`H(reg[:])`, `CX(a[:], b[:])`)
            if args.len() != sig.params.len() {
                self.diags.push(Diagnostic::error(
                    "E0311",
                    format!(
                        "gate/builtin `{}` expects {} argument(s), found {}",
                        sig.name,
                        sig.params.len(),
                        args.len()
                    ),
                    span,
                ));
                return;
            }
            for ((pname, pty), (arg, aty)) in sig.params.iter().zip(args.iter().zip(arg_tys.iter())) {
                if matches!(pty, Ty::Error) || matches!(aty, Ty::Error) {
                    continue;
                }
                let ok = if *pty == Ty::Qubit {
                    aty.is_quantum() // allow slice broadcasting
                } else if *pty == Ty::Float64 {
                    aty.is_numeric()
                } else {
                    types_compatible(pty, aty)
                };
                if !ok {
                    self.diags.push(Diagnostic::error(
                        "E0310",
                        format!(
                            "argument `{}` to `{}` expects `{}`, found `{}`",
                            pname, sig.name, pty, aty
                        ),
                        arg.span(),
                    ));
                }
            }
            return;
        }

        // User-defined function: allow implicit ancilla form (`flag := Oracle(x)`) only when `args.len() + 1 == params.len()`
        let is_implicit_out_oracle = sig.ret_ty == Ty::Void
            && args.len() + 1 == sig.params.len()
            && sig.params.last().map(|(_, t)| t.is_quantum()).unwrap_or(false);
        if args.len() != sig.params.len() && !is_implicit_out_oracle {
            self.diags.push(Diagnostic::error(
                "E0311",
                format!(
                    "function `{}` expects {} argument(s), found {}",
                    sig.name,
                    sig.params.len(),
                    args.len()
                ),
                span,
            ));
            return;
        }
        for ((pname, pty), (arg, aty)) in sig.params.iter().zip(args.iter().zip(arg_tys.iter())) {
            self.check_assignable(
                pty,
                aty,
                arg.span(),
                "E0310",
                format!(
                    "argument `{}` to function `{}` expects `{}`, found `{}`",
                    pname, sig.name, pty, aty
                ),
            );
        }
    }

    fn extract_borrow(&self, expr: &Expr) -> Option<QuantumBorrow> {
        match expr {
            Expr::Ident(name, span) => {
                let v = self.lookup_var(name)?;
                if !v.ty.is_quantum_with(self.structs) {
                    return None;
                }
                let w = v.ty.qubit_width().max(1);
                Some(QuantumBorrow {
                    var: name.clone(),
                    range: BorrowRange::Full(w),
                    span: *span,
                })
            }
            Expr::Index { base, index, span } => {
                if let Expr::Ident(name, _) = base.as_ref() {
                    let v = self.lookup_var(name)?;
                    if !v.ty.is_quantum() {
                        return None;
                    }
                    let range = match index.as_ref() {
                        Expr::IntLit(i, _) if *i >= 0 => {
                            let idx = *i as usize;
                            BorrowRange::Static(idx, idx + 1)
                        }
                        Expr::Ident(cname, _) if self.consts.contains_key(cname) => {
                            let idx = self.consts[cname];
                            BorrowRange::Static(idx, idx + 1)
                        }
                        other => BorrowRange::Dynamic(qgo_syntax::format_expr(other)),
                    };
                    Some(QuantumBorrow {
                        var: name.clone(),
                        range,
                        span: *span,
                    })
                } else {
                    None
                }
            }
            Expr::Slice {
                base,
                start,
                end,
                span,
            } => {
                if let Expr::Ident(name, _) = base.as_ref() {
                    let v = self.lookup_var(name)?;
                    if !v.ty.is_quantum() {
                        return None;
                    }
                    let total = v.ty.qubit_width().max(1);
                    let s_idx = match start.as_deref() {
                        None => Some(0),
                        Some(Expr::IntLit(i, _)) if *i >= 0 => Some(*i as usize),
                        Some(Expr::Ident(cname, _)) => self.consts.get(cname).copied(),
                        _ => None,
                    };
                    let e_idx = match end.as_deref() {
                        None => Some(total),
                        Some(Expr::IntLit(i, _)) if *i >= 0 => Some(*i as usize),
                        Some(Expr::Ident(cname, _)) => self.consts.get(cname).copied(),
                        _ => None,
                    };
                    let range = match (s_idx, e_idx) {
                        (Some(s), Some(e)) => BorrowRange::Static(s, e),
                        _ => BorrowRange::Dynamic(qgo_syntax::format_expr(expr)),
                    };
                    Some(QuantumBorrow {
                        var: name.clone(),
                        range,
                        span: *span,
                    })
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn expr_touches_quantum(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Ident(name, _) => self
                .lookup_var(name)
                .map(|v| v.ty.is_quantum_with(self.structs))
                .unwrap_or(false),
            Expr::Index { base, .. } | Expr::Slice { base, .. } => self.expr_touches_quantum(base),
            Expr::Binary { lhs, rhs, .. } => {
                self.expr_touches_quantum(lhs) || self.expr_touches_quantum(rhs)
            }
            Expr::Unary { expr: inner, .. } => self.expr_touches_quantum(inner),
            _ => false,
        }
    }
}

fn stmt_refs_ident(stmt: &Stmt, var: &str) -> bool {
    match stmt {
        Stmt::Decl { name, init, .. } => name == var || expr_refs_ident(init, var),
        Stmt::Assign { target, value, .. } => {
            expr_refs_ident(target, var) || expr_refs_ident(value, var)
        }
        Stmt::DeferAdj { call, target, .. } => {
            target.as_deref() == Some(var) || expr_refs_ident(call, var)
        }
        Stmt::QuantumMod { kind, body, .. } => {
            let ctrl_ref = match kind {
                ModKind::Adj => false,
                ModKind::Ctrl(cs) => cs.iter().any(|e| expr_refs_ident(e, var)),
            };
            ctrl_ref || stmt_refs_ident(body, var)
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            ..
        } => {
            expr_refs_ident(cond, var)
                || then_block.stmts.iter().any(|s| stmt_refs_ident(s, var))
                || else_block
                    .as_ref()
                    .map(|b| b.stmts.iter().any(|s| stmt_refs_ident(s, var)))
                    .unwrap_or(false)
        }
        Stmt::For {
            init,
            cond,
            post,
            body,
            ..
        } => {
            init.as_ref().map(|s| stmt_refs_ident(s, var)).unwrap_or(false)
                || cond.as_ref().map(|e| expr_refs_ident(e, var)).unwrap_or(false)
                || post.as_ref().map(|s| stmt_refs_ident(s, var)).unwrap_or(false)
                || body.stmts.iter().any(|s| stmt_refs_ident(s, var))
        }
        Stmt::Return { value, .. } => value.as_ref().map(|e| expr_refs_ident(e, var)).unwrap_or(false),
        Stmt::MultiDecl { names, init, .. } => {
            names.iter().any(|n| n == var) || expr_refs_ident(init, var)
        }
        Stmt::MultiAssign { targets, value, .. } => {
            targets.iter().any(|t| expr_refs_ident(t, var)) || expr_refs_ident(value, var)
        }
        Stmt::DeferCall { call, .. } => expr_refs_ident(call, var),
        Stmt::Switch {
            tag,
            cases,
            default_block,
            ..
        } => {
            tag.as_ref().map(|e| expr_refs_ident(e, var)).unwrap_or(false)
                || cases.iter().any(|c| {
                    c.values.iter().any(|v| expr_refs_ident(v, var))
                        || c.body.iter().any(|s| stmt_refs_ident(s, var))
                })
                || default_block
                    .as_ref()
                    .map(|bs| bs.iter().any(|s| stmt_refs_ident(s, var)))
                    .unwrap_or(false)
        }
        Stmt::ForRange { iter, body, .. } => {
            expr_refs_ident(iter, var) || body.stmts.iter().any(|s| stmt_refs_ident(s, var))
        }
        Stmt::Break(_) | Stmt::Continue(_) => false,
        Stmt::Block(b) => b.stmts.iter().any(|s| stmt_refs_ident(s, var)),
        Stmt::Expr { expr, .. } | Stmt::Go { call: expr, .. } => expr_refs_ident(expr, var),
        Stmt::ChanSend { chan, value, .. } => {
            expr_refs_ident(chan, var) || expr_refs_ident(value, var)
        }
        Stmt::Select {
            cases,
            default_block,
            ..
        } => {
            cases.iter().any(|c| {
                let k = match &c.kind {
                    qgo_syntax::SelectCaseKind::Recv { chan, .. } => expr_refs_ident(chan, var),
                    qgo_syntax::SelectCaseKind::Send { chan, value } => {
                        expr_refs_ident(chan, var) || expr_refs_ident(value, var)
                    }
                };
                k || c.body.iter().any(|s| stmt_refs_ident(s, var))
            }) || default_block
                .as_ref()
                .map(|d| d.iter().any(|s| stmt_refs_ident(s, var)))
                .unwrap_or(false)
        }
    }
}

fn expr_refs_ident(expr: &Expr, var: &str) -> bool {
    match expr {
        Expr::Ident(name, _) => name == var,
        Expr::Measure { arg, .. } => expr_refs_ident(arg, var),
        Expr::Call { callee, args, .. } => {
            if matches!(
                callee.as_str(),
                "prob_zero" | "prob_basis" | "peek_uint" | "assert" | "assert_eq"
            ) {
                false
            } else {
                args.iter().any(|a| expr_refs_ident(a, var))
            }
        }
        Expr::Index { base, index, .. } => expr_refs_ident(base, var) || expr_refs_ident(index, var),
        Expr::Slice { base, start, end, .. } => {
            expr_refs_ident(base, var)
                || start.as_ref().map(|e| expr_refs_ident(e, var)).unwrap_or(false)
                || end.as_ref().map(|e| expr_refs_ident(e, var)).unwrap_or(false)
        }
        Expr::Binary { lhs, rhs, .. } => expr_refs_ident(lhs, var) || expr_refs_ident(rhs, var),
        Expr::Unary { expr: inner, .. } => expr_refs_ident(inner, var),
        Expr::QuantumMod { kind, expr: inner, .. } => {
            let ctrl_ref = match kind {
                ModKind::Adj => false,
                ModKind::Ctrl(cs) => cs.iter().any(|e| expr_refs_ident(e, var)),
            };
            ctrl_ref || expr_refs_ident(inner, var)
        }
        Expr::FieldAccess { base, .. } => expr_refs_ident(base, var),
        Expr::StructLit { fields, .. } => fields.iter().any(|(_, e)| expr_refs_ident(e, var)),
        Expr::SliceLit { elems, .. } => elems.iter().any(|e| expr_refs_ident(e, var)),
        _ => false,
    }
}

/// Inspects a function body to find if `param_name` is ONLY accessed at static integer indices.
/// Returns empty vec if accessed as a full register or dynamically indexed (conservative fallback).
fn collect_param_static_indices(block: &Block, param_name: &str) -> Vec<usize> {
    let mut indices = Vec::new();
    let mut dynamic_or_full = false;
    fn visit_expr(e: &Expr, param: &str, indices: &mut Vec<usize>, dyn_flag: &mut bool) {
        match e {
            Expr::Ident(n, _) if n == param => *dyn_flag = true,
            Expr::Index { base, index, .. } => {
                if let Expr::Ident(n, _) = base.as_ref() {
                    if n == param {
                        if let Expr::IntLit(i, _) = index.as_ref() {
                            if *i >= 0 {
                                indices.push(*i as usize);
                                return;
                            }
                        }
                        *dyn_flag = true;
                        return;
                    }
                }
                visit_expr(base, param, indices, dyn_flag);
                visit_expr(index, param, indices, dyn_flag);
            }
            Expr::Slice { base, .. } => {
                if let Expr::Ident(n, _) = base.as_ref() {
                    if n == param {
                        *dyn_flag = true;
                        return;
                    }
                }
                visit_expr(base, param, indices, dyn_flag);
            }
            Expr::Call { args, .. } => {
                for a in args {
                    visit_expr(a, param, indices, dyn_flag);
                }
            }
            Expr::QuantumMod { kind, expr, .. } => {
                if let ModKind::Ctrl(cs) = kind {
                    for c in cs {
                        visit_expr(c, param, indices, dyn_flag);
                    }
                }
                visit_expr(expr, param, indices, dyn_flag);
            }
            Expr::Binary { lhs, rhs, .. } => {
                visit_expr(lhs, param, indices, dyn_flag);
                visit_expr(rhs, param, indices, dyn_flag);
            }
            Expr::Unary { expr, .. } => visit_expr(expr, param, indices, dyn_flag),
            _ => {}
        }
    }
    fn visit_stmt(s: &Stmt, param: &str, indices: &mut Vec<usize>, dyn_flag: &mut bool) {
        match s {
            Stmt::Expr { expr, .. } => visit_expr(expr, param, indices, dyn_flag),
            Stmt::QuantumMod { kind, body, .. } => {
                if let ModKind::Ctrl(cs) = kind {
                    for c in cs {
                        visit_expr(c, param, indices, dyn_flag);
                    }
                }
                visit_stmt(body, param, indices, dyn_flag);
            }
            Stmt::Block(b) => {
                for st in &b.stmts {
                    visit_stmt(st, param, indices, dyn_flag);
                }
            }
            Stmt::If { then_block, else_block, .. } => {
                for st in &then_block.stmts {
                    visit_stmt(st, param, indices, dyn_flag);
                }
                if let Some(eb) = else_block {
                    for st in &eb.stmts {
                        visit_stmt(st, param, indices, dyn_flag);
                    }
                }
            }
            _ => {}
        }
    }
    for s in &block.stmts {
        visit_stmt(s, param_name, &mut indices, &mut dynamic_or_full);
    }
    if dynamic_or_full {
        Vec::new()
    } else {
        indices
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qgo_span::FileId;
    use qgo_syntax::parse_source;

    #[test]
    fn test_rejects_cx_same_qubit_and_overlapping_slices() {
        let src = r#"package main
func BadAlias(q qubit, reg qreg[4]) unitary {
    CX(q, q)
    Swap(reg[0:2], reg[1:3])
}
"#;
        let (ast, pdiags) = parse_source(FileId(0), src);
        assert!(pdiags.is_empty());
        let (_, hdiags) = check_module(&ast);
        assert_eq!(hdiags.len(), 2);
        assert!(hdiags.iter().all(|d| d.code == "E0400"));
    }

    #[test]
    fn test_rejects_leaked_ancilla_e0401() {
        let src = r#"package main
func LeakedOracle(x qubit) unitary {
    anc := qalloc()
    CX(x, anc)
}
"#;
        let (ast, _) = parse_source(FileId(0), src);
        let (_, hdiags) = check_module(&ast);
        assert_eq!(hdiags.len(), 1);
        assert_eq!(hdiags[0].code, "E0401");
    }

    #[test]
    fn test_accepts_defer_adj_uncomputed_ancilla() {
        let src = r#"package main
func CleanOracle(x qubit, target qubit) unitary {
    anc := qalloc()
    CX(x, anc)
    defer adj CX(x, anc) -> anc
    CX(anc, target)
}
"#;
        let (ast, _) = parse_source(FileId(0), src);
        let (_, hdiags) = check_module(&ast);
        assert!(hdiags.is_empty(), "expected zero errors, got {:?}", hdiags);
    }

    #[test]
    fn test_rejects_hadamard_in_qfree_and_measure_in_unitary() {
        let src = r#"package main
func BadQFree(q qubit) qfree {
    H(q)
}
func BadUnitary(q qubit) unitary {
    b := measure(q)
}
"#;
        let (ast, _) = parse_source(FileId(0), src);
        let (_, hdiags) = check_module(&ast);
        assert_eq!(hdiags.len(), 2);
        assert_eq!(hdiags[0].code, "E0301");
        assert_eq!(hdiags[1].code, "E0302");
    }

    #[test]
    fn test_strict_type_checking_and_purity_modifiers() {
        let src = r#"package main
func HybridOp(q qubit) {
    m := measure(q)
}
func BadTypes(x int, q qubit) -> int {
    var s string = 42
    x = "hello"
    adj HybridOp(q)
    ctrl(q) HybridOp(q)
    if 123 {
        return "wrong"
    }
}
"#;
        let (ast, pdiags) = parse_source(FileId(0), src);
        assert!(pdiags.is_empty(), "{:?}", pdiags);
        let (_, hdiags) = check_module(&ast);
        let codes: Vec<&str> = hdiags.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains(&"E0310"), "expected type mismatch E0310, got {:?}", codes);
        assert!(codes.contains(&"E0312"), "expected return mismatch/missing return E0312, got {:?}", codes);
        assert!(codes.contains(&"E0313"), "expected non-unitary modifier E0313, got {:?}", codes);
    }

    #[test]
    fn test_active_conjugation_mutation_guard_e0404() {
        let src = r#"package main
func Compute(x qubit, anc qubit) qfree {
    CX(x, anc)
}
func BadMutate(x qubit, out qubit) unitary {
    anc := qalloc()
    Compute(x, anc)
    defer adj Compute(x, anc) -> anc
    X(x)
    CX(anc, out)
}
"#;
        let (ast, pdiags) = parse_source(FileId(0), src);
        assert!(pdiags.is_empty());
        let (_, hdiags) = check_module(&ast);
        assert!(
            hdiags.iter().any(|d| d.code == "E0404"),
            "expected E0404 ActiveConjugationMutation, got {:?}",
            hdiags
        );
    }

    #[test]
    fn test_branch_sensitive_ancilla_leak_and_lexical_scope() {
        let src = r#"package main
func BranchLeak(flag bool, x qubit) unitary {
    anc := qalloc()
    CX(x, anc)
    if flag {
        defer adj CX(x, anc) -> anc
        Z(anc)
    }
}
"#;
        let (ast, _) = parse_source(FileId(0), src);
        let (_, hdiags) = check_module(&ast);
        assert!(
            hdiags.iter().any(|d| d.code == "E0401"),
            "expected branch-sensitive E0401 leak when else branch doesn't uncompute, got {:?}",
            hdiags
        );
    }

    #[test]
    fn test_const_expr_evaluation_and_quantum_struct_linearity() {
        let src = r#"package main
const BASE = 2
const WIDTH = BASE * 2

type QPair struct {
    a qubit
    b qubit
}

func TestWidth(r qreg[WIDTH]) unitary {
    H(r[:])
}

func BadCopyStruct(p QPair) unitary {
    p2 := p
}
"#;
        let (ast, pdiags) = parse_source(FileId(0), src);
        assert!(pdiags.is_empty(), "{:?}", pdiags);
        let (hir, hdiags) = check_module(&ast);
        assert_eq!(hir.consts.get("WIDTH"), Some(&4));
        assert!(
            hdiags.iter().any(|d| d.code == "E0402"),
            "expected E0402 LinearTypeCopy on struct containing qubits, got {:?}",
            hdiags
        );
    }
}
