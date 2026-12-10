//! `qgo_hir::monomorphize`:
//! - Resolves `type Alias = T` aliases across the AST.
//! - Lowers Go-style methods `func (r T) M(...)` to `T__M(r T, ...)` and rewrites `obj.M(...)` calls.
//! - Monomorphizes const-generic (`func QFT[const N int](reg qreg[N])`), type-generic (`func Map[T, U](...)`),
//!   and higher-order quantum oracle functions (`func Grover[const N int](reg qreg[N], oracle func(...) qfree)`).

use std::collections::{HashMap, HashSet};
use qgo_syntax::{
    Block, ConstExpr, Expr, FuncDecl, GenericArg, ModKind, Param, SourceFile, Stmt, SwitchCase,
    TopLevelDecl, TypeExpr,
};

pub fn monomorphize_ast(ast: &SourceFile) -> SourceFile {
    let mut out = ast.clone();

    // 1. Collect type aliases & resolve them everywhere
    let mut aliases: HashMap<String, TypeExpr> = HashMap::new();
    for item in &out.items {
        if let TopLevelDecl::TypeAlias(ta) = item {
            aliases.insert(ta.name.clone(), ta.target.clone());
        }
    }
    if !aliases.is_empty() {
        for item in &mut out.items {
            substitute_aliases_in_item(item, &aliases);
        }
    }

    // 2. Lower Go-style struct methods `func (r TypeName) Name(...)` -> `TypeName__Name(r TypeName, ...)`
    let mut method_table: HashMap<(String, String), String> = HashMap::new();
    for item in &mut out.items {
        if let TopLevelDecl::Func(f) = item {
            if let Some(recv) = f.receiver.take() {
                if let TypeExpr::Named(type_name) = &recv.ty {
                    let mangled = format!("{}__{}", type_name, f.name);
                    method_table.insert((type_name.clone(), f.name.clone()), mangled.clone());
                    f.name = mangled;
                    f.params.insert(0, recv);
                }
            }
        }
    }
    if !method_table.is_empty() {
        for item in &mut out.items {
            if let TopLevelDecl::Func(f) = item {
                let mut var_struct_types: HashMap<String, String> = HashMap::new();
                for p in &f.params {
                    if let TypeExpr::Named(sn) = &p.ty {
                        var_struct_types.insert(p.name.clone(), sn.clone());
                    }
                }
                rewrite_methods_in_block(&mut f.body, &method_table, &mut var_struct_types);
            }
        }
    }

    // 3. Collect compile-time integer constants and generic/higher-order function templates
    let mut consts: HashMap<String, usize> = HashMap::new();
    let mut templates: HashMap<String, FuncDecl> = HashMap::new();
    let mut known_funcs: HashSet<String> = HashSet::new();

    for item in &out.items {
        match item {
            TopLevelDecl::Const(c) => {
                if let Expr::IntLit(n, _) = c.value {
                    if n >= 0 {
                        consts.insert(c.name.clone(), n as usize);
                    }
                }
            }
            TopLevelDecl::Func(f) => {
                known_funcs.insert(f.name.clone());
                let has_func_param = f.params.iter().any(|p| matches!(p.ty, TypeExpr::Func { .. }));
                if !f.type_params.is_empty() || has_func_param {
                    templates.insert(f.name.clone(), f.clone());
                }
            }
            _ => {}
        }
    }

    if templates.is_empty() {
        return out;
    }

    // 4. Fixed-point monomorphization of all generic & higher-order call sites
    let mut generated: Vec<FuncDecl> = Vec::new();
    let mut generated_names: HashSet<String> = HashSet::new();

    let mut work_items: Vec<TopLevelDecl> = out.items.clone();
    for pass in 0..8 {
        let prev_gen_count = generated.len();
        for item in &mut work_items {
            if let TopLevelDecl::Func(f) = item {
                if !f.type_params.is_empty() {
                    continue; // don't instantiate inside unspecialized generic template body
                }
                let mut var_widths: HashMap<String, usize> = HashMap::new();
                for p in &f.params {
                    if let Some(w) = static_qwidth(&p.ty, &consts) {
                        var_widths.insert(p.name.clone(), w);
                    }
                }
                rewrite_generic_calls_in_block(
                    &mut f.body,
                    &templates,
                    &known_funcs,
                    &consts,
                    &mut var_widths,
                    &mut generated,
                    &mut generated_names,
                );
            }
        }
        // Also process newly generated concrete functions (they may call other generic functions!)
        let start_idx = prev_gen_count;
        let end_idx = generated.len();
        if end_idx > start_idx {
            let newly = generated[start_idx..end_idx].to_vec();
            for nf in newly {
                known_funcs.insert(nf.name.clone());
                work_items.push(TopLevelDecl::Func(nf));
            }
        } else if pass > 0 {
            break;
        }
    }

    // Keep non-generic functions + all specialized functions (remove unspecialized generic templates so HIR/MIR see only concrete functions)
    let mut final_items = Vec::new();
    for item in work_items {
        match &item {
            TopLevelDecl::Func(f) if !f.type_params.is_empty() => {
                // Template retained only if never instantiated (wait: drop uninstantiated templates from concrete MIR/VM)
                continue;
            }
            _ => final_items.push(item),
        }
    }

    out.items = final_items;
    out
}

fn static_qwidth(ty: &TypeExpr, consts: &HashMap<String, usize>) -> Option<usize> {
    match ty {
        TypeExpr::Qubit => Some(1),
        TypeExpr::QReg(c) | TypeExpr::QInt(c) | TypeExpr::QFixed(c, _) => c.resolve_static(consts),
        _ => None,
    }
}

fn substitute_aliases_in_type(ty: &mut TypeExpr, aliases: &HashMap<String, TypeExpr>) {
    match ty {
        TypeExpr::Named(name) => {
            if let Some(target) = aliases.get(name) {
                *ty = target.clone();
                substitute_aliases_in_type(ty, aliases);
            }
        }
        TypeExpr::Array(_, inner) | TypeExpr::Slice(inner) | TypeExpr::Chan(inner) => {
            substitute_aliases_in_type(inner, aliases);
        }
        TypeExpr::Map(k, v) => {
            substitute_aliases_in_type(k, aliases);
            substitute_aliases_in_type(v, aliases);
        }
        TypeExpr::Tuple(ts) => {
            for t in ts {
                substitute_aliases_in_type(t, aliases);
            }
        }
        TypeExpr::Func { params, ret_ty, .. } => {
            for p in params {
                substitute_aliases_in_type(p, aliases);
            }
            if let Some(r) = ret_ty {
                substitute_aliases_in_type(r, aliases);
            }
        }
        _ => {}
    }
}

fn substitute_aliases_in_item(item: &mut TopLevelDecl, aliases: &HashMap<String, TypeExpr>) {
    match item {
        TopLevelDecl::Struct(s) => {
            for f in &mut s.fields {
                substitute_aliases_in_type(&mut f.ty, aliases);
            }
        }
        TopLevelDecl::Func(f) => {
            if let Some(r) = &mut f.receiver {
                substitute_aliases_in_type(&mut r.ty, aliases);
            }
            for p in &mut f.params {
                substitute_aliases_in_type(&mut p.ty, aliases);
            }
            if let Some(rt) = &mut f.ret_ty {
                substitute_aliases_in_type(rt, aliases);
            }
        }
        TopLevelDecl::Const(c) => {
            if let Some(t) = &mut c.ty {
                substitute_aliases_in_type(t, aliases);
            }
        }
        _ => {}
    }
}

fn rewrite_methods_in_block(
    block: &mut Block,
    method_table: &HashMap<(String, String), String>,
    var_types: &mut HashMap<String, String>,
) {
    for stmt in &mut block.stmts {
        rewrite_methods_in_stmt(stmt, method_table, var_types);
    }
}

fn rewrite_methods_in_stmt(
    stmt: &mut Stmt,
    method_table: &HashMap<(String, String), String>,
    var_types: &mut HashMap<String, String>,
) {
    match stmt {
        Stmt::Decl { name, ty, init, .. } => {
            rewrite_methods_in_expr(init, method_table, var_types);
            if let Some(TypeExpr::Named(sn)) = ty {
                var_types.insert(name.clone(), sn.clone());
            } else if let Expr::StructLit { name: sn, .. } = init {
                var_types.insert(name.clone(), sn.clone());
            }
        }
        Stmt::MultiDecl { init, .. } => rewrite_methods_in_expr(init, method_table, var_types),
        Stmt::Assign { target, value, .. } => {
            rewrite_methods_in_expr(target, method_table, var_types);
            rewrite_methods_in_expr(value, method_table, var_types);
        }
        Stmt::MultiAssign { targets, value, .. } => {
            for t in targets {
                rewrite_methods_in_expr(t, method_table, var_types);
            }
            rewrite_methods_in_expr(value, method_table, var_types);
        }
        Stmt::DeferAdj { call, .. } | Stmt::DeferCall { call, .. } | Stmt::Go { call, .. } => {
            rewrite_methods_in_expr(call, method_table, var_types);
        }
        Stmt::ChanSend { chan, value, .. } => {
            rewrite_methods_in_expr(chan, method_table, var_types);
            rewrite_methods_in_expr(value, method_table, var_types);
        }
        Stmt::Select {
            cases,
            default_block,
            ..
        } => {
            for c in cases {
                match &mut c.kind {
                    qgo_syntax::SelectCaseKind::Recv { chan, .. } => {
                        rewrite_methods_in_expr(chan, method_table, var_types);
                    }
                    qgo_syntax::SelectCaseKind::Send { chan, value } => {
                        rewrite_methods_in_expr(chan, method_table, var_types);
                        rewrite_methods_in_expr(value, method_table, var_types);
                    }
                }
                for s in &mut c.body {
                    rewrite_methods_in_stmt(s, method_table, var_types);
                }
            }
            if let Some(def) = default_block {
                for s in def {
                    rewrite_methods_in_stmt(s, method_table, var_types);
                }
            }
        }
        Stmt::QuantumMod { body, .. } => rewrite_methods_in_stmt(body, method_table, var_types),
        Stmt::If {
            cond,
            then_block,
            else_block,
            ..
        } => {
            rewrite_methods_in_expr(cond, method_table, var_types);
            rewrite_methods_in_block(then_block, method_table, var_types);
            if let Some(eb) = else_block {
                rewrite_methods_in_block(eb, method_table, var_types);
            }
        }
        Stmt::Switch {
            tag,
            cases,
            default_block,
            ..
        } => {
            if let Some(t) = tag {
                rewrite_methods_in_expr(t, method_table, var_types);
            }
            for c in cases {
                for v in &mut c.values {
                    rewrite_methods_in_expr(v, method_table, var_types);
                }
                for s in &mut c.body {
                    rewrite_methods_in_stmt(s, method_table, var_types);
                }
            }
            if let Some(def) = default_block {
                for s in def {
                    rewrite_methods_in_stmt(s, method_table, var_types);
                }
            }
        }
        Stmt::For {
            init,
            cond,
            post,
            body,
            ..
        } => {
            if let Some(i) = init {
                rewrite_methods_in_stmt(i, method_table, var_types);
            }
            if let Some(c) = cond {
                rewrite_methods_in_expr(c, method_table, var_types);
            }
            if let Some(p) = post {
                rewrite_methods_in_stmt(p, method_table, var_types);
            }
            rewrite_methods_in_block(body, method_table, var_types);
        }
        Stmt::ForRange { iter, body, .. } => {
            rewrite_methods_in_expr(iter, method_table, var_types);
            rewrite_methods_in_block(body, method_table, var_types);
        }
        Stmt::Return { value, .. } => {
            if let Some(v) = value {
                rewrite_methods_in_expr(v, method_table, var_types);
            }
        }
        Stmt::Block(b) => rewrite_methods_in_block(b, method_table, var_types),
        Stmt::Expr { expr, .. } => rewrite_methods_in_expr(expr, method_table, var_types),
        Stmt::Break(_) | Stmt::Continue(_) => {}
    }
}

fn rewrite_methods_in_expr(
    expr: &mut Expr,
    method_table: &HashMap<(String, String), String>,
    var_types: &HashMap<String, String>,
) {
    match expr {
        Expr::MethodCall {
            receiver,
            method,
            type_args,
            args,
            span,
        } => {
            rewrite_methods_in_expr(receiver, method_table, var_types);
            for a in args.iter_mut() {
                rewrite_methods_in_expr(a, method_table, var_types);
            }
            let recv_type = match receiver.as_ref() {
                Expr::Ident(vname, _) => var_types.get(vname).cloned(),
                Expr::StructLit { name, .. } => Some(name.clone()),
                _ => None,
            };
            if let Some(sn) = recv_type {
                if let Some(mangled) = method_table.get(&(sn, method.clone())) {
                    let mut new_args = Vec::with_capacity(args.len() + 1);
                    new_args.push((**receiver).clone());
                    new_args.append(args);
                    let sp = *span;
                    if type_args.is_empty() {
                        *expr = Expr::Call {
                            callee: mangled.clone(),
                            args: new_args,
                            span: sp,
                        };
                    } else {
                        *expr = Expr::GenericCall {
                            callee: mangled.clone(),
                            type_args: std::mem::take(type_args),
                            args: new_args,
                            span: sp,
                        };
                    }
                }
            }
        }
        Expr::Call { args, .. } | Expr::GenericCall { args, .. } => {
            for a in args {
                rewrite_methods_in_expr(a, method_table, var_types);
            }
        }
        Expr::Binary { lhs, rhs, .. } => {
            rewrite_methods_in_expr(lhs, method_table, var_types);
            rewrite_methods_in_expr(rhs, method_table, var_types);
        }
        Expr::Unary { expr: inner, .. }
        | Expr::QuantumMod { expr: inner, .. }
        | Expr::FieldAccess { base: inner, .. }
        | Expr::Measure { arg: inner, .. }
        | Expr::ChanRecv { chan: inner, .. } => {
            rewrite_methods_in_expr(inner, method_table, var_types);
        }
        Expr::MakeChan { cap: Some(c), .. } => {
            rewrite_methods_in_expr(c, method_table, var_types);
        }
        Expr::Index { base, index, .. } => {
            rewrite_methods_in_expr(base, method_table, var_types);
            rewrite_methods_in_expr(index, method_table, var_types);
        }
        Expr::Slice { base, start, end, .. } => {
            rewrite_methods_in_expr(base, method_table, var_types);
            if let Some(s) = start {
                rewrite_methods_in_expr(s, method_table, var_types);
            }
            if let Some(e) = end {
                rewrite_methods_in_expr(e, method_table, var_types);
            }
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                rewrite_methods_in_expr(v, method_table, var_types);
            }
        }
        Expr::SliceLit { elems, .. } | Expr::TupleLit { elems, .. } => {
            for e in elems {
                rewrite_methods_in_expr(e, method_table, var_types);
            }
        }
        Expr::MapLit { entries, .. } => {
            for (k, v) in entries {
                rewrite_methods_in_expr(k, method_table, var_types);
                rewrite_methods_in_expr(v, method_table, var_types);
            }
        }
        _ => {}
    }
}

fn rewrite_generic_calls_in_block(
    block: &mut Block,
    templates: &HashMap<String, FuncDecl>,
    known_funcs: &HashSet<String>,
    consts: &HashMap<String, usize>,
    var_widths: &mut HashMap<String, usize>,
    generated: &mut Vec<FuncDecl>,
    generated_names: &mut HashSet<String>,
) {
    for stmt in &mut block.stmts {
        rewrite_generic_calls_in_stmt(
            stmt,
            templates,
            known_funcs,
            consts,
            var_widths,
            generated,
            generated_names,
        );
    }
}

fn rewrite_generic_calls_in_stmt(
    stmt: &mut Stmt,
    templates: &HashMap<String, FuncDecl>,
    known_funcs: &HashSet<String>,
    consts: &HashMap<String, usize>,
    var_widths: &mut HashMap<String, usize>,
    generated: &mut Vec<FuncDecl>,
    generated_names: &mut HashSet<String>,
) {
    match stmt {
        Stmt::Decl { name, ty, init, .. } => {
            rewrite_generic_calls_in_expr(
                init,
                templates,
                known_funcs,
                consts,
                var_widths,
                generated,
                generated_names,
            );
            if let Some(t) = ty {
                if let Some(w) = static_qwidth(t, consts) {
                    var_widths.insert(name.clone(), w);
                }
            } else if let Expr::QAlloc { size, ty_override, .. } = init {
                let w = if let Some(t) = ty_override {
                    static_qwidth(t, consts).unwrap_or(1)
                } else if let Some(c) = size {
                    c.resolve_static(consts).unwrap_or(1)
                } else {
                    1
                };
                var_widths.insert(name.clone(), w);
            }
        }
        Stmt::MultiDecl { init, .. } => rewrite_generic_calls_in_expr(
            init, templates, known_funcs, consts, var_widths, generated, generated_names,
        ),
        Stmt::Assign { target, value, .. } => {
            rewrite_generic_calls_in_expr(
                target, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
            rewrite_generic_calls_in_expr(
                value, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
        }
        Stmt::MultiAssign { targets, value, .. } => {
            for t in targets {
                rewrite_generic_calls_in_expr(
                    t, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
            rewrite_generic_calls_in_expr(
                value, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
        }
        Stmt::DeferAdj { call, .. } | Stmt::DeferCall { call, .. } => {
            rewrite_generic_calls_in_expr(
                call, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
        }
        Stmt::QuantumMod { body, .. } => rewrite_generic_calls_in_stmt(
            body, templates, known_funcs, consts, var_widths, generated, generated_names,
        ),
        Stmt::If {
            cond,
            then_block,
            else_block,
            ..
        } => {
            rewrite_generic_calls_in_expr(
                cond, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
            rewrite_generic_calls_in_block(
                then_block, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
            if let Some(eb) = else_block {
                rewrite_generic_calls_in_block(
                    eb, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
        }
        Stmt::Switch {
            tag,
            cases,
            default_block,
            ..
        } => {
            if let Some(t) = tag {
                rewrite_generic_calls_in_expr(
                    t, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
            for c in cases {
                for v in &mut c.values {
                    rewrite_generic_calls_in_expr(
                        v, templates, known_funcs, consts, var_widths, generated, generated_names,
                    );
                }
                for s in &mut c.body {
                    rewrite_generic_calls_in_stmt(
                        s, templates, known_funcs, consts, var_widths, generated, generated_names,
                    );
                }
            }
            if let Some(def) = default_block {
                for s in def {
                    rewrite_generic_calls_in_stmt(
                        s, templates, known_funcs, consts, var_widths, generated, generated_names,
                    );
                }
            }
        }
        Stmt::For {
            init,
            cond,
            post,
            body,
            ..
        } => {
            if let Some(i) = init {
                rewrite_generic_calls_in_stmt(
                    i, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
            if let Some(c) = cond {
                rewrite_generic_calls_in_expr(
                    c, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
            if let Some(p) = post {
                rewrite_generic_calls_in_stmt(
                    p, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
            rewrite_generic_calls_in_block(
                body, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
        }
        Stmt::ForRange { iter, body, .. } => {
            rewrite_generic_calls_in_expr(
                iter, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
            rewrite_generic_calls_in_block(
                body, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
        }
        Stmt::Return { value, .. } => {
            if let Some(v) = value {
                rewrite_generic_calls_in_expr(
                    v, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
        }
        Stmt::Block(b) => rewrite_generic_calls_in_block(
            b, templates, known_funcs, consts, var_widths, generated, generated_names,
        ),
        Stmt::Expr { expr, .. } | Stmt::Go { call: expr, .. } => rewrite_generic_calls_in_expr(
            expr, templates, known_funcs, consts, var_widths, generated, generated_names,
        ),
        Stmt::ChanSend { chan, value, .. } => {
            rewrite_generic_calls_in_expr(
                chan, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
            rewrite_generic_calls_in_expr(
                value, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
        }
        Stmt::Select {
            cases,
            default_block,
            ..
        } => {
            for c in cases {
                match &mut c.kind {
                    qgo_syntax::SelectCaseKind::Recv { chan, .. } => {
                        rewrite_generic_calls_in_expr(
                            chan, templates, known_funcs, consts, var_widths, generated, generated_names,
                        );
                    }
                    qgo_syntax::SelectCaseKind::Send { chan, value } => {
                        rewrite_generic_calls_in_expr(
                            chan, templates, known_funcs, consts, var_widths, generated, generated_names,
                        );
                        rewrite_generic_calls_in_expr(
                            value, templates, known_funcs, consts, var_widths, generated, generated_names,
                        );
                    }
                }
                for s in &mut c.body {
                    rewrite_generic_calls_in_stmt(
                        s, templates, known_funcs, consts, var_widths, generated, generated_names,
                    );
                }
            }
            if let Some(def) = default_block {
                for s in def {
                    rewrite_generic_calls_in_stmt(
                        s, templates, known_funcs, consts, var_widths, generated, generated_names,
                    );
                }
            }
        }
        Stmt::Break(_) | Stmt::Continue(_) => {}
    }
}

fn rewrite_generic_calls_in_expr(
    expr: &mut Expr,
    templates: &HashMap<String, FuncDecl>,
    known_funcs: &HashSet<String>,
    consts: &HashMap<String, usize>,
    var_widths: &HashMap<String, usize>,
    generated: &mut Vec<FuncDecl>,
    generated_names: &mut HashSet<String>,
) {
    match expr {
        Expr::GenericCall {
            callee,
            type_args,
            args,
            span,
        } => {
            for a in args.iter_mut() {
                rewrite_generic_calls_in_expr(
                    a, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
            if let Some(tmpl) = templates.get(callee) {
                let (mangled, remaining_args) = instantiate_template(
                    tmpl,
                    type_args,
                    args,
                    known_funcs,
                    consts,
                    var_widths,
                    generated,
                    generated_names,
                );
                let sp = *span;
                *expr = Expr::Call {
                    callee: mangled,
                    args: remaining_args,
                    span: sp,
                };
            }
        }
        Expr::Call { callee, args, span } => {
            for a in args.iter_mut() {
                rewrite_generic_calls_in_expr(
                    a, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
            if let Some(tmpl) = templates.get(callee) {
                // Only specialize if template has type_params OR an argument is a known function name passed to a func(...) param
                let has_fn_arg = tmpl.params.iter().zip(args.iter()).any(|(p, a)| {
                    matches!(p.ty, TypeExpr::Func { .. })
                        && matches!(a, Expr::Ident(n, _) if known_funcs.contains(n))
                });
                if !tmpl.type_params.is_empty() || has_fn_arg {
                    let (mangled, remaining_args) = instantiate_template(
                        tmpl,
                        &[],
                        args,
                        known_funcs,
                        consts,
                        var_widths,
                        generated,
                        generated_names,
                    );
                    let sp = *span;
                    *expr = Expr::Call {
                        callee: mangled,
                        args: remaining_args,
                        span: sp,
                    };
                }
            }
        }
        Expr::QuantumMod { expr: inner, .. }
        | Expr::Unary { expr: inner, .. }
        | Expr::FieldAccess { base: inner, .. }
        | Expr::Measure { arg: inner, .. } => {
            rewrite_generic_calls_in_expr(
                inner, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
        }
        Expr::Binary { lhs, rhs, .. } => {
            rewrite_generic_calls_in_expr(
                lhs, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
            rewrite_generic_calls_in_expr(
                rhs, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
        }
        Expr::Index { base, index, .. } => {
            rewrite_generic_calls_in_expr(
                base, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
            rewrite_generic_calls_in_expr(
                index, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
        }
        Expr::Slice { base, start, end, .. } => {
            rewrite_generic_calls_in_expr(
                base, templates, known_funcs, consts, var_widths, generated, generated_names,
            );
            if let Some(s) = start {
                rewrite_generic_calls_in_expr(
                    s, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
            if let Some(e) = end {
                rewrite_generic_calls_in_expr(
                    e, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                rewrite_generic_calls_in_expr(
                    v, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
        }
        Expr::SliceLit { elems, .. } | Expr::TupleLit { elems, .. } => {
            for e in elems {
                rewrite_generic_calls_in_expr(
                    e, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
        }
        Expr::MapLit { entries, .. } => {
            for (k, v) in entries {
                rewrite_generic_calls_in_expr(
                    k, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
                rewrite_generic_calls_in_expr(
                    v, templates, known_funcs, consts, var_widths, generated, generated_names,
                );
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn instantiate_template(
    tmpl: &FuncDecl,
    explicit_type_args: &[GenericArg],
    call_args: &[Expr],
    known_funcs: &HashSet<String>,
    consts: &HashMap<String, usize>,
    var_widths: &HashMap<String, usize>,
    generated: &mut Vec<FuncDecl>,
    generated_names: &mut HashSet<String>,
) -> (String, Vec<Expr>) {
    let mut const_subst: HashMap<String, usize> = HashMap::new();
    let mut type_subst: HashMap<String, TypeExpr> = HashMap::new();
    let mut func_param_subst: HashMap<String, String> = HashMap::new();
    let mut mangle_parts: Vec<String> = vec![tmpl.name.clone()];

    // 1. Bind explicit generic arguments
    for (gp, ga) in tmpl.type_params.iter().zip(explicit_type_args.iter()) {
        match ga {
            GenericArg::Const(ce) => {
                let val = ce.resolve_static(consts).unwrap_or(1);
                const_subst.insert(gp.name.clone(), val);
                mangle_parts.push(val.to_string());
            }
            GenericArg::Type(te) => {
                if gp.is_const {
                    if let TypeExpr::Named(cname) = te {
                        if let Some(&val) = consts.get(cname) {
                            const_subst.insert(gp.name.clone(), val);
                            mangle_parts.push(val.to_string());
                            continue;
                        }
                    }
                }
                type_subst.insert(gp.name.clone(), te.clone());
                mangle_parts.push(sanitize_type_name(&te.to_string()));
            }
        }
    }

    // 2. Infer omitted const generic parameters from quantum register argument widths!
    for (param, arg) in tmpl.params.iter().zip(call_args.iter()) {
        if let TypeExpr::QReg(ConstExpr::Ident(cname))
        | TypeExpr::QInt(ConstExpr::Ident(cname))
        | TypeExpr::QFixed(ConstExpr::Ident(cname), _) = &param.ty
        {
            if !const_subst.contains_key(cname)
                && tmpl.type_params.iter().any(|gp| gp.name == *cname)
            {
                if let Expr::Ident(vname, _) = arg {
                    if let Some(&w) = var_widths.get(vname) {
                        const_subst.insert(cname.clone(), w);
                        mangle_parts.push(w.to_string());
                    }
                }
            }
        }
    }

    // 3. Specialize higher-order function/oracle parameters when passed a concrete function name
    let mut remaining_args = Vec::new();
    let mut remaining_params = Vec::new();
    for (idx, param) in tmpl.params.iter().enumerate() {
        if let Some(arg) = call_args.get(idx) {
            if matches!(param.ty, TypeExpr::Func { .. }) {
                if let Expr::Ident(fn_name, _) = arg {
                    if known_funcs.contains(fn_name) {
                        func_param_subst.insert(param.name.clone(), fn_name.clone());
                        mangle_parts.push(fn_name.clone());
                        continue;
                    }
                }
            }
            remaining_args.push(arg.clone());
        }
        remaining_params.push(param.clone());
    }

    let mangled = mangle_parts.join("__");
    if generated_names.insert(mangled.clone()) {
        let mut spec = tmpl.clone();
        spec.name = mangled.clone();
        spec.type_params.clear();
        spec.params = remaining_params
            .into_iter()
            .map(|mut p| {
                p.ty = subst_type_expr(&p.ty, &const_subst, &type_subst);
                p
            })
            .collect();
        spec.ret_ty = spec
            .ret_ty
            .as_ref()
            .map(|rt| subst_type_expr(rt, &const_subst, &type_subst));
        spec.body = subst_block(&spec.body, &const_subst, &type_subst, &func_param_subst);
        generated.push(spec);
    }

    (mangled, remaining_args)
}

fn sanitize_type_name(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect()
}

fn subst_const_expr(c: &ConstExpr, const_subst: &HashMap<String, usize>) -> ConstExpr {
    match c {
        ConstExpr::Int(n) => ConstExpr::Int(*n),
        ConstExpr::Ident(s) => {
            if let Some(&v) = const_subst.get(s) {
                ConstExpr::Int(v)
            } else {
                ConstExpr::Ident(s.clone())
            }
        }
        ConstExpr::BinOp(op, l, r) => {
            let nl = subst_const_expr(l, const_subst);
            let nr = subst_const_expr(r, const_subst);
            let combined = ConstExpr::BinOp(*op, Box::new(nl), Box::new(nr));
            if let Some(v) = combined.resolve_static(const_subst) {
                ConstExpr::Int(v)
            } else {
                combined
            }
        }
    }
}

fn subst_type_expr(
    ty: &TypeExpr,
    const_subst: &HashMap<String, usize>,
    type_subst: &HashMap<String, TypeExpr>,
) -> TypeExpr {
    match ty {
        TypeExpr::Named(s) => type_subst.get(s).cloned().unwrap_or_else(|| ty.clone()),
        TypeExpr::QReg(c) => TypeExpr::QReg(subst_const_expr(c, const_subst)),
        TypeExpr::QInt(c) => TypeExpr::QInt(subst_const_expr(c, const_subst)),
        TypeExpr::QFixed(c1, c2) => {
            TypeExpr::QFixed(subst_const_expr(c1, const_subst), subst_const_expr(c2, const_subst))
        }
        TypeExpr::Array(c, inner) => TypeExpr::Array(
            subst_const_expr(c, const_subst),
            Box::new(subst_type_expr(inner, const_subst, type_subst)),
        ),
        TypeExpr::Slice(inner) => {
            TypeExpr::Slice(Box::new(subst_type_expr(inner, const_subst, type_subst)))
        }
        TypeExpr::Map(k, v) => TypeExpr::Map(
            Box::new(subst_type_expr(k, const_subst, type_subst)),
            Box::new(subst_type_expr(v, const_subst, type_subst)),
        ),
        TypeExpr::Tuple(ts) => TypeExpr::Tuple(
            ts.iter()
                .map(|t| subst_type_expr(t, const_subst, type_subst))
                .collect(),
        ),
        TypeExpr::Func {
            params,
            purity,
            ret_ty,
        } => TypeExpr::Func {
            params: params
                .iter()
                .map(|p| subst_type_expr(p, const_subst, type_subst))
                .collect(),
            purity: *purity,
            ret_ty: ret_ty
                .as_ref()
                .map(|r| Box::new(subst_type_expr(r, const_subst, type_subst))),
        },
        other => other.clone(),
    }
}

fn subst_block(
    block: &Block,
    const_subst: &HashMap<String, usize>,
    type_subst: &HashMap<String, TypeExpr>,
    func_subst: &HashMap<String, String>,
) -> Block {
    Block {
        stmts: block
            .stmts
            .iter()
            .map(|s| subst_stmt(s, const_subst, type_subst, func_subst))
            .collect(),
        span: block.span,
    }
}

fn subst_stmt(
    stmt: &Stmt,
    const_subst: &HashMap<String, usize>,
    type_subst: &HashMap<String, TypeExpr>,
    func_subst: &HashMap<String, String>,
) -> Stmt {
    match stmt {
        Stmt::Decl { name, ty, init, span } => Stmt::Decl {
            name: name.clone(),
            ty: ty.as_ref().map(|t| subst_type_expr(t, const_subst, type_subst)),
            init: subst_expr(init, const_subst, type_subst, func_subst),
            span: *span,
        },
        Stmt::MultiDecl { names, init, span } => Stmt::MultiDecl {
            names: names.clone(),
            init: subst_expr(init, const_subst, type_subst, func_subst),
            span: *span,
        },
        Stmt::Assign { target, value, span } => Stmt::Assign {
            target: subst_expr(target, const_subst, type_subst, func_subst),
            value: subst_expr(value, const_subst, type_subst, func_subst),
            span: *span,
        },
        Stmt::MultiAssign { targets, value, span } => Stmt::MultiAssign {
            targets: targets
                .iter()
                .map(|t| subst_expr(t, const_subst, type_subst, func_subst))
                .collect(),
            value: subst_expr(value, const_subst, type_subst, func_subst),
            span: *span,
        },
        Stmt::DeferAdj { call, target, span } => Stmt::DeferAdj {
            call: subst_expr(call, const_subst, type_subst, func_subst),
            target: target.clone(),
            span: *span,
        },
        Stmt::DeferCall { call, span } => Stmt::DeferCall {
            call: subst_expr(call, const_subst, type_subst, func_subst),
            span: *span,
        },
        Stmt::QuantumMod { kind, body, span } => Stmt::QuantumMod {
            kind: match kind {
                ModKind::Adj => ModKind::Adj,
                ModKind::Ctrl(cs) => ModKind::Ctrl(
                    cs.iter()
                        .map(|c| subst_expr(c, const_subst, type_subst, func_subst))
                        .collect(),
                ),
            },
            body: Box::new(subst_stmt(body, const_subst, type_subst, func_subst)),
            span: *span,
        },
        Stmt::If {
            cond,
            then_block,
            else_block,
            span,
        } => Stmt::If {
            cond: subst_expr(cond, const_subst, type_subst, func_subst),
            then_block: subst_block(then_block, const_subst, type_subst, func_subst),
            else_block: else_block
                .as_ref()
                .map(|b| subst_block(b, const_subst, type_subst, func_subst)),
            span: *span,
        },
        Stmt::Switch {
            tag,
            cases,
            default_block,
            span,
        } => Stmt::Switch {
            tag: tag
                .as_ref()
                .map(|e| subst_expr(e, const_subst, type_subst, func_subst)),
            cases: cases
                .iter()
                .map(|c| SwitchCase {
                    values: c
                        .values
                        .iter()
                        .map(|v| subst_expr(v, const_subst, type_subst, func_subst))
                        .collect(),
                    body: c
                        .body
                        .iter()
                        .map(|s| subst_stmt(s, const_subst, type_subst, func_subst))
                        .collect(),
                    span: c.span,
                })
                .collect(),
            default_block: default_block.as_ref().map(|bs| {
                bs.iter()
                    .map(|s| subst_stmt(s, const_subst, type_subst, func_subst))
                    .collect()
            }),
            span: *span,
        },
        Stmt::For {
            init,
            cond,
            post,
            body,
            span,
        } => Stmt::For {
            init: init
                .as_ref()
                .map(|s| Box::new(subst_stmt(s, const_subst, type_subst, func_subst))),
            cond: cond
                .as_ref()
                .map(|e| subst_expr(e, const_subst, type_subst, func_subst)),
            post: post
                .as_ref()
                .map(|s| Box::new(subst_stmt(s, const_subst, type_subst, func_subst))),
            body: subst_block(body, const_subst, type_subst, func_subst),
            span: *span,
        },
        Stmt::ForRange {
            key,
            val,
            iter,
            body,
            span,
        } => Stmt::ForRange {
            key: key.clone(),
            val: val.clone(),
            iter: subst_expr(iter, const_subst, type_subst, func_subst),
            body: subst_block(body, const_subst, type_subst, func_subst),
            span: *span,
        },
        Stmt::Return { value, span } => Stmt::Return {
            value: value
                .as_ref()
                .map(|v| subst_expr(v, const_subst, type_subst, func_subst)),
            span: *span,
        },
        Stmt::Break(s) => Stmt::Break(*s),
        Stmt::Continue(s) => Stmt::Continue(*s),
        Stmt::Block(b) => Stmt::Block(subst_block(b, const_subst, type_subst, func_subst)),
        Stmt::Expr { expr, span } => Stmt::Expr {
            expr: subst_expr(expr, const_subst, type_subst, func_subst),
            span: *span,
        },
        Stmt::Go { call, span } => Stmt::Go {
            call: subst_expr(call, const_subst, type_subst, func_subst),
            span: *span,
        },
        Stmt::ChanSend { chan, value, span } => Stmt::ChanSend {
            chan: subst_expr(chan, const_subst, type_subst, func_subst),
            value: subst_expr(value, const_subst, type_subst, func_subst),
            span: *span,
        },
        Stmt::Select {
            cases,
            default_block,
            span,
        } => Stmt::Select {
            cases: cases
                .iter()
                .map(|c| qgo_syntax::SelectCase {
                    kind: match &c.kind {
                        qgo_syntax::SelectCaseKind::Recv { var, chan } => {
                            qgo_syntax::SelectCaseKind::Recv {
                                var: var.clone(),
                                chan: subst_expr(chan, const_subst, type_subst, func_subst),
                            }
                        }
                        qgo_syntax::SelectCaseKind::Send { chan, value } => {
                            qgo_syntax::SelectCaseKind::Send {
                                chan: subst_expr(chan, const_subst, type_subst, func_subst),
                                value: subst_expr(value, const_subst, type_subst, func_subst),
                            }
                        }
                    },
                    body: c
                        .body
                        .iter()
                        .map(|s| subst_stmt(s, const_subst, type_subst, func_subst))
                        .collect(),
                    span: c.span,
                })
                .collect(),
            default_block: default_block.as_ref().map(|d| {
                d.iter()
                    .map(|s| subst_stmt(s, const_subst, type_subst, func_subst))
                    .collect()
            }),
            span: *span,
        },
    }
}

fn subst_expr(
    expr: &Expr,
    const_subst: &HashMap<String, usize>,
    type_subst: &HashMap<String, TypeExpr>,
    func_subst: &HashMap<String, String>,
) -> Expr {
    match expr {
        Expr::Ident(s, span) => {
            if let Some(&v) = const_subst.get(s) {
                Expr::IntLit(v as i64, *span)
            } else if let Some(fn_name) = func_subst.get(s) {
                Expr::Ident(fn_name.clone(), *span)
            } else {
                expr.clone()
            }
        }
        Expr::Call { callee, args, span } => {
            let new_callee = func_subst
                .get(callee)
                .cloned()
                .unwrap_or_else(|| callee.clone());
            Expr::Call {
                callee: new_callee,
                args: args
                    .iter()
                    .map(|a| subst_expr(a, const_subst, type_subst, func_subst))
                    .collect(),
                span: *span,
            }
        }
        Expr::GenericCall {
            callee,
            type_args,
            args,
            span,
        } => {
            let new_callee = func_subst
                .get(callee)
                .cloned()
                .unwrap_or_else(|| callee.clone());
            let new_targs = type_args
                .iter()
                .map(|ga| match ga {
                    GenericArg::Const(c) => GenericArg::Const(subst_const_expr(c, const_subst)),
                    GenericArg::Type(t) => {
                        GenericArg::Type(subst_type_expr(t, const_subst, type_subst))
                    }
                })
                .collect();
            Expr::GenericCall {
                callee: new_callee,
                type_args: new_targs,
                args: args
                    .iter()
                    .map(|a| subst_expr(a, const_subst, type_subst, func_subst))
                    .collect(),
                span: *span,
            }
        }
        Expr::MethodCall {
            receiver,
            method,
            type_args,
            args,
            span,
        } => Expr::MethodCall {
            receiver: Box::new(subst_expr(receiver, const_subst, type_subst, func_subst)),
            method: method.clone(),
            type_args: type_args
                .iter()
                .map(|ga| match ga {
                    GenericArg::Const(c) => GenericArg::Const(subst_const_expr(c, const_subst)),
                    GenericArg::Type(t) => {
                        GenericArg::Type(subst_type_expr(t, const_subst, type_subst))
                    }
                })
                .collect(),
            args: args
                .iter()
                .map(|a| subst_expr(a, const_subst, type_subst, func_subst))
                .collect(),
            span: *span,
        },
        Expr::QAlloc {
            size,
            ty_override,
            span,
        } => Expr::QAlloc {
            size: size.as_ref().map(|c| subst_const_expr(c, const_subst)),
            ty_override: ty_override
                .as_ref()
                .map(|t| subst_type_expr(t, const_subst, type_subst)),
            span: *span,
        },
        Expr::Measure { arg, span } => Expr::Measure {
            arg: Box::new(subst_expr(arg, const_subst, type_subst, func_subst)),
            span: *span,
        },
        Expr::Index { base, index, span } => Expr::Index {
            base: Box::new(subst_expr(base, const_subst, type_subst, func_subst)),
            index: Box::new(subst_expr(index, const_subst, type_subst, func_subst)),
            span: *span,
        },
        Expr::Slice {
            base,
            start,
            end,
            span,
        } => Expr::Slice {
            base: Box::new(subst_expr(base, const_subst, type_subst, func_subst)),
            start: start
                .as_ref()
                .map(|e| Box::new(subst_expr(e, const_subst, type_subst, func_subst))),
            end: end
                .as_ref()
                .map(|e| Box::new(subst_expr(e, const_subst, type_subst, func_subst))),
            span: *span,
        },
        Expr::Binary { op, lhs, rhs, span } => Expr::Binary {
            op: *op,
            lhs: Box::new(subst_expr(lhs, const_subst, type_subst, func_subst)),
            rhs: Box::new(subst_expr(rhs, const_subst, type_subst, func_subst)),
            span: *span,
        },
        Expr::Unary { op, expr: inner, span } => Expr::Unary {
            op: *op,
            expr: Box::new(subst_expr(inner, const_subst, type_subst, func_subst)),
            span: *span,
        },
        Expr::QuantumMod { kind, expr: inner, span } => Expr::QuantumMod {
            kind: match kind {
                ModKind::Adj => ModKind::Adj,
                ModKind::Ctrl(cs) => ModKind::Ctrl(
                    cs.iter()
                        .map(|c| subst_expr(c, const_subst, type_subst, func_subst))
                        .collect(),
                ),
            },
            expr: Box::new(subst_expr(inner, const_subst, type_subst, func_subst)),
            span: *span,
        },
        Expr::FieldAccess { base, field, span } => Expr::FieldAccess {
            base: Box::new(subst_expr(base, const_subst, type_subst, func_subst)),
            field: field.clone(),
            span: *span,
        },
        Expr::StructLit { name, fields, span } => Expr::StructLit {
            name: name.clone(),
            fields: fields
                .iter()
                .map(|(k, v)| (k.clone(), subst_expr(v, const_subst, type_subst, func_subst)))
                .collect(),
            span: *span,
        },
        Expr::SliceLit {
            elem_ty,
            elems,
            span,
        } => Expr::SliceLit {
            elem_ty: subst_type_expr(elem_ty, const_subst, type_subst),
            elems: elems
                .iter()
                .map(|e| subst_expr(e, const_subst, type_subst, func_subst))
                .collect(),
            span: *span,
        },
        Expr::MapLit {
            key_ty,
            val_ty,
            entries,
            span,
        } => Expr::MapLit {
            key_ty: subst_type_expr(key_ty, const_subst, type_subst),
            val_ty: subst_type_expr(val_ty, const_subst, type_subst),
            entries: entries
                .iter()
                .map(|(k, v)| {
                    (
                        subst_expr(k, const_subst, type_subst, func_subst),
                        subst_expr(v, const_subst, type_subst, func_subst),
                    )
                })
                .collect(),
            span: *span,
        },
        Expr::TupleLit { elems, span } => Expr::TupleLit {
            elems: elems
                .iter()
                .map(|e| subst_expr(e, const_subst, type_subst, func_subst))
                .collect(),
            span: *span,
        },
        Expr::FuncLit {
            params,
            purity,
            ret_ty,
            body,
            span,
        } => Expr::FuncLit {
            params: params
                .iter()
                .map(|p| Param {
                    name: p.name.clone(),
                    ty: subst_type_expr(&p.ty, const_subst, type_subst),
                    span: p.span,
                })
                .collect(),
            purity: *purity,
            ret_ty: ret_ty
                .as_ref()
                .map(|t| subst_type_expr(t, const_subst, type_subst)),
            body: subst_block(body, const_subst, type_subst, func_subst),
            span: *span,
        },
        other => other.clone(),
    }
}
