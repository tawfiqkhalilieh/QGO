//! `qgo_pkg`: Package manifest (`qgo.toml`), multi-file package loading,
//! recursive transitive import resolution with cycle detection (`E0501`),
//! missing-package diagnostics (`E0502`), Go-style visibility enforcement (`E0503`),
//! qualified symbol rewriting (`pkg.Symbol`), and content-hash build fingerprinting.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use qgo_span::{Diagnostic, SourceMap, Span};
use qgo_syntax::{
    parse_source, Block, Expr, FuncDecl, SourceFile, Stmt, TopLevelDecl, TypeExpr,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DepSpec {
    Path(PathBuf),
    Version(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageManifest {
    pub name: String,
    pub version: String,
    pub edition: String,
    pub dependencies: BTreeMap<String, DepSpec>,
}

impl PackageManifest {
    /// Parses a minimal `qgo.toml` package manifest with zero external dependencies.
    pub fn parse(src: &str) -> Result<Self, String> {
        let mut name = String::new();
        let mut version = "0.1.0".to_string();
        let mut edition = "2026".to_string();
        let mut dependencies = BTreeMap::new();
        let mut section = String::new();

        for (line_idx, raw_line) in src.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_string();
                continue;
            }
            let Some((k_raw, v_raw)) = line.split_once('=') else {
                return Err(format!("qgo.toml:{}: expected `key = value`", line_idx + 1));
            };
            let k = k_raw.trim();
            let v = v_raw.trim();
            match section.as_str() {
                "package" => match k {
                    "name" => name = unquote_toml(v)?,
                    "version" => version = unquote_toml(v)?,
                    "edition" => edition = unquote_toml(v)?,
                    _ => {}
                },
                "dependencies" => {
                    if v.starts_with('{') && v.ends_with('}') {
                        let inner = v[1..v.len() - 1].trim();
                        let mut dep_path: Option<PathBuf> = None;
                        let mut dep_ver: Option<String> = None;
                        for part in inner.split(',') {
                            if let Some((ik, iv)) = part.split_once('=') {
                                match ik.trim() {
                                    "path" => dep_path = Some(PathBuf::from(unquote_toml(iv.trim())?)),
                                    "version" => dep_ver = Some(unquote_toml(iv.trim())?),
                                    _ => {}
                                }
                            }
                        }
                        if let Some(p) = dep_path {
                            dependencies.insert(k.to_string(), DepSpec::Path(p));
                        } else if let Some(ver) = dep_ver {
                            dependencies.insert(k.to_string(), DepSpec::Version(ver));
                        }
                    } else {
                        dependencies.insert(k.to_string(), DepSpec::Version(unquote_toml(v)?));
                    }
                }
                _ => {}
            }
        }

        if name.is_empty() {
            return Err("qgo.toml: missing `[package] name = \"...\"`".to_string());
        }
        Ok(Self {
            name,
            version,
            edition,
            dependencies,
        })
    }

    pub fn load_from_dir(dir: &Path) -> Option<Result<Self, String>> {
        let path = dir.join("qgo.toml");
        if !path.is_file() {
            return None;
        }
        Some(fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|s| Self::parse(&s)))
    }

    pub fn find_ancestor(start: &Path) -> Option<(PathBuf, Self)> {
        let mut curr = if start.is_file() {
            start.parent()?.to_path_buf()
        } else {
            start.to_path_buf()
        };
        loop {
            if let Some(Ok(m)) = Self::load_from_dir(&curr) {
                return Some((curr, m));
            }
            if !curr.pop() {
                return None;
            }
        }
    }

    pub fn scaffold_toml(name: &str) -> String {
        format!(
            "[package]\nname = \"{}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n",
            name
        )
    }
}

fn unquote_toml(s: &str) -> Result<String, String> {
    let s = s.trim();
    if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2)
        || (s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2)
    {
        Ok(s[1..s.len() - 1].to_string())
    } else {
        Err(format!("expected quoted string in qgo.toml, got `{}`", s))
    }
}

/// Deterministic FNV-1a 64-bit build fingerprint across all source files in the package graph.
pub struct BuildFingerprint(u64);

impl BuildFingerprint {
    pub fn new() -> Self {
        Self(0xcbf29ce484222325)
    }

    pub fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }

    pub fn finish(&self) -> u64 {
        self.0
    }
}

impl Default for BuildFingerprint {
    fn default() -> Self {
        Self::new()
    }
}

/// Persistent on-disk incremental build cache stored in `.qgo_cache/<fingerprint>.<tag>`.
pub struct BuildCache {
    pub dir: PathBuf,
}

impl BuildCache {
    pub fn new(base_dir: &Path) -> Self {
        Self {
            dir: base_dir.join(".qgo_cache"),
        }
    }

    pub fn get(&self, fingerprint: u64, target_tag: &str) -> Option<String> {
        let p = self.dir.join(format!("{:016x}.{}", fingerprint, target_tag));
        fs::read_to_string(p).ok()
    }

    pub fn put(&self, fingerprint: u64, target_tag: &str, artifact: &str) {
        let _ = fs::create_dir_all(&self.dir);
        let p = self.dir.join(format!("{:016x}.{}", fingerprint, target_tag));
        let _ = fs::write(p, artifact);
    }
}

/// Resolves all `.qg` entry files for project-mode CLI invocations (`qgo test`, `qgo build`, `qgo check ./...`).
pub fn discover_project_files(arg: Option<&str>) -> Result<Vec<PathBuf>, String> {
    match arg {
        Some("./...") | Some(".") | None => {
            let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
            let main_qg = cwd.join("main.qg");
            if arg == Some("./...") {
                let mut files = Vec::new();
                collect_qg_recursive(&cwd, &mut files);
                files.sort();
                if files.is_empty() {
                    return Err("no .qg files found under current directory".to_string());
                }
                Ok(files)
            } else if main_qg.is_file() {
                Ok(vec![main_qg])
            } else {
                let mut files: Vec<PathBuf> = fs::read_dir(&cwd)
                    .map_err(|e| e.to_string())?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("qg"))
                    .collect();
                files.sort();
                if files.is_empty() {
                    return Err("no `main.qg` or `.qg` files found in current directory".to_string());
                }
                Ok(files)
            }
        }
        Some(path) => Ok(vec![PathBuf::from(path)]),
    }
}

fn collect_qg_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !name.starts_with('.') && name != "target" {
                collect_qg_recursive(&p, out);
            }
        } else if p.extension().and_then(|s| s.to_str()) == Some("qg") {
            out.push(p);
        }
    }
}

/// Info collected about an imported package so qualified references (`pkg.Sym`) can be checked and rewritten.
#[derive(Debug, Clone, Default)]
struct ImportedPkgInfo {
    symbols: HashSet<String>,
}

/// Resolves multi-file packages (when manifest-backed) and recursive transitive `import`
/// declarations into `ast`, detecting import cycles (`E0501`), missing packages (`E0502`),
/// and Go-style unexported symbol access (`E0503`). Returns a deterministic content fingerprint.
pub fn resolve_package_imports(
    filename: &str,
    ast: &mut SourceFile,
    sm: &mut SourceMap,
    diags: &mut Vec<Diagnostic>,
) -> u64 {
    let entry_path = PathBuf::from(filename);
    let base_dir = entry_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();

    let manifest_ctx = PackageManifest::find_ancestor(&base_dir);
    let mut fp = BuildFingerprint::new();
    fp.update(filename.as_bytes());

    let canonical_entry = fs::canonicalize(&entry_path).unwrap_or_else(|_| entry_path.clone());
    let mut visited: HashSet<PathBuf> = HashSet::new();
    let mut active_stack: Vec<PathBuf> = Vec::new();
    visited.insert(canonical_entry.clone());
    active_stack.push(canonical_entry.clone());

    // If the entry directory has a `qgo.toml`, auto-load sibling `*.qg` files in the same package.
    if base_dir.join("qgo.toml").is_file() {
        if let Ok(entries) = fs::read_dir(&base_dir) {
            let mut siblings: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("qg"))
                .collect();
            siblings.sort();
            for sib in siblings {
                let canon = fs::canonicalize(&sib).unwrap_or_else(|_| sib.clone());
                if visited.contains(&canon) {
                    continue;
                }
                if let Ok(sib_src) = fs::read_to_string(&sib) {
                    let key = sib.to_string_lossy().to_string();
                    let fid = sm.add_file(key, sib_src.clone());
                    let (sib_ast, sib_diags) = parse_source(fid, &sib_src);
                    if sib_ast.package == ast.package {
                        visited.insert(canon);
                        fp.update(sib_src.as_bytes());
                        diags.extend(sib_diags);
                        ast.imports.extend(sib_ast.imports);
                        ast.import_aliases.extend(sib_ast.import_aliases);
                        ast.items.extend(sib_ast.items);
                    }
                }
            }
        }
    }

    let mut imported_items: Vec<TopLevelDecl> = Vec::new();
    let mut pkg_map: HashMap<String, ImportedPkgInfo> = HashMap::new();
    let mut seen_decl_keys: HashSet<String> = ast.items.iter().filter_map(decl_name).collect();

    let root_imports = ast.imports.clone();
    let root_aliases = ast.import_aliases.clone();

    let mut loader = PkgLoader {
        manifest_ctx: manifest_ctx.as_ref(),
        visited: &mut visited,
        active_stack: &mut active_stack,
        sm,
        diags,
        fp: &mut fp,
        imported_items: &mut imported_items,
        seen_decl_keys: &mut seen_decl_keys,
        pkg_symbols_by_path: HashMap::new(),
    };

    for imp in &root_imports {
        let explicit_alias = root_aliases
            .iter()
            .find(|(_, p)| p == imp)
            .map(|(a, _)| a.clone());
        if let Some((pkg_name, syms)) = loader.load_import(&base_dir, imp, ast.span) {
            let qualifier = explicit_alias.unwrap_or(pkg_name);
            let entry = pkg_map.entry(qualifier).or_default();
            entry.symbols.extend(syms);
        }
    }

    active_stack.pop();

    // Rewrite qualified `pkg.Symbol` references in the root AST and enforce Go-style visibility (E0503).
    if !pkg_map.is_empty() {
        rewrite_qualified_items(&mut ast.items, &pkg_map, diags);
    }

    if !imported_items.is_empty() {
        imported_items.append(&mut ast.items);
        ast.items = imported_items;
    }

    fp.finish()
}

struct PkgLoader<'a> {
    manifest_ctx: Option<&'a (PathBuf, PackageManifest)>,
    visited: &'a mut HashSet<PathBuf>,
    active_stack: &'a mut Vec<PathBuf>,
    sm: &'a mut SourceMap,
    diags: &'a mut Vec<Diagnostic>,
    fp: &'a mut BuildFingerprint,
    imported_items: &'a mut Vec<TopLevelDecl>,
    seen_decl_keys: &'a mut HashSet<String>,
    pkg_symbols_by_path: HashMap<PathBuf, (String, HashSet<String>)>,
}

impl<'a> PkgLoader<'a> {
    fn resolve_target(&self, base_dir: &Path, raw: &str) -> Option<PathBuf> {
        // 1. Check manifest [dependencies]
        if let Some((manifest_dir, manifest)) = self.manifest_ctx {
            if let Some(DepSpec::Path(rel)) = manifest.dependencies.get(raw) {
                let p = manifest_dir.join(rel);
                if p.exists() {
                    return Some(p);
                }
            }
        }

        let mut candidates: Vec<PathBuf> = Vec::new();
        if raw.ends_with(".qg") {
            candidates.push(base_dir.join(raw));
            candidates.push(Path::new(".").join(raw));
        } else {
            candidates.push(base_dir.join(format!("{}.qg", raw)));
            candidates.push(base_dir.join(raw));
            candidates.push(Path::new(".").join(format!("{}.qg", raw)));
            candidates.push(Path::new(".").join(raw));
            candidates.push(Path::new("std").join(format!("{}.qg", raw)));
            candidates.push(Path::new("std").join(raw));
            let rel_std = raw.strip_prefix("std/").unwrap_or(raw);
            if raw.starts_with("std/") {
                candidates.push(Path::new("std").join(format!("{}.qg", rel_std)));
                candidates.push(Path::new("std").join(rel_std));
                // Also support running tests from a crate subdirectory (e.g., crates/qgo_driver)
                candidates.push(Path::new("../../std").join(format!("{}.qg", rel_std)));
                candidates.push(Path::new("../../std").join(rel_std));
            } else {
                candidates.push(Path::new("../../std").join(format!("{}.qg", raw)));
            }
            // Global / relocatable stdlib discovery (`QGO_STD_PATH`, `$QGO_HOME/std`,
            // `<exe_dir>/../std`, and `~/.qgo/std`) for installed `qgo` binaries.
            for std_dir in installed_std_dirs() {
                candidates.push(std_dir.join(format!("{}.qg", rel_std)));
                candidates.push(std_dir.join(rel_std));
            }
        }

        for c in candidates {
            if c.is_file() {
                return Some(c);
            }
            if c.is_dir() {
                // Directory is a valid package if it contains at least one `.qg` file.
                if let Ok(mut rd) = fs::read_dir(&c) {
                    if rd.any(|e| {
                        e.ok()
                            .and_then(|e| e.path().extension().map(|s| s == "qg"))
                            .unwrap_or(false)
                    }) {
                        return Some(c);
                    }
                }
            }
        }
        None
    }

    fn load_import(
        &mut self,
        base_dir: &Path,
        raw: &str,
        import_span: Span,
    ) -> Option<(String, HashSet<String>)> {
        let Some(target) = self.resolve_target(base_dir, raw) else {
            self.diags.push(Diagnostic::error(
                "E0502",
                format!("imported package `{}` not found", raw),
                import_span,
            ));
            return None;
        };

        let canon = fs::canonicalize(&target).unwrap_or_else(|_| target.clone());

        // Cycle detection (E0501)
        if let Some(pos) = self.active_stack.iter().position(|p| p == &canon) {
            let mut chain: Vec<String> = self.active_stack[pos..]
                .iter()
                .map(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("?")
                        .to_string()
                })
                .collect();
            chain.push(
                canon
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(raw)
                    .to_string(),
            );
            self.diags.push(Diagnostic::error(
                "E0501",
                format!("cyclic package import detected: {}", chain.join(" -> ")),
                import_span,
            ));
            return None;
        }

        // Already loaded (diamond dependency DAG): return cached package symbols
        if self.visited.contains(&canon) {
            return self.pkg_symbols_by_path.get(&canon).cloned();
        }

        self.visited.insert(canon.clone());
        self.active_stack.push(canon.clone());

        let files: Vec<PathBuf> = if target.is_dir() {
            let mut fs_list: Vec<PathBuf> = fs::read_dir(&target)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("qg"))
                .collect();
            fs_list.sort();
            fs_list
        } else {
            vec![target.clone()]
        };

        let child_base = if target.is_dir() {
            target.clone()
        } else {
            target.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
        };

        let mut pkg_name = String::new();
        let mut syms: HashSet<String> = HashSet::new();
        let mut local_items: Vec<TopLevelDecl> = Vec::new();
        let mut child_pkg_map: HashMap<String, ImportedPkgInfo> = HashMap::new();

        for file_path in files {
            if let Ok(imp_src) = fs::read_to_string(&file_path) {
                self.fp.update(imp_src.as_bytes());
                let key = file_path.to_string_lossy().to_string();
                let fid = self.sm.add_file(key, imp_src.clone());
                let (imp_ast, imp_diags) = parse_source(fid, &imp_src);
                self.diags.extend(imp_diags);
                if pkg_name.is_empty() {
                    pkg_name = imp_ast.package.clone();
                }

                // Recursively load transitive imports
                for sub_imp in &imp_ast.imports {
                    let sub_alias = imp_ast
                        .import_aliases
                        .iter()
                        .find(|(_, p)| p == sub_imp)
                        .map(|(a, _)| a.clone());
                    if let Some((sub_pkg, sub_syms)) =
                        self.load_import(&child_base, sub_imp, imp_ast.span)
                    {
                        let q = sub_alias.unwrap_or(sub_pkg);
                        child_pkg_map.entry(q).or_default().symbols.extend(sub_syms);
                    }
                }

                for item in imp_ast.items {
                    if let Some(name) = decl_name(&item) {
                        syms.insert(name);
                    }
                    local_items.push(item);
                }
            }
        }

        if !child_pkg_map.is_empty() {
            rewrite_qualified_items(&mut local_items, &child_pkg_map, self.diags);
        }

        for item in local_items {
            if let Some(name) = decl_name(&item) {
                if self.seen_decl_keys.insert(name) {
                    self.imported_items.push(item);
                }
            } else {
                self.imported_items.push(item);
            }
        }

        self.active_stack.pop();
        self.pkg_symbols_by_path
            .insert(canon, (pkg_name.clone(), syms.clone()));
        Some((pkg_name, syms))
    }
}

fn installed_std_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(p) = std::env::var_os("QGO_STD_PATH") {
        let pb = PathBuf::from(p);
        if !pb.as_os_str().is_empty() {
            dirs.push(pb);
        }
    }
    if let Some(home) = std::env::var_os("QGO_HOME") {
        let pb = PathBuf::from(home).join("std");
        if !dirs.contains(&pb) {
            dirs.push(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            if let Some(parent) = exe_dir.parent() {
                let pb = parent.join("std");
                if !dirs.contains(&pb) {
                    dirs.push(pb);
                }
            }
            let pb = exe_dir.join("std");
            if !dirs.contains(&pb) {
                dirs.push(pb);
            }
        }
    }
    if let Some(user_home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let pb = PathBuf::from(user_home).join(".qgo").join("std");
        if !dirs.contains(&pb) {
            dirs.push(pb);
        }
    }
    dirs
}

fn decl_name(item: &TopLevelDecl) -> Option<String> {
    match item {
        TopLevelDecl::Func(f) => {
            if let Some(recv) = &f.receiver {
                Some(format!("{}__{}", recv.ty, f.name))
            } else {
                Some(f.name.clone())
            }
        }
        TopLevelDecl::Struct(s) => Some(s.name.clone()),
        TopLevelDecl::Const(c) => Some(c.name.clone()),
        TopLevelDecl::TypeAlias(t) => Some(t.name.clone()),
        TopLevelDecl::Interface(i) => Some(i.name.clone()),
    }
}

fn is_exported_go_ident(name: &str) -> bool {
    name.chars()
        .next()
        .map(|c| c.is_uppercase())
        .unwrap_or(false)
}

fn rewrite_type(
    ty: &mut TypeExpr,
    span: Span,
    pkg_map: &HashMap<String, ImportedPkgInfo>,
    diags: &mut Vec<Diagnostic>,
) {
    match ty {
        TypeExpr::Named(name) => {
            if let Some((pkg_name, sym)) = name.split_once('.') {
                if let Some(info) = pkg_map.get(pkg_name) {
                    if !is_exported_go_ident(sym) {
                        diags.push(Diagnostic::error(
                            "E0503",
                            format!(
                                "cannot refer to unexported type `{}.{}` (exported names must start with an uppercase letter)",
                                pkg_name, sym
                            ),
                            span,
                        ));
                    } else if !info.symbols.contains(sym) {
                        diags.push(Diagnostic::error(
                            "E0503",
                            format!("type `{}` not found in package `{}`", sym, pkg_name),
                            span,
                        ));
                    }
                    *name = sym.to_string();
                }
            }
        }
        TypeExpr::Array(_, inner) | TypeExpr::Slice(inner) | TypeExpr::Chan(inner) => {
            rewrite_type(inner, span, pkg_map, diags);
        }
        TypeExpr::Map(k, v) => {
            rewrite_type(k, span, pkg_map, diags);
            rewrite_type(v, span, pkg_map, diags);
        }
        TypeExpr::Tuple(ts) => {
            for t in ts {
                rewrite_type(t, span, pkg_map, diags);
            }
        }
        TypeExpr::Func { params, ret_ty, .. } => {
            for p in params {
                rewrite_type(p, span, pkg_map, diags);
            }
            if let Some(r) = ret_ty {
                rewrite_type(r, span, pkg_map, diags);
            }
        }
        _ => {}
    }
}

fn rewrite_qualified_items(
    items: &mut [TopLevelDecl],
    pkg_map: &HashMap<String, ImportedPkgInfo>,
    diags: &mut Vec<Diagnostic>,
) {
    for item in items {
        match item {
            TopLevelDecl::Func(f) => rewrite_func(f, pkg_map, diags),
            TopLevelDecl::Const(c) => {
                if let Some(ty) = &mut c.ty {
                    rewrite_type(ty, c.span, pkg_map, diags);
                }
                rewrite_expr(&mut c.value, pkg_map, diags);
            }
            TopLevelDecl::Struct(s) => {
                for field in &mut s.fields {
                    rewrite_type(&mut field.ty, field.span, pkg_map, diags);
                }
            }
            TopLevelDecl::TypeAlias(t) => {
                rewrite_type(&mut t.target, t.span, pkg_map, diags);
            }
            TopLevelDecl::Interface(i) => {
                for m in &mut i.methods {
                    for p in &mut m.params {
                        rewrite_type(p, m.span, pkg_map, diags);
                    }
                    if let Some(r) = &mut m.ret_ty {
                        rewrite_type(r, m.span, pkg_map, diags);
                    }
                }
            }
        }
    }
}

fn rewrite_func(
    f: &mut FuncDecl,
    pkg_map: &HashMap<String, ImportedPkgInfo>,
    diags: &mut Vec<Diagnostic>,
) {
    if let Some(recv) = &mut f.receiver {
        rewrite_type(&mut recv.ty, recv.span, pkg_map, diags);
    }
    for p in &mut f.params {
        rewrite_type(&mut p.ty, p.span, pkg_map, diags);
    }
    if let Some(r) = &mut f.ret_ty {
        rewrite_type(r, f.span, pkg_map, diags);
    }
    rewrite_block(&mut f.body, pkg_map, diags);
}

fn rewrite_block(
    b: &mut Block,
    pkg_map: &HashMap<String, ImportedPkgInfo>,
    diags: &mut Vec<Diagnostic>,
) {
    for s in &mut b.stmts {
        rewrite_stmt(s, pkg_map, diags);
    }
}

fn rewrite_stmt(
    stmt: &mut Stmt,
    pkg_map: &HashMap<String, ImportedPkgInfo>,
    diags: &mut Vec<Diagnostic>,
) {
    match stmt {
        Stmt::Decl { ty, init, span, .. } => {
            if let Some(t) = ty {
                rewrite_type(t, *span, pkg_map, diags);
            }
            rewrite_expr(init, pkg_map, diags);
        }
        Stmt::MultiDecl { init, .. } => rewrite_expr(init, pkg_map, diags),
        Stmt::Assign { target, value, .. } => {
            rewrite_expr(target, pkg_map, diags);
            rewrite_expr(value, pkg_map, diags);
        }
        Stmt::MultiAssign { targets, value, .. } => {
            for t in targets {
                rewrite_expr(t, pkg_map, diags);
            }
            rewrite_expr(value, pkg_map, diags);
        }
        Stmt::Expr { expr, .. } => rewrite_expr(expr, pkg_map, diags),
        Stmt::DeferAdj { call, .. } | Stmt::DeferCall { call, .. } | Stmt::Go { call, .. } => {
            rewrite_expr(call, pkg_map, diags);
        }
        Stmt::ChanSend { chan, value, .. } => {
            rewrite_expr(chan, pkg_map, diags);
            rewrite_expr(value, pkg_map, diags);
        }
        Stmt::Select {
            cases,
            default_block,
            ..
        } => {
            for c in cases {
                match &mut c.kind {
                    qgo_syntax::SelectCaseKind::Recv { chan, .. } => {
                        rewrite_expr(chan, pkg_map, diags);
                    }
                    qgo_syntax::SelectCaseKind::Send { chan, value } => {
                        rewrite_expr(chan, pkg_map, diags);
                        rewrite_expr(value, pkg_map, diags);
                    }
                }
                for s in &mut c.body {
                    rewrite_stmt(s, pkg_map, diags);
                }
            }
            if let Some(def) = default_block {
                for s in def {
                    rewrite_stmt(s, pkg_map, diags);
                }
            }
        }
        Stmt::QuantumMod { kind, body, .. } => {
            if let qgo_syntax::ModKind::Ctrl(ctrls) = kind {
                for c in ctrls {
                    rewrite_expr(c, pkg_map, diags);
                }
            }
            rewrite_stmt(body, pkg_map, diags);
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
            ..
        } => {
            rewrite_expr(cond, pkg_map, diags);
            rewrite_block(then_block, pkg_map, diags);
            if let Some(eb) = else_block {
                rewrite_block(eb, pkg_map, diags);
            }
        }
        Stmt::Switch {
            tag,
            cases,
            default_block,
            ..
        } => {
            if let Some(t) = tag {
                rewrite_expr(t, pkg_map, diags);
            }
            for sc in cases {
                for e in &mut sc.values {
                    rewrite_expr(e, pkg_map, diags);
                }
                for s in &mut sc.body {
                    rewrite_stmt(s, pkg_map, diags);
                }
            }
            if let Some(db) = default_block {
                for s in db {
                    rewrite_stmt(s, pkg_map, diags);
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
                rewrite_stmt(i, pkg_map, diags);
            }
            if let Some(c) = cond {
                rewrite_expr(c, pkg_map, diags);
            }
            if let Some(p) = post {
                rewrite_stmt(p, pkg_map, diags);
            }
            rewrite_block(body, pkg_map, diags);
        }
        Stmt::ForRange { iter, body, .. } => {
            rewrite_expr(iter, pkg_map, diags);
            rewrite_block(body, pkg_map, diags);
        }
        Stmt::Return { value, .. } => {
            if let Some(v) = value {
                rewrite_expr(v, pkg_map, diags);
            }
        }
        Stmt::Block(b) => rewrite_block(b, pkg_map, diags),
        Stmt::Break(_) | Stmt::Continue(_) => {}
    }
}

fn rewrite_expr(
    expr: &mut Expr,
    pkg_map: &HashMap<String, ImportedPkgInfo>,
    diags: &mut Vec<Diagnostic>,
) {
    // First recurse into children
    match expr {
        Expr::Binary { lhs, rhs, .. } => {
            rewrite_expr(lhs, pkg_map, diags);
            rewrite_expr(rhs, pkg_map, diags);
        }
        Expr::Unary { expr: inner, .. } => rewrite_expr(inner, pkg_map, diags),
        Expr::Measure { arg, .. } => rewrite_expr(arg, pkg_map, diags),
        Expr::QuantumMod { kind, expr: inner, .. } => {
            if let qgo_syntax::ModKind::Ctrl(ctrls) = kind {
                for c in ctrls {
                    rewrite_expr(c, pkg_map, diags);
                }
            }
            rewrite_expr(inner, pkg_map, diags);
        }
        Expr::Call { args, .. } | Expr::GenericCall { args, .. } => {
            for a in args {
                rewrite_expr(a, pkg_map, diags);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            rewrite_expr(receiver, pkg_map, diags);
            for a in args {
                rewrite_expr(a, pkg_map, diags);
            }
        }
        Expr::Index { base, index, .. } => {
            rewrite_expr(base, pkg_map, diags);
            rewrite_expr(index, pkg_map, diags);
        }
        Expr::Slice {
            base, start, end, ..
        } => {
            rewrite_expr(base, pkg_map, diags);
            if let Some(s) = start {
                rewrite_expr(s, pkg_map, diags);
            }
            if let Some(e) = end {
                rewrite_expr(e, pkg_map, diags);
            }
        }
        Expr::FieldAccess { base, .. } => rewrite_expr(base, pkg_map, diags),
        Expr::ChanRecv { chan, .. } => rewrite_expr(chan, pkg_map, diags),
        Expr::MakeChan { elem_ty, cap, span } => {
            rewrite_type(elem_ty, *span, pkg_map, diags);
            if let Some(c) = cap {
                rewrite_expr(c, pkg_map, diags);
            }
        }
        Expr::StructLit { name, fields, span } => {
            for (_, v) in fields {
                rewrite_expr(v, pkg_map, diags);
            }
            if let Some((pkg_name, sym)) = name.split_once('.') {
                if let Some(info) = pkg_map.get(pkg_name) {
                    if !is_exported_go_ident(sym) {
                        diags.push(Diagnostic::error(
                            "E0503",
                            format!(
                                "cannot refer to unexported struct `{}.{}` (exported names must start with an uppercase letter)",
                                pkg_name, sym
                            ),
                            *span,
                        ));
                    } else if !info.symbols.contains(sym) {
                        diags.push(Diagnostic::error(
                            "E0503",
                            format!("struct `{}` not found in package `{}`", sym, pkg_name),
                            *span,
                        ));
                    }
                    *name = sym.to_string();
                }
            }
        }
        Expr::SliceLit { elem_ty, elems, span } => {
            rewrite_type(elem_ty, *span, pkg_map, diags);
            for e in elems {
                rewrite_expr(e, pkg_map, diags);
            }
        }
        Expr::TupleLit { elems, .. } => {
            for e in elems {
                rewrite_expr(e, pkg_map, diags);
            }
        }
        Expr::MapLit { key_ty, val_ty, entries, span } => {
            rewrite_type(key_ty, *span, pkg_map, diags);
            rewrite_type(val_ty, *span, pkg_map, diags);
            for (k, v) in entries {
                rewrite_expr(k, pkg_map, diags);
                rewrite_expr(v, pkg_map, diags);
            }
        }
        Expr::FuncLit { params, ret_ty, body, span, .. } => {
            for p in params {
                rewrite_type(&mut p.ty, p.span, pkg_map, diags);
            }
            if let Some(r) = ret_ty {
                rewrite_type(r, *span, pkg_map, diags);
            }
            rewrite_block(body, pkg_map, diags);
        }
        _ => {}
    }

    // Rewrite `pkg.Func(args...)` or `pkg.Func[N](args...)` (MethodCall) with visibility check
    if let Expr::MethodCall {
        receiver,
        method,
        type_args,
        args,
        span,
    } = expr
    {
        if let Expr::Ident(pkg_name, _) = receiver.as_ref() {
            if let Some(info) = pkg_map.get(pkg_name) {
                if !is_exported_go_ident(method) {
                    diags.push(Diagnostic::error(
                        "E0503",
                        format!(
                            "cannot refer to unexported name `{}.{}` (exported names must start with an uppercase letter)",
                            pkg_name, method
                        ),
                        *span,
                    ));
                } else if !info.symbols.contains(method) {
                    diags.push(Diagnostic::error(
                        "E0503",
                        format!("symbol `{}` not found in package `{}`", method, pkg_name),
                        *span,
                    ));
                }
                let callee = method.clone();
                let taken_args = std::mem::take(args);
                let taken_targs = std::mem::take(type_args);
                let sp = *span;
                if taken_targs.is_empty() {
                    *expr = Expr::Call {
                        callee,
                        args: taken_args,
                        span: sp,
                    };
                } else {
                    *expr = Expr::GenericCall {
                        callee,
                        type_args: taken_targs,
                        args: taken_args,
                        span: sp,
                    };
                }
                return;
            }
        }
    }

    // Rewrite `pkg.Const` / `pkg.Func` (FieldAccess) -> `Const` / `Func` with visibility check
    if let Expr::FieldAccess { base, field, span } = expr {
        if let Expr::Ident(pkg_name, _) = base.as_ref() {
            if let Some(info) = pkg_map.get(pkg_name) {
                if !is_exported_go_ident(field) {
                    diags.push(Diagnostic::error(
                        "E0503",
                        format!(
                            "cannot refer to unexported name `{}.{}` (exported names must start with an uppercase letter)",
                            pkg_name, field
                        ),
                        *span,
                    ));
                } else if !info.symbols.contains(field) {
                    diags.push(Diagnostic::error(
                        "E0503",
                        format!("symbol `{}` not found in package `{}`", field, pkg_name),
                        *span,
                    ));
                }
                let name = field.clone();
                let sp = *span;
                *expr = Expr::Ident(name, sp);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_manifest_parse_and_scaffold() {
        let toml = r#"
# QGo package manifest
[package]
name = "vqe_demo"
version = "0.2.0"
edition = "2026"

[dependencies]
qmath = { path = "../qmath" }
std_chem = "0.1.0"
"#;
        let m = PackageManifest::parse(toml).expect("manifest parse");
        assert_eq!(m.name, "vqe_demo");
        assert_eq!(m.version, "0.2.0");
        assert_eq!(
            m.dependencies.get("qmath"),
            Some(&DepSpec::Path(PathBuf::from("../qmath")))
        );
        assert_eq!(
            m.dependencies.get("std_chem"),
            Some(&DepSpec::Version("0.1.0".to_string()))
        );
        let scaffold = PackageManifest::scaffold_toml("hello");
        let parsed = PackageManifest::parse(&scaffold).expect("scaffold parse");
        assert_eq!(parsed.name, "hello");
    }

    #[test]
    fn test_cycle_detection_e0501_missing_e0502_and_visibility_e0503() {
        let tmp = std::env::temp_dir().join("qgo_pkg_test_cycle_vis");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // 1. Cycle: a.qg -> b.qg -> a.qg
        let a_path = tmp.join("a.qg");
        let b_path = tmp.join("b.qg");
        fs::write(&a_path, "package a\nimport \"b\"\nfunc A() {}\n").unwrap();
        fs::write(&b_path, "package b\nimport \"a\"\nfunc B() {}\n").unwrap();

        let mut sm = SourceMap::new();
        let a_src = fs::read_to_string(&a_path).unwrap();
        let fid = sm.add_file(a_path.to_string_lossy(), a_src.clone());
        let (mut ast, mut diags) = parse_source(fid, &a_src);
        resolve_package_imports(&a_path.to_string_lossy(), &mut ast, &mut sm, &mut diags);
        assert!(
            diags.iter().any(|d| d.code == "E0501"),
            "expected E0501 cycle error, got {:?}",
            diags
        );

        // 2. Missing package: E0502
        let miss_src = "package main\nimport \"does_not_exist_pkg\"\nfunc main() {}\n";
        let mut sm2 = SourceMap::new();
        let fid2 = sm2.add_file("miss.qg", miss_src);
        let (mut ast2, mut diags2) = parse_source(fid2, miss_src);
        resolve_package_imports("miss.qg", &mut ast2, &mut sm2, &mut diags2);
        assert!(
            diags2.iter().any(|d| d.code == "E0502"),
            "expected E0502 missing package error, got {:?}",
            diags2
        );

        // 3. Go-style visibility: exported vs unexported (E0503)
        let lib_path = tmp.join("mylib.qg");
        let app_path = tmp.join("app.qg");
        fs::write(
            &lib_path,
            "package mylib\nfunc PublicHelper(x int) int { return x + 1 }\nfunc secretHelper(x int) int { return x - 1 }\n",
        )
        .unwrap();
        let app_src = "package main\nimport \"mylib\"\nfunc Run() int { return mylib.secretHelper(5) }\n";
        fs::write(&app_path, app_src).unwrap();

        let mut sm3 = SourceMap::new();
        let fid3 = sm3.add_file(app_path.to_string_lossy(), app_src);
        let (mut ast3, mut diags3) = parse_source(fid3, app_src);
        resolve_package_imports(&app_path.to_string_lossy(), &mut ast3, &mut sm3, &mut diags3);
        assert!(
            diags3.iter().any(|d| d.code == "E0503"),
            "expected E0503 visibility error, got {:?}",
            diags3
        );

        // 4. Multi-file package with qgo.toml
        let mf_dir = tmp.join("multipkg");
        fs::create_dir_all(&mf_dir).unwrap();
        fs::write(mf_dir.join("qgo.toml"), PackageManifest::scaffold_toml("multipkg")).unwrap();
        fs::write(
            mf_dir.join("main.qg"),
            "package multipkg\nfunc MainEntry() int { return HelperVal() }\n",
        )
        .unwrap();
        fs::write(
            mf_dir.join("helper.qg"),
            "package multipkg\nfunc HelperVal() int { return 42 }\n",
        )
        .unwrap();
        let main_path = mf_dir.join("main.qg");
        let main_src = fs::read_to_string(&main_path).unwrap();
        let mut sm4 = SourceMap::new();
        let fid4 = sm4.add_file(main_path.to_string_lossy(), main_src.clone());
        let (mut ast4, mut diags4) = parse_source(fid4, &main_src);
        let fp = resolve_package_imports(&main_path.to_string_lossy(), &mut ast4, &mut sm4, &mut diags4);
        assert!(diags4.is_empty(), "unexpected diags: {:?}", diags4);
        assert_ne!(fp, 0);
        assert_eq!(ast4.items.len(), 2, "expected both MainEntry and HelperVal loaded");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_relocatable_std_search_via_qgo_std_path() {
        let tmp = std::env::temp_dir().join("qgo_pkg_test_relocatable_std");
        let _ = fs::remove_dir_all(&tmp);
        let custom_std = tmp.join("custom_std");
        let app_dir = tmp.join("ext_app");
        fs::create_dir_all(&custom_std).unwrap();
        fs::create_dir_all(&app_dir).unwrap();

        fs::write(
            custom_std.join("extstd_demo.qg"),
            "package extstd_demo\nfunc Answer() int { return 77 }\n",
        )
        .unwrap();
        let app_file = app_dir.join("main.qg");
        let app_src =
            "package main\nimport \"std/extstd_demo\"\nfunc Run() int { return extstd_demo.Answer() }\n";
        fs::write(&app_file, app_src).unwrap();

        let prev = std::env::var_os("QGO_STD_PATH");
        std::env::set_var("QGO_STD_PATH", &custom_std);

        let mut sm = SourceMap::new();
        let fid = sm.add_file(app_file.to_string_lossy(), app_src);
        let (mut ast, mut diags) = parse_source(fid, app_src);
        resolve_package_imports(&app_file.to_string_lossy(), &mut ast, &mut sm, &mut diags);

        if let Some(v) = prev {
            std::env::set_var("QGO_STD_PATH", v);
        } else {
            std::env::remove_var("QGO_STD_PATH");
        }
        let _ = fs::remove_dir_all(&tmp);

        assert!(diags.is_empty(), "expected QGO_STD_PATH resolution to succeed, got {:?}", diags);
        assert!(ast.items.iter().any(|i| matches!(i, TopLevelDecl::Func(f) if f.name == "Answer")));
    }
}
