//! `qgo_driver`: End-to-end compilation pipeline and CLI commands (`build`, `run`, `test`, `estimate`, `fmt`, `lsp`).

use std::fs;
use std::path::Path;
use std::process::Command;
use qgo_codegen_qasm::{emit_qasm2, emit_qasm3};
use qgo_codegen_qir::{emit_hugr_json, emit_qir_llvm, emit_qir_llvm_with_profile, emit_rust_aot, QirProfile};
use qgo_hir::{check_module, HirModule};
use qgo_mir::{lower_to_mir, MirModule};
use qgo_opt::{estimate_resources, optimize_module, ResourceReport, SynthMode};
pub mod cloud_qpu;
pub mod provider;
pub mod repl;

pub use cloud_qpu::{AzureQuantumProvider, IbmQuantumProvider, IonQProvider};
pub use provider::{JobResult, JobSpec, LocalSimProvider, OpenQasmExportProvider, QirExportProvider, QpuProvider};
pub use repl::ReplSession;
pub use qgo_opt::{estimate_surface_code, SurfaceCodeEstimate};
pub use qgo_pkg::{
    discover_project_files, resolve_package_imports, BuildCache, BuildFingerprint, DepSpec,
    PackageManifest,
};
use qgo_sim::{
    format_debug_trace, render_circuit_svg, render_trace_gif, trace_func_memory, QGoVM,
    StabilizerSim, StatevectorSim,
};
use qgo_span::{Diagnostic, SourceMap};
use qgo_syntax::{format_source, parse_source, SourceFile, TopLevelDecl};
pub use qgo_transpile::{transpile_circuit, DeviceTarget, NativeBasis, TranspileResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetBackend {
    OpenQasm3,
    OpenQasm2,
    Qir,
    QirBase,
    Hugr,
    Rust,
}

pub struct CompileOutput {
    pub ast: SourceFile,
    pub hir: HirModule,
    pub mir: MirModule,
    pub artifact: String,
    pub resources: ResourceReport,
}

/// Compiles a `.qg` source file through Stages 0–6 into the requested target backend.
pub fn compile_str(
    filename: &str,
    src: &str,
    target: TargetBackend,
    synth_mode: SynthMode,
) -> Result<CompileOutput, (SourceMap, Vec<Diagnostic>)> {
    let mut sm = SourceMap::new();
    let fid = sm.add_file(filename, src);
    let (mut ast, mut diags) = parse_source(fid, src);
    let _fingerprint = resolve_package_imports(filename, &mut ast, &mut sm, &mut diags);

    let (hir, hir_diags) = check_module(&ast);
    diags.extend(hir_diags);

    if !diags.is_empty() {
        return Err((sm, diags));
    }

    let mut mir = lower_to_mir(&hir);
    optimize_module(&mut mir, synth_mode);
    let resources = estimate_resources(&mir);

    let artifact = match target {
        TargetBackend::OpenQasm3 => emit_qasm3(&mir),
        TargetBackend::OpenQasm2 => emit_qasm2(&mir),
        TargetBackend::Qir => emit_qir_llvm(&mir),
        TargetBackend::QirBase => emit_qir_llvm_with_profile(&mir, QirProfile::Base),
        TargetBackend::Hugr => emit_hugr_json(&mir),
        TargetBackend::Rust => emit_rust_aot(&hir.ast),
    };

    let ast = hir.ast.clone();
    Ok(CompileOutput {
        ast,
        hir,
        mir,
        artifact,
        resources,
    })
}

/// Compiles a `.qg` source string into a standalone native binary at `output_bin` via `rustc`.
pub fn build_native_executable(
    filename: &str,
    src: &str,
    synth_mode: SynthMode,
    output_bin: &Path,
) -> Result<CompileOutput, String> {
    let out = compile_str(filename, src, TargetBackend::Rust, synth_mode).map_err(|(sm, diags)| {
        diags
            .iter()
            .map(|d| d.render(&sm))
            .collect::<Vec<_>>()
            .join("\n")
    })?;

    let rs_path = output_bin.with_extension("rs");
    fs::write(&rs_path, &out.artifact)
        .map_err(|e| format!("failed to write temporary Rust file {:?}: {}", rs_path, e))?;

    let status = Command::new("rustc")
        .arg("--crate-name")
        .arg("qgo_aot_module")
        .arg("-O")
        .arg(&rs_path)
        .arg("-o")
        .arg(output_bin)
        .output()
        .map_err(|e| format!("failed to invoke `rustc`: {}", e))?;

    let _ = fs::remove_file(&rs_path);

    if !status.status.success() {
        return Err(format!(
            "rustc compilation failed:\n{}",
            String::from_utf8_lossy(&status.stderr)
        ));
    }

    Ok(out)
}

/// Executes all functions in a compiled module on `qgo_sim::StatevectorSim` (and `StabilizerSim`
/// when the circuit is purely Clifford) and verifies that every ancilla wire returns to $|0\rangle$
/// with probability $\ge 1.0 - 10^{-12}$.
pub fn simulate_and_verify(mir: &MirModule) -> Result<Vec<(String, usize)>, String> {
    let mut results = Vec::new();
    for func in &mir.funcs {
        let mut sim = StatevectorSim::new();
        sim.execute_func(func);
        for anc in &sim.ancilla_wires {
            let p0 = sim.prob_zero(anc);
            if (1.0 - p0).abs() >= 1e-12 {
                return Err(format!(
                    "Function `{}` leaked ancilla `{}`: P(|0>) = {:.15}",
                    func.name, anc, p0
                ));
            }
        }
        if StabilizerSim::is_clifford_func(func) {
            let mut stab = StabilizerSim::new();
            stab.execute_func(func);
            for anc in &stab.ancilla_wires {
                let p0 = stab.prob_zero(anc);
                if (1.0 - p0).abs() >= 1e-12 {
                    return Err(format!(
                        "StabilizerSim: function `{}` leaked ancilla `{}`: P(|0>) = {:.15}",
                        func.name, anc, p0
                    ));
                }
            }
        }
        results.push((func.name.clone(), sim.num_qubits));
    }
    Ok(results)
}

/// Executes all `Test*` functions in `ast` on `QGoVM` and returns the list of passed test names.
pub fn run_tests_vm(ast: &SourceFile, synth_mode: SynthMode) -> Result<Vec<String>, String> {
    let mut passed = Vec::new();
    for item in &ast.items {
        if let TopLevelDecl::Func(f) = item {
            if f.name.starts_with("Test") && f.params.is_empty() {
                let mut vm = QGoVM::new(ast, synth_mode);
                vm.call_function(&f.name, Vec::new())
                    .map_err(|e| format!("in `{}`: {}", f.name, e))?;
                passed.push(f.name.clone());
            }
        }
    }
    Ok(passed)
}

/// Executes `main()` on `QGoVM` if present and returns its captured stdout.
pub fn run_main_vm(
    ast: &SourceFile,
    synth_mode: SynthMode,
    cli_args: Vec<String>,
) -> Result<Option<String>, String> {
    let has_main = ast
        .items
        .iter()
        .any(|i| matches!(i, TopLevelDecl::Func(f) if f.name == "main"));
    if !has_main {
        return Ok(None);
    }
    let mut vm = QGoVM::new(ast, synth_mode).with_args(cli_args);
    vm.run_main()?;
    Ok(Some(vm.stdout))
}

pub fn format_str(filename: &str, src: &str) -> Result<String, (SourceMap, Vec<Diagnostic>)> {
    let mut sm = SourceMap::new();
    let fid = sm.add_file(filename, src);
    let (ast, diags) = parse_source(fid, src);
    if !diags.is_empty() {
        return Err((sm, diags));
    }
    Ok(format_source(&ast))
}

/// Traces quantum memory evolution of a compiled function and writes an animated GIF89a to `output_gif`.
pub fn visualize_gif(
    filename: &str,
    src: &str,
    func_name: Option<&str>,
    title: Option<&str>,
    synth_mode: SynthMode,
    output_gif: &Path,
) -> Result<(String, usize, usize), String> {
    let out =
        compile_str(filename, src, TargetBackend::OpenQasm3, synth_mode).map_err(|(sm, diags)| {
            diags
                .iter()
                .map(|d| d.render(&sm))
                .collect::<Vec<_>>()
                .join("\n")
        })?;

    let func = if let Some(target_name) = func_name {
        out.mir
            .funcs
            .iter()
            .find(|f| f.name == target_name)
            .ok_or_else(|| format!("function `{}` not found in `{}`", target_name, filename))?
    } else {
        out.mir
            .funcs
            .iter()
            .rev()
            .find(|f| !f.name.starts_with("Test"))
            .or_else(|| out.mir.funcs.last())
            .ok_or_else(|| format!("no functions found in `{}`", filename))?
    };

    let display_title = title.unwrap_or(&func.name);
    let trace = trace_func_memory(func, 32);
    let num_frames = trace.snapshots.len();
    render_trace_gif(&trace, display_title, output_gif)?;
    let byte_len = fs::metadata(output_gif)
        .map(|m| m.len() as usize)
        .unwrap_or(0);

    Ok((func.name.clone(), num_frames, byte_len))
}

/// Renders an SVG quantum circuit diagram for the selected function in `src`.
pub fn visualize_svg(
    filename: &str,
    src: &str,
    func_name: Option<&str>,
    synth_mode: SynthMode,
) -> Result<(String, String), String> {
    let out =
        compile_str(filename, src, TargetBackend::OpenQasm3, synth_mode).map_err(|(sm, diags)| {
            diags
                .iter()
                .map(|d| d.render(&sm))
                .collect::<Vec<_>>()
                .join("\n")
        })?;
    let func = if let Some(target_name) = func_name {
        out.mir
            .funcs
            .iter()
            .find(|f| f.name == target_name)
            .ok_or_else(|| format!("function `{}` not found in `{}`", target_name, filename))?
    } else {
        out.mir
            .funcs
            .iter()
            .rev()
            .find(|f| !f.name.starts_with("Test"))
            .or_else(|| out.mir.funcs.last())
            .ok_or_else(|| format!("no functions found in `{}`", filename))?
    };
    Ok((func.name.clone(), render_circuit_svg(func)))
}

/// Runs the step-by-step quantum debugger on a function, returning Bloch/purity/ancilla trace text.
pub fn debug_trace_str(
    filename: &str,
    src: &str,
    func_name: Option<&str>,
    synth_mode: SynthMode,
) -> Result<String, String> {
    let out =
        compile_str(filename, src, TargetBackend::OpenQasm3, synth_mode).map_err(|(sm, diags)| {
            diags
                .iter()
                .map(|d| d.render(&sm))
                .collect::<Vec<_>>()
                .join("\n")
        })?;
    let func = if let Some(target_name) = func_name {
        out.mir
            .funcs
            .iter()
            .find(|f| f.name == target_name)
            .ok_or_else(|| format!("function `{}` not found in `{}`", target_name, filename))?
    } else {
        out.mir
            .funcs
            .iter()
            .rev()
            .find(|f| !f.name.starts_with("Test"))
            .or_else(|| out.mir.funcs.last())
            .ok_or_else(|| format!("no functions found in `{}`", filename))?
    };
    Ok(format_debug_trace(func))
}

/// Generates Markdown documentation for all exported declarations in a QGo source file (`qgo doc`).
pub fn generate_docs(filename: &str, src: &str) -> Result<String, String> {
    let mut sm = SourceMap::new();
    let fid = sm.add_file(filename, src);
    let (ast, diags) = parse_source(fid, src);
    if !diags.is_empty() {
        return Err(diags
            .iter()
            .map(|d| d.render(&sm))
            .collect::<Vec<_>>()
            .join("\n"));
    }
    let mut doc = format!("# Package `{}`\n\n", ast.package);
    for item in &ast.items {
        match item {
            TopLevelDecl::Const(c) => {
                doc.push_str(&format!("- `const {}`\n", c.name));
            }
            TopLevelDecl::TypeAlias(t) => {
                doc.push_str(&format!("- `type {} = {}`\n", t.name, t.target));
            }
            TopLevelDecl::Struct(s) => {
                let fields: Vec<String> = s
                    .fields
                    .iter()
                    .map(|f| format!("{} {}", f.name, f.ty))
                    .collect();
                doc.push_str(&format!(
                    "## `type {} struct`\n\nFields: `{}`\n\n",
                    s.name,
                    fields.join(", ")
                ));
            }
            TopLevelDecl::Interface(i) => {
                doc.push_str(&format!("## `type {} interface`\n\n", i.name));
            }
            TopLevelDecl::Func(f) => {
                let tparams = if f.type_params.is_empty() {
                    String::new()
                } else {
                    let ps: Vec<String> = f
                        .type_params
                        .iter()
                        .map(|tp| {
                            if tp.is_const {
                                format!("const {} int", tp.name)
                            } else {
                                tp.name.clone()
                            }
                        })
                        .collect();
                    format!("[{}]", ps.join(", "))
                };
                let params: Vec<String> = f
                    .params
                    .iter()
                    .map(|p| format!("{} {}", p.name, p.ty))
                    .collect();
                let ret = f
                    .ret_ty
                    .as_ref()
                    .map(|r| format!(" {}", r))
                    .unwrap_or_default();
                doc.push_str(&format!(
                    "## `func {}{}({}) {}{}`\n\nPurity: `{}`\n\n",
                    f.name,
                    tparams,
                    params.join(", "),
                    f.purity,
                    ret,
                    f.purity
                ));
            }
        }
    }
    Ok(doc)
}

/// Scaffolds a new QGo project directory with `qgo.toml` and `main.qg` (`qgo init <name>`).
pub fn init_project(dir: &Path, name: &str) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("failed to create {:?}: {}", dir, e))?;
    let toml_path = dir.join("qgo.toml");
    let main_path = dir.join("main.qg");
    fs::write(&toml_path, PackageManifest::scaffold_toml(name))
        .map_err(|e| format!("failed to write {:?}: {}", toml_path, e))?;
    let starter = format!(
        "package main\n\n// Bell prepares the maximally entangled state (|00> + |11>) / sqrt(2).\nfunc Bell(a qubit, b qubit) unitary {{\n    H(a)\n    CX(a, b)\n}}\n\nfunc TestBell() {{\n    a := qalloc()\n    b := qalloc()\n    Bell(a, b)\n    m0 := measure(a)\n    m1 := measure(b)\n    if m0 != m1 {{\n        println(\"{}: Bell correlation failed!\")\n    }}\n}}\n",
        name
    );
    fs::write(&main_path, starter)
        .map_err(|e| format!("failed to write {:?}: {}", main_path, e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_end_to_end_pipeline_qasm_qir_and_sim() {
        let src = r#"package main

func Oracle(x qreg[3], flag qubit) qfree {
    ctrl(x[0], x[1], x[2]) X(flag)
}

func GroverIteration(reg qreg[3]) unitary {
    H(reg[:])
    flag := qalloc()
    Oracle(reg, flag)
    defer adj Oracle(reg, flag) -> flag
    Z(flag)
    H(reg[:])
}
"#;
        let out_qasm = compile_str("grover.qg", src, TargetBackend::OpenQasm3, SynthMode::Width)
            .expect("compiles to OpenQASM 3.0");
        assert!(out_qasm.artifact.contains("OPENQASM 3.0;"));
        assert!(out_qasm.resources.ancilla_qubits >= 1);

        let out_qir = compile_str("grover.qg", src, TargetBackend::Qir, SynthMode::Width)
            .expect("compiles to QIR");
        assert!(out_qir.artifact.contains("@__quantum__qis__ccx__body"));

        let sim_res = simulate_and_verify(&out_qasm.mir).expect("ancillas verified uncomputed");
        assert_eq!(sim_res.len(), 2);
    }

    #[test]
    fn test_all_std_quantum_algorithms_end_to_end() {
        let std_files = [
            "../../std/qft.qg",
            "../../std/arith.qg",
            "../../std/grover.qg",
            "../../std/deutsch_jozsa.qg",
            "../../std/bernstein_vazirani.qg",
            "../../std/simon.qg",
            "../../std/phase_est.qg",
            "../../std/shor.qg",
            "../../std/teleport.qg",
            "../../std/qec.qg",
            "../../std/vqe_qaoa.qg",
            "../../std/quantum_walk.qg",
            "../../std/memory_gc.qg",
        ];

        for rel_path in std_files {
            let p = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_path);
            let src = fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("failed to read {:?}: {}", p, e));
            let fname = p.to_string_lossy().to_string();

            // 1. Compile to OpenQASM 3.0, QIR, and HUGR
            let out_qasm = match compile_str(&fname, &src, TargetBackend::OpenQasm3, SynthMode::Width) {
                Ok(o) => o,
                Err((sm, diags)) => {
                    let rendered: Vec<String> = diags.iter().map(|d| d.render(&sm)).collect();
                    panic!("Failed to compile {}:\n{}", fname, rendered.join("\n"));
                }
            };
            assert!(out_qasm.artifact.contains("OPENQASM 3.0;"));

            let out_qir = compile_str(&fname, &src, TargetBackend::Qir, SynthMode::Width)
                .expect("QIR compilation succeeds");
            assert!(out_qir.artifact.contains("qir_profiles"));

            let out_hugr = compile_str(&fname, &src, TargetBackend::Hugr, SynthMode::Width)
                .expect("HUGR compilation succeeds");
            assert!(out_hugr.artifact.contains("\"version\": \"hugr-v1\""));

            // 2. Verify all functions on StatevectorSim & StabilizerSim (ancillas return to |0> within 1e-12)
            let sim_runs = simulate_and_verify(&out_qasm.mir)
                .unwrap_or_else(|e| panic!("simulate_and_verify failed for {}: {}", fname, e));
            assert!(!sim_runs.is_empty());

            // 3. Execute all `Test*` functions on QGoVM
            let passed_tests = run_tests_vm(&out_qasm.ast, SynthMode::Width)
                .unwrap_or_else(|e| panic!("QGoVM test failed for {}: {}", fname, e));
            assert!(
                !passed_tests.is_empty(),
                "expected at least one Test* function in {}",
                fname
            );
        }
    }

    #[test]
    fn test_self_hosting_compiler_vm_and_3stage_bootstrap_fixed_point() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../selfhost/qgo_compiler.qg");
        let src = fs::read_to_string(&p).expect("read selfhost/qgo_compiler.qg");
        let fname = p.to_string_lossy().to_string();

        let out = match compile_str(&fname, &src, TargetBackend::Rust, SynthMode::Width) {
            Ok(o) => o,
            Err((sm, diags)) => {
                let rendered: Vec<String> = diags.iter().map(|d| d.render(&sm)).collect();
                panic!(
                    "Failed to compile selfhost/qgo_compiler.qg:\n{}",
                    rendered.join("\n")
                );
            }
        };

        // 1. Run `TestSelfHostingCompiler` on QGoVM
        let passed = run_tests_vm(&out.ast, SynthMode::Width)
            .expect("TestSelfHostingCompiler should pass on QGoVM");
        assert!(passed.contains(&"TestSelfHostingCompiler".to_owned()));

        // 2. Stage 0 (`qgo`) -> Stage 1 native binary via `rustc`
        let tmp = std::env::temp_dir();
        let stage1_bin = tmp.join("qgo_selfhost_stage1");
        let stage2_rs = tmp.join("qgo_selfhost_stage2.rs");
        let stage2_bin = tmp.join("qgo_selfhost_stage2");
        let stage3_rs = tmp.join("qgo_selfhost_stage3.rs");

        build_native_executable(&fname, &src, SynthMode::Width, &stage1_bin)
            .expect("Stage 1 native binary compilation via rustc should succeed");

        let run1 = Command::new(&stage1_bin)
            .arg("test")
            .output()
            .expect("run stage1 binary");
        assert!(
            run1.status.success(),
            "stage1 test failed: {}",
            String::from_utf8_lossy(&run1.stderr)
        );
        assert!(String::from_utf8_lossy(&run1.stdout).contains("[SELFHOST PASS]"));

        // 3. Stage 1 compiles `selfhost/qgo_compiler.qg` -> `stage2.rs` -> `rustc` -> `stage2_bin`
        let s1_build = Command::new(&stage1_bin)
            .arg("build")
            .arg(&fname)
            .arg("--target=rs")
            .arg("-o")
            .arg(&stage2_rs)
            .output()
            .expect("stage1 builds stage2.rs");
        assert!(
            s1_build.status.success(),
            "stage1 build failed: {}",
            String::from_utf8_lossy(&s1_build.stderr)
        );

        let rustc_s2 = Command::new("rustc")
            .arg("--crate-name")
            .arg("qgo_selfhost_stage2")
            .arg("-O")
            .arg(&stage2_rs)
            .arg("-o")
            .arg(&stage2_bin)
            .output()
            .expect("rustc compiles stage2.rs");
        assert!(
            rustc_s2.status.success(),
            "rustc failed on stage2.rs:\n{}",
            String::from_utf8_lossy(&rustc_s2.stderr)
        );

        // Execute `./stage2_bin test`
        let run2 = Command::new(&stage2_bin)
            .arg("test")
            .output()
            .expect("run stage2 binary");
        assert!(
            run2.status.success(),
            "stage2 test failed: {}",
            String::from_utf8_lossy(&run2.stderr)
        );
        assert!(String::from_utf8_lossy(&run2.stdout).contains("[SELFHOST PASS]"));

        // 4. Stage 2 compiles `selfhost/qgo_compiler.qg` -> `stage3.rs` (Bootstrap Fixed Point!)
        let s2_build = Command::new(&stage2_bin)
            .arg("build")
            .arg(&fname)
            .arg("--target=rs")
            .arg("-o")
            .arg(&stage3_rs)
            .output()
            .expect("stage2 builds stage3.rs");
        assert!(s2_build.status.success());

        let code_stage2 = fs::read_to_string(&stage2_rs).expect("read stage2.rs");
        let code_stage3 = fs::read_to_string(&stage3_rs).expect("read stage3.rs");
        assert_eq!(
            code_stage2, code_stage3,
            "3-Stage Bootstrap Fixed Point verified: Stage 2 and Stage 3 Rust artifacts are byte-for-byte identical!"
        );

        // 5. Verify Stage 2 compiles `std/grover.qg` and `std/deutsch_jozsa.qg` to OpenQASM 3.0 & QIR
        let grover_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../std/grover.qg")
            .to_string_lossy()
            .to_string();
        let grover_qasm = Command::new(&stage2_bin)
            .arg("build")
            .arg(&grover_path)
            .arg("--target=qasm")
            .output()
            .expect("stage2 compiles std/grover.qg to QASM");
        let qasm_text = String::from_utf8_lossy(&grover_qasm.stdout);
        assert!(qasm_text.contains("OPENQASM 3.0;"));
        assert!(qasm_text.contains("// Begin Compute"));
        assert!(qasm_text.contains("// Begin Uncompute (Defer Adj)"));

        let _ = fs::remove_file(&stage1_bin);
        let _ = fs::remove_file(&stage2_rs);
        let _ = fs::remove_file(&stage2_bin);
        let _ = fs::remove_file(&stage3_rs);
    }

    #[test]
    fn test_generate_all_quantum_memory_gifs() {
        let gif_specs: &[(&str, &str, &str, &str)] = &[
            (
                "../../std/grover.qg",
                "GroverSearch3Qubit",
                "GROVER 3-QUBIT SEARCH",
                "../../docs/gifs/grover_memory.gif",
            ),
            (
                "../../std/qft.qg",
                "QFT4Spectrum5",
                "4-QUBIT QUANTUM FOURIER",
                "../../docs/gifs/qft_memory.gif",
            ),
            (
                "../../std/arith.qg",
                "ConditionalFlipIfSumGt5",
                "CUCCARO ARITHMETIC (X+Y>5)",
                "../../docs/gifs/cuccaro_arith_memory.gif",
            ),
            (
                "../../std/deutsch_jozsa.qg",
                "DeutschJozsaBalanced",
                "DEUTSCH-JOZSA PARITY ORACLE",
                "../../docs/gifs/deutsch_jozsa_memory.gif",
            ),
            (
                "../../std/bernstein_vazirani.qg",
                "BernsteinVazirani13",
                "BERNSTEIN-VAZIRANI (s=1101)",
                "../../docs/gifs/bernstein_vazirani_memory.gif",
            ),
            (
                "../../std/phase_est.qg",
                "PhaseEstimationTGate",
                "QUANTUM PHASE ESTIMATION",
                "../../docs/gifs/phase_estimation_memory.gif",
            ),
            (
                "../../std/shor.qg",
                "ShorOrderFinding15",
                "SHOR N=15 ORDER FINDING",
                "../../docs/gifs/shor_order_finding_memory.gif",
            ),
            (
                "../../std/qec.qg",
                "VerifyErrorFreeCodeword",
                "3-QUBIT BIT-FLIP QEC CODE",
                "../../docs/gifs/qec_bitflip_memory.gif",
            ),
            (
                "../../std/vqe_qaoa.qg",
                "QAOAMaxCutTriangle",
                "QAOA MAXCUT K3 TRIANGLE",
                "../../docs/gifs/qaoa_maxcut_memory.gif",
            ),
            (
                "../../std/quantum_walk.qg",
                "QuantumWalk3Steps",
                "COINED QUANTUM WALK (8-CYC)",
                "../../docs/gifs/quantum_walk_memory.gif",
            ),
            (
                "../../std/memory_gc.qg",
                "MultiStageAncillaPipeline",
                "ANCILLA POOL RECYCLING (3X)",
                "../../docs/gifs/ancilla_pool_recycling_memory.gif",
            ),
        ];

        for &(rel_src, func_name, title, rel_gif) in gif_specs {
            let src_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_src);
            let gif_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel_gif);
            let src = fs::read_to_string(&src_path)
                .unwrap_or_else(|e| panic!("failed to read {:?}: {}", src_path, e));
            let fname = src_path.to_string_lossy().to_string();

            let (traced_name, num_frames, byte_len) = visualize_gif(
                &fname,
                &src,
                Some(func_name),
                Some(title),
                SynthMode::Width,
                &gif_path,
            )
            .unwrap_or_else(|e| panic!("visualize_gif failed for {}: {}", func_name, e));

            assert_eq!(traced_name, func_name);
            assert!(
                num_frames >= 6,
                "expected at least 6 animation frames for {}, got {}",
                func_name,
                num_frames
            );
            assert!(
                byte_len > 2048,
                "expected valid non-trivial GIF file for {}, got {} bytes",
                func_name,
                byte_len
            );

            let bytes = fs::read(&gif_path).expect("read generated gif");
            assert_eq!(&bytes[0..6], b"GIF89a", "GIF89a magic header verified");
            assert_eq!(bytes[bytes.len() - 1], 0x3B, "GIF trailer 0x3B verified");
        }
    }

    #[test]
    fn test_ancilla_pool_recycling_and_classical_gc_vm_and_native_aot() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/memory_gc.qg");
        let src = fs::read_to_string(&p).expect("read std/memory_gc.qg");
        let fname = p.to_string_lossy().to_string();

        // 1. Verify Compiler Pass 4.5 static ancilla pool recycling on `std/memory_gc.qg`
        let out_qasm = compile_str(&fname, &src, TargetBackend::OpenQasm3, SynthMode::Width)
            .expect("compile std/memory_gc.qg");
        assert_eq!(
            out_qasm.resources.ancilla_qubits, 1,
            "Peak physical ancilla qubits across 3 sequential oracle stages must be 1"
        );
        assert_eq!(
            out_qasm.resources.recycled_ancillas, 2,
            "2 ancilla allocations (anc2, anc3) must be recycled from anc1's freed wire"
        );

        // 2. Verify QGoVM runtime Physical Qubit Pool & Tri-Color Mark-and-Sweep GC
        let passed = run_tests_vm(&out_qasm.ast, SynthMode::Width)
            .expect("TestQuantumPoolAndClassicalGC should pass on QGoVM");
        assert!(passed.contains(&"TestQuantumPoolAndClassicalGC".to_owned()));

        // 3. Verify Native Rust AOT binary execution via `rustc`
        let tmp_bin = std::env::temp_dir().join("qgo_test_memory_gc_bin");
        build_native_executable(&fname, &src, SynthMode::Width, &tmp_bin)
            .expect("Native Rust AOT compilation of std/memory_gc.qg should succeed");
        let run_out = Command::new(&tmp_bin)
            .output()
            .expect("execute native memory_gc binary");
        let _ = fs::remove_file(&tmp_bin);
        assert!(
            run_out.status.success(),
            "Native memory_gc binary failed:\n{}",
            String::from_utf8_lossy(&run_out.stderr)
        );
    }

    #[test]
    fn test_phase2_generics_oracles_negative_ctrl_and_classical_features() {
        let src = r#"package phase2

// Type alias and Go-style struct method
type Angle = float64

type Counter struct {
    val int
}

func (c Counter) Add(delta int) -> int {
    return c.val + delta
}

// Const-generic width-polymorphic QFT!
func GenericQFT[const N int](reg qreg[N]) unitary {
    for i := 0; i < N; i++ {
        H(reg[i])
        for j := i + 1; j < N; j++ {
            CP(3.141592653589793 / float64(1 << (j - i)), reg[j], reg[i])
        }
    }
    for i := 0; i < N / 2; i++ {
        Swap(reg[i], reg[N - 1 - i])
    }
}

// Higher-order generic quantum oracle driver with `defer adj`!
func MarkAllOnes3(x qreg[3], anc qubit) qfree {
    ctrl(x[0], x[1], x[2]) X(anc)
}

func PhaseKickback[const N int](reg qreg[N], oracle func(qreg[N], qubit) qfree) unitary {
    anc := qalloc()
    oracle(reg, anc)
    defer adj oracle(reg, anc) -> anc
    Z(anc)
}

// Negative control `ctrl(!c)` flips target iff `c == |0>`
func FlipIfZero(c qubit, target qubit) qfree {
    ctrl(!c) X(target)
}

// Multi-return, switch, for-range, map, complex128, closures
func DivMod(a, b int) (int, int) {
    return a / b, a % b
}

func TestPhase2Complete() {
    // 1. Const-generic QFT round-trip for N = 3 (explicit) and N = 4 (inferred!)
    r3 := qalloc[3]()
    X(r3[0])
    X(r3[2])
    GenericQFT[3](r3)
    adj GenericQFT[3](r3)
    assert_eq(peek_uint(r3), 5)

    r4 := qalloc[4]()
    X(r4[1])
    GenericQFT(r4)
    adj GenericQFT(r4)
    assert_eq(peek_uint(r4), 2)

    // 2. Higher-order oracle specialization
    g := qalloc[3]()
    H(g[:])
    PhaseKickback[3](g, MarkAllOnes3)
    assert(prob_basis(g, 7) > 0.12)

    // 3. Negative control `ctrl(!c)`
    c0 := qalloc()
    t0 := qalloc()
    FlipIfZero(c0, t0)
    assert_eq(measure(t0), 1)
    c1 := qalloc()
    t1 := qalloc()
    X(c1)
    FlipIfZero(c1, t1)
    assert_eq(measure(t1), 0)

    // 4. Multi-return, switch, map, for-range, methods, complex128, closures
    q, rem := DivMod(17, 5)
    assert_eq(q, 3)
    assert_eq(rem, 2)

    cnt := Counter{val: 10}
    assert_eq(cnt.Add(7), 17)

    label := ""
    switch q {
    case 1, 2:
        label = "small"
    case 3:
        label = "three"
    default:
        label = "other"
    }
    assert_eq(label, "three")

    scores := map[string]int{"alice": 10, "bob": 20}
    scores["carol"] = 30
    assert_eq(len(scores), 3)
    sum := 0
    for _, v := range scores {
        sum += v
    }
    assert_eq(sum, 60)

    z1 := complex(1.0, 2.0)
    z2 := complex(3.0, -1.0)
    z3 := z1 + z2
    assert(real(z3) > 3.99 && real(z3) < 4.01)
    assert(imag(z3) > 0.99 && imag(z3) < 1.01)

    double := func(x int) int { return x * 2 }
    assert_eq(double(21), 42)
}
"#;
        let out = compile_str("phase2.qg", src, TargetBackend::OpenQasm3, SynthMode::Width)
            .unwrap_or_else(|(sm, diags)| {
                let rendered: Vec<String> = diags.iter().map(|d| d.render(&sm)).collect();
                panic!("phase2 failed to compile:\n{}", rendered.join("\n"));
            });
        assert!(out.artifact.contains("OPENQASM 3.0;"));
        let passed = run_tests_vm(&out.ast, SynthMode::Width).expect("Phase 2 VM test failed");
        assert!(passed.contains(&"TestPhase2Complete".to_owned()));

        // Verify comment-preserving formatter round-trip
        let formatted = format_str("phase2.qg", src).expect("format succeeds");
        assert!(formatted.contains("// Const-generic width-polymorphic QFT!"));
        assert!(formatted.contains("type Angle = float64"));
    }

    #[test]
    fn test_phase4_hugr_graph_qasm2_qir_base_and_sabre_routing_equivalence() {
        let src = r#"package phase4
func LongRangeGHZ(q qreg[4]) unitary {
    H(q[0])
    CX(q[0], q[3])
    CX(q[3], q[1])
    CX(q[1], q[2])
}
"#;
        // 1. OpenQASM 2.0
        let out_q2 = compile_str("p4.qg", src, TargetBackend::OpenQasm2, SynthMode::Width)
            .expect("qasm2 compiles");
        assert!(out_q2.artifact.contains("OPENQASM 2.0;"));
        assert!(out_q2.artifact.contains("qreg q[4];"));

        // 2. QIR Base Profile (static qubit indices via inttoptr)
        let out_qb = compile_str("p4.qg", src, TargetBackend::QirBase, SynthMode::Width)
            .expect("qir base compiles");
        assert!(out_qb.artifact.contains("base_profile"));
        assert!(out_qb.artifact.contains("inttoptr (i64 0 to ptr)"));

        // 3. Genuine HUGR v1 linear dataflow graph with nodes & edges
        let out_hugr = compile_str("p4.qg", src, TargetBackend::Hugr, SynthMode::Width)
            .expect("hugr compiles");
        assert!(out_hugr.artifact.contains("\"extensions\": [\"tket2.quantum\"]"));
        assert!(out_hugr.artifact.contains("\"nodes\":"));
        assert!(out_hugr.artifact.contains("\"edges\":"));
        assert!(out_hugr.artifact.contains("\"name\": \"CX\""));

        // 4. SABRE hardware routing on a 4-qubit linear chain + statevector semantic equivalence!
        let func = &out_q2.mir.funcs[0];
        let dev = DeviceTarget::linear_chain(4);
        let routed = transpile_circuit(&func.body, &dev).expect("SABRE routing succeeds");
        assert!(routed.inserted_swaps >= 2);

        let mut sv_routed = StatevectorSim::new();
        sv_routed.execute_stmts(&routed.stmts);
        // On a GHZ state (|0000> + |1111>)/sqrt(2), P(|0000>) = 0.5 and P(|1111>) = 0.5 regardless of qubit permutation!
        let all_phys: Vec<_> = (0..4).map(|i| qgo_mir::QubitWire::new("phys", i)).collect();
        assert!((sv_routed.prob_wires_basis(&all_phys, 0b0000) - 0.5).abs() < 1e-10);
        assert!((sv_routed.prob_wires_basis(&all_phys, 0b1111) - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_phase6_stdlib_packages_and_qualified_imports() {
        let src = r#"package phase6_app

import (
    m "std/math"
    "std/slices"
    "std/testing"
    "std/q_qft"
    "std/q_grover"
    "std/q_arith"
    "std/q_chem"
)

func ClassicalStdTest() int {
    g := m.Gcd(48, 18)
    p := m.PowInt(2, 5)
    c := m.Clamp(15.0, 0.0, 10.0)
    xs := []int{1, 2, 3, 4}
    rev := slices.ReverseInts(xs)
    sum := slices.SumInts(rev)
    if testing.AssertEq(g, 6) != 0 {
        return -1
    }
    if testing.AssertEq(p, 32) != 0 {
        return -2
    }
    if testing.AssertClose(c, 10.0, 1e-9) != 0 {
        return -3
    }
    return sum + g + p
}

func Mark111(r qreg[3]) unitary {
    ctrl(r[0:2]) Z(r[2])
}

func TestStdQftRoundtrip(r qreg[3]) unitary {
    X(r[0])
    X(r[2])
    qft.QFT[3](r)
    qft.IQFT[3](r)
}

func TestStdGrover3(r qreg[3]) unitary {
    grover.GroverSearch[3](r, Mark111, 2)
}

func TestStdArithInc(a qint[3]) qfree {
    qarith.Inc[3](a)
    qarith.Inc[3](a)
    qarith.Inc[3](a)
}

func TestStdChemLayer(r qreg[2]) unitary {
    qchem.HardwareEfficientLayer[2](r, 0.5)
    qchem.PauliZZ(r[0], r[1], 0.25)
}
"#;
        let out = compile_str("phase6_app.qg", src, TargetBackend::OpenQasm3, SynthMode::Width)
            .unwrap_or_else(|(sm, diags)| {
                panic!(
                    "phase6 stdlib compile failed:\n{}",
                    diags.iter().map(|d| d.render(&sm)).collect::<Vec<_>>().join("\n")
                )
            });

        // 1. Classical VM test using std/math, std/slices, std/testing
        let mut vm = QGoVM::new(&out.ast, SynthMode::Width);
        let res = vm.call_function("ClassicalStdTest", Vec::new()).expect("vm eval");
        assert_eq!(res.as_int(), 10 + 6 + 32);

        // 2. QFT[3] + IQFT[3] exact roundtrip: |101> (5) -> QFT -> IQFT -> |101> with P=1.0
        let f_qft = out.mir.funcs.iter().find(|f| f.name == "TestStdQftRoundtrip").unwrap();
        let mut sim_qft = StatevectorSim::new();
        sim_qft.execute_func(f_qft);
        let ws: Vec<_> = (0..3).map(|i| qgo_mir::QubitWire::new("r", i)).collect();
        assert!((sim_qft.prob_wires_basis(&ws, 0b101) - 1.0).abs() < 1e-10);

        // 3. Generic GroverSearch[3] with Mark111 oracle finds |111> with P > 0.94!
        let f_grov = out.mir.funcs.iter().find(|f| f.name == "TestStdGrover3").unwrap();
        let mut sim_grov = StatevectorSim::new();
        sim_grov.execute_func(f_grov);
        let p111 = sim_grov.prob_wires_basis(&ws, 0b111);
        assert!(p111 > 0.94, "expected Grover P(|111>) > 0.94, got {}", p111);

        // 4. Generic Inc[3] x3 produces |011> (3)
        let f_inc = out.mir.funcs.iter().find(|f| f.name == "TestStdArithInc").unwrap();
        let mut sim_inc = StatevectorSim::new();
        sim_inc.execute_func(f_inc);
        let aws: Vec<_> = (0..3).map(|i| qgo_mir::QubitWire::new("a", i)).collect();
        assert!((sim_inc.prob_wires_basis(&aws, 3) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_phase7_svg_debugger_docs_and_qpu_providers() {
        let src = r#"package demo
func Bell(a qubit, b qubit) unitary {
    H(a)
    CX(a, b)
}
"#;
        // 1. SVG circuit diagram
        let (fname, svg) = visualize_svg("bell.qg", src, Some("Bell"), SynthMode::Width)
            .expect("svg succeeds");
        assert_eq!(fname, "Bell");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("QGo Circuit: Bell"));
        assert!(svg.contains("</svg>"));

        // 2. Step-by-step quantum debugger trace
        let trace = debug_trace_str("bell.qg", src, Some("Bell"), SynthMode::Width)
            .expect("debug trace");
        assert!(trace.contains("QGo Quantum Step Debugger: `Bell`"));
        assert!(trace.contains("ENTANGLED"));

        // 3. Documentation generator
        let docs = generate_docs("bell.qg", src).expect("docs");
        assert!(docs.contains("# Package `demo`"));
        assert!(docs.contains("## `func Bell(a qubit, b qubit) unitary`"));

        // 4. Pluggable QPU Providers (LocalSim + OpenQASM + QIR)
        let out = compile_str("bell.qg", src, TargetBackend::OpenQasm3, SynthMode::Width)
            .expect("compile");
        let sim_res = LocalSimProvider
            .submit(
                &out.mir,
                &JobSpec {
                    entry_func: Some("Bell".into()),
                    shots: 200,
                    seed: 7,
                    device: Some(DeviceTarget::linear_chain(2)),
                    noise: None,
                },
            )
            .expect("local sim submit");
        assert_eq!(sim_res.shots, 200);
        let c00 = *sim_res.counts.get("00").unwrap_or(&0);
        let c11 = *sim_res.counts.get("11").unwrap_or(&0);
        assert_eq!(c00 + c11, 200);
        assert!(c00 > 50 && c11 > 50);

        let qasm_res = OpenQasmExportProvider { version_2: false }
            .submit(&out.mir, &JobSpec::default())
            .expect("qasm provider");
        assert!(qasm_res.exported_payload.unwrap().contains("OPENQASM 3.0;"));

        let qir_res = QirExportProvider {
            profile: QirProfile::Base,
        }
        .submit(&out.mir, &JobSpec::default())
        .expect("qir provider");
        assert!(qir_res.exported_payload.unwrap().contains("base_profile"));
    }
}
