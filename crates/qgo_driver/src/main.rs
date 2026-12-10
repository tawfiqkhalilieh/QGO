use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use qgo_driver::{
    build_native_executable, compile_str, debug_trace_str, discover_project_files,
    estimate_surface_code, format_str, generate_docs, init_project, run_main_vm, run_tests_vm,
    simulate_and_verify, visualize_gif, visualize_svg, AzureQuantumProvider, DeviceTarget,
    IbmQuantumProvider, IonQProvider, JobSpec, LocalSimProvider, QpuProvider, ReplSession,
    TargetBackend,
};
use qgo_lsp::{publish_diagnostics_json, LspServer};
use qgo_opt::SynthMode;
use qgo_sim::NoiseModel;

fn print_usage() {
    println!("QGo Quantum Compiler (qgo v{})", env!("CARGO_PKG_VERSION"));
    println!("Usage:");
    println!("  qgo init     <name>");
    println!("  qgo check    <file.qg>");
    println!("  qgo build    <file.qg> [--target=qasm|qasm2|qir|qir-base|hugr|rs|native] [--device=linear|grid|all-to-all] [-o <out>] [--synth-mode=width|depth]");
    println!("  qgo run      <file.qg> [--shots=<N>] [--seed=<u64>] [--entry=<func>] [--provider=local|ionq|ibm|azure] [--backend-url=<url>] [--device=linear|grid|all-to-all] [--noise=<p1>,<p2>]");
    println!("  qgo bench    <file.qg> [--iters=<N>] [--vm=bytecode|ast] [--backend=auto|statevector]");
    println!("  qgo test     [file.qg | ./. | ./...] [--synth-mode=width|depth]");
    println!("  qgo estimate <file.qg> [--surface-code] [--synth-mode=width|depth]");
    println!("  qgo debug    <file.qg> [func_name] [--synth-mode=width|depth]");
    println!("  qgo doc      <file.qg>");
    println!("  qgo viz      <file.qg> [func_name] [--format=gif|svg] [-o <out>]");
    println!("  qgo fmt      <file.qg> [-w|--check]");
    println!("  qgo repl");
    println!("  qgo lsp      [--stdio | <file.qg>]");
    println!("  qgo --version | --help");
}

fn parse_device_flag(val: &str, qubits: usize) -> Option<DeviceTarget> {
    let n = qubits.max(4);
    match val {
        "linear" => Some(DeviceTarget::linear_chain(n)),
        "grid" => {
            let side = ((n as f64).sqrt().ceil() as usize).max(2);
            Some(DeviceTarget::grid(side, side))
        }
        "all-to-all" => Some(DeviceTarget::all_to_all(n)),
        _ => None,
    }
}

fn parse_noise_flag(val: &str) -> Option<NoiseModel> {
    let parts: Vec<f64> = val
        .split(',')
        .filter_map(|p| p.trim().parse::<f64>().ok())
        .collect();
    if parts.is_empty() {
        return None;
    }
    let p1 = parts[0];
    let p2 = parts.get(1).copied().unwrap_or(p1 * 10.0);
    Some(NoiseModel::depolarizing(p1, p2))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    let subcmd = args[1].as_str();

    if matches!(subcmd, "--version" | "-V" | "version") {
        println!("qgo {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if matches!(subcmd, "--help" | "-h" | "help") {
        print_usage();
        return;
    }

    // `qgo repl` interactive quantum-classical session
    if subcmd == "repl" {
        let mut repl = ReplSession::new();
        if let Err(e) = repl.run_stdio() {
            eprintln!("qgo repl error: {}", e);
            process::exit(1);
        }
        return;
    }

    // `qgo lsp --stdio` does not require a filepath
    if subcmd == "lsp" && (args.len() == 2 || args.iter().any(|a| a == "--stdio")) {
        let mut srv = LspServer::new();
        if let Err(e) = srv.run_stdio() {
            eprintln!("qgo lsp error: {}", e);
            process::exit(1);
        }
        return;
    }

    // Project-mode discovery when `check`/`test`/`build`/`run` is called with no path or `.` / `./...`
    let (filepath_owned, flag_start) = if matches!(subcmd, "check" | "test" | "build" | "run")
        && (args.len() == 2 || args[2].starts_with('-') || args[2] == "." || args[2] == "./...")
    {
        let raw_arg = if args.len() > 2 && !args[2].starts_with('-') {
            Some(args[2].as_str())
        } else {
            None
        };
        let files = match discover_project_files(raw_arg) {
            Ok(fs) => fs,
            Err(e) => {
                eprintln!("error: {}", e);
                process::exit(1);
            }
        };
        if raw_arg == Some("./...") && matches!(subcmd, "check" | "test") {
            let mut failed = false;
            for f in files {
                let fp = f.to_string_lossy().to_string();
                let Ok(s) = fs::read_to_string(&f) else { continue };
                match compile_str(&fp, &s, TargetBackend::OpenQasm3, SynthMode::Width) {
                    Ok(out) => {
                        if subcmd == "check" {
                            println!("[OK] {} ({} funcs)", fp, out.mir.funcs.len());
                        } else if let Err(e) = simulate_and_verify(&out.mir) {
                            eprintln!("[FAIL] {}: {}", fp, e);
                            failed = true;
                        } else {
                            println!("[PASS] {}", fp);
                        }
                    }
                    Err((sm, diags)) => {
                        for d in diags {
                            eprint!("{}", d.render(&sm));
                        }
                        failed = true;
                    }
                }
            }
            if failed {
                process::exit(1);
            }
            return;
        }
        let fstart = if raw_arg.is_some() { 3 } else { 2 };
        (files[0].to_string_lossy().to_string(), fstart)
    } else {
        if args.len() < 3 {
            print_usage();
            process::exit(1);
        }
        (args[2].clone(), 3)
    };

    if subcmd == "init" {
        let name = &args[2];
        let dir = PathBuf::from(name);
        if let Err(e) = init_project(&dir, name) {
            eprintln!("error: {}", e);
            process::exit(1);
        }
        println!("Initialized QGo project `{}` (qgo.toml + main.qg)", name);
        return;
    }

    let filepath = filepath_owned.as_str();
    let mut target = TargetBackend::OpenQasm3;
    let mut synth_mode = SynthMode::Width;
    let mut native_bin = false;
    let mut out_path: Option<PathBuf> = None;
    let mut shots: Option<usize> = None;
    let mut seed: u64 = 42;
    let mut entry_func: Option<String> = None;
    let mut device_flag: Option<String> = None;
    let mut noise_flag: Option<NoiseModel> = None;
    let mut provider_flag = "local".to_string();
    let mut backend_url: Option<String> = None;
    let mut surface_code = false;
    let mut viz_format = "gif".to_string();
    let mut fmt_write = false;
    let mut fmt_check = false;

    let mut i = flag_start;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--target=qir" {
            target = TargetBackend::Qir;
        } else if arg == "--target=qir-base" {
            target = TargetBackend::QirBase;
        } else if arg == "--target=hugr" {
            target = TargetBackend::Hugr;
        } else if arg == "--target=qasm" {
            target = TargetBackend::OpenQasm3;
        } else if arg == "--target=qasm2" {
            target = TargetBackend::OpenQasm2;
        } else if arg == "--target=rs" {
            target = TargetBackend::Rust;
        } else if arg == "--target=native" {
            target = TargetBackend::Rust;
            native_bin = true;
        } else if arg == "--synth-mode=depth" {
            synth_mode = SynthMode::Depth;
        } else if arg == "--synth-mode=width" {
            synth_mode = SynthMode::Width;
        } else if let Some(v) = arg.strip_prefix("--shots=") {
            shots = v.parse::<usize>().ok();
        } else if let Some(v) = arg.strip_prefix("--seed=") {
            if let Ok(s) = v.parse::<u64>() {
                seed = s;
            }
        } else if let Some(v) = arg.strip_prefix("--entry=") {
            entry_func = Some(v.to_string());
        } else if let Some(v) = arg.strip_prefix("--device=") {
            device_flag = Some(v.to_string());
        } else if let Some(v) = arg.strip_prefix("--noise=") {
            noise_flag = parse_noise_flag(v);
        } else if let Some(v) = arg.strip_prefix("--provider=") {
            provider_flag = v.to_string();
        } else if let Some(v) = arg.strip_prefix("--backend-url=") {
            backend_url = Some(v.to_string());
        } else if arg == "--surface-code" {
            surface_code = true;
        } else if let Some(v) = arg.strip_prefix("--format=") {
            viz_format = v.to_string();
        } else if arg == "-w" || arg == "--write" {
            fmt_write = true;
        } else if arg == "--check" {
            fmt_check = true;
        } else if arg == "-o" && i + 1 < args.len() {
            out_path = Some(PathBuf::from(&args[i + 1]));
            i += 1;
        }
        i += 1;
    }

    let src = match fs::read_to_string(filepath) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{}`: {}", filepath, e);
            process::exit(1);
        }
    };

    match subcmd {
        "check" => match compile_str(filepath, &src, TargetBackend::OpenQasm3, synth_mode) {
            Ok(out) => {
                println!(
                    "[OK] {} ({} functions, {} logical qubits, {} peak ancillas)",
                    filepath,
                    out.mir.funcs.len(),
                    out.resources.logical_qubits,
                    out.resources.ancilla_qubits
                );
            }
            Err((sm, diags)) => {
                for d in diags {
                    eprint!("{}", d.render(&sm));
                }
                process::exit(1);
            }
        },
        "build" => {
            if native_bin {
                let bin_dest = out_path.unwrap_or_else(|| PathBuf::from("a.out"));
                if let Err(err) = build_native_executable(filepath, &src, synth_mode, &bin_dest) {
                    eprintln!("{}", err);
                    process::exit(1);
                }
            } else {
                match compile_str(filepath, &src, target, synth_mode) {
                    Ok(out) => {
                        if let Some(dest) = out_path {
                            let _ = fs::write(dest, &out.artifact);
                        } else {
                            print!("{}", out.artifact);
                        }
                    }
                    Err((sm, diags)) => {
                        for d in diags {
                            eprint!("{}", d.render(&sm));
                        }
                        process::exit(1);
                    }
                }
            }
        }
        "estimate" => match compile_str(filepath, &src, target, synth_mode) {
            Ok(out) => {
                println!("=== QGo Quantum Resource Estimate ({}) ===", filepath);
                println!("Logical Qubits     : {}", out.resources.logical_qubits);
                println!("Peak Ancilla Qubits: {}", out.resources.ancilla_qubits);
                println!("Recycled Ancillas  : {}", out.resources.recycled_ancillas);
                println!("1-Qubit Gates      : {}", out.resources.single_qubit_gates);
                println!("2-Qubit Gates      : {}", out.resources.two_qubit_gates);
                println!("Toffoli (CCX) Gates: {}", out.resources.toffoli_gates);
                println!("Estimated T-Count  : {}", out.resources.t_count);
                println!("Circuit Gate Depth : {}", out.resources.circuit_depth);
                if surface_code {
                    let sc = estimate_surface_code(&out.resources, 1e-3, 1e-2, 1000.0);
                    println!("--- Fault-Tolerant Surface Code Estimate (p_phys=1e-3, budget=1e-2, cycle=1us) ---");
                    println!("Code Distance (d)  : {}", sc.code_distance);
                    println!("Physical Qubits    : {}", sc.total_physical_qubits);
                    println!("Magic Factories    : {}", sc.magic_state_factories);
                    println!("Runtime (ms)       : {:.4}", sc.estimated_runtime_ms);
                }
            }
            Err((sm, diags)) => {
                for d in diags {
                    eprint!("{}", d.render(&sm));
                }
                process::exit(1);
            }
        },
        "run" => match compile_str(filepath, &src, target, synth_mode) {
            Ok(out) => {
                if shots.is_some() || provider_flag != "local" {
                    let n_shots = shots.unwrap_or(1024);
                    let total_q = out.resources.logical_qubits + out.resources.ancilla_qubits;
                    let device = device_flag
                        .as_deref()
                        .and_then(|d| parse_device_flag(d, total_q));
                    let spec = JobSpec {
                        entry_func,
                        shots: n_shots,
                        seed,
                        device,
                        noise: noise_flag,
                    };
                    let res = match provider_flag.as_str() {
                        "ionq" => {
                            let mut p = IonQProvider::from_env();
                            if let Some(u) = backend_url {
                                p.base_url = u;
                            }
                            p.submit(&out.mir, &spec)
                        }
                        "ibm" => {
                            let mut p = IbmQuantumProvider::from_env();
                            if let Some(u) = backend_url {
                                p.base_url = u;
                            }
                            p.submit(&out.mir, &spec)
                        }
                        "azure" => {
                            let mut p = AzureQuantumProvider::from_env();
                            if let Some(u) = backend_url {
                                p.base_url = u;
                            }
                            p.submit(&out.mir, &spec)
                        }
                        _ => LocalSimProvider.submit(&out.mir, &spec),
                    };
                    match res {
                        Ok(res) => {
                            println!(
                                "=== QGo Shot Sampling: `{}` ({} shots, backend={}, swaps={}) ===",
                                res.entry_func, res.shots, res.backend_name, res.inserted_swaps
                            );
                            for (bits, count) in &res.counts {
                                let pct = (*count as f64 / res.shots.max(1) as f64) * 100.0;
                                println!("  |{}\u{27E9} : {:>6} ({:>5.1}%)", bits, count, pct);
                            }
                        }
                        Err(msg) => {
                            eprintln!("[FAIL] {}", msg);
                            process::exit(1);
                        }
                    }
                    return;
                }

                let extra_args: Vec<String> = args[3..]
                    .iter()
                    .filter(|a| {
                        !a.starts_with("--target=")
                            && !a.starts_with("--synth-mode=")
                            && !a.starts_with("--shots=")
                            && !a.starts_with("--seed=")
                            && !a.starts_with("--entry=")
                            && !a.starts_with("--device=")
                            && !a.starts_with("--noise=")
                    })
                    .cloned()
                    .collect();
                match run_main_vm(&out.ast, synth_mode, extra_args) {
                    Ok(Some(stdout)) => {
                        print!("{}", stdout);
                    }
                    Ok(None) => match simulate_and_verify(&out.mir) {
                        Ok(runs) => {
                            for (fname, nq) in runs {
                                println!(
                                    "[PASS] {} ({} qubits simulated, all ancillas verified |0>)",
                                    fname, nq
                                );
                            }
                        }
                        Err(msg) => {
                            eprintln!("[FAIL] {}", msg);
                            process::exit(1);
                        }
                    },
                    Err(msg) => {
                        eprintln!("[FAIL] {}", msg);
                        process::exit(1);
                    }
                }
            }
            Err((sm, diags)) => {
                for d in diags {
                    eprint!("{}", d.render(&sm));
                }
                process::exit(1);
            }
        },
        "test" => match compile_str(filepath, &src, target, synth_mode) {
            Ok(out) => {
                match simulate_and_verify(&out.mir) {
                    Ok(runs) => {
                        for (fname, nq) in runs {
                            println!(
                                "[PASS] {} ({} qubits simulated, all ancillas verified |0>)",
                                fname, nq
                            );
                        }
                    }
                    Err(msg) => {
                        eprintln!("[FAIL] {}", msg);
                        process::exit(1);
                    }
                }
                match run_tests_vm(&out.ast, synth_mode) {
                    Ok(tests) => {
                        for tname in tests {
                            println!("[PASS] {} (QGoVM statevector + classical assertions)", tname);
                        }
                    }
                    Err(msg) => {
                        eprintln!("[FAIL] {}", msg);
                        process::exit(1);
                    }
                }
            }
            Err((sm, diags)) => {
                for d in diags {
                    eprint!("{}", d.render(&sm));
                }
                process::exit(1);
            }
        },
        "debug" => {
            let func_arg = args[3..]
                .iter()
                .find(|a| !a.starts_with('-'))
                .map(|s| s.as_str());
            match debug_trace_str(filepath, &src, func_arg, synth_mode) {
                Ok(trace) => print!("{}", trace),
                Err(msg) => {
                    eprintln!("{}", msg);
                    process::exit(1);
                }
            }
        }
        "doc" => match generate_docs(filepath, &src) {
            Ok(md) => print!("{}", md),
            Err(msg) => {
                eprintln!("{}", msg);
                process::exit(1);
            }
        },
        "viz" => {
            let func_arg = args[3..]
                .iter()
                .find(|a| !a.starts_with('-') && Some(PathBuf::from(a.as_str())) != out_path)
                .map(|s| s.as_str());
            if viz_format == "svg"
                || out_path
                    .as_ref()
                    .and_then(|p| p.extension())
                    .and_then(|s| s.to_str())
                    == Some("svg")
            {
                let svg_dest = out_path.unwrap_or_else(|| PathBuf::from("circuit.svg"));
                match visualize_svg(filepath, &src, func_arg, synth_mode) {
                    Ok((fname, svg)) => {
                        let _ = fs::write(&svg_dest, &svg);
                        println!(
                            "[VIZ] Generated SVG {:?} for `{}` ({} bytes)",
                            svg_dest,
                            fname,
                            svg.len()
                        );
                    }
                    Err(msg) => {
                        eprintln!("{}", msg);
                        process::exit(1);
                    }
                }
            } else {
                let gif_dest = out_path.unwrap_or_else(|| PathBuf::from("memory_trace.gif"));
                match visualize_gif(filepath, &src, func_arg, None, synth_mode, &gif_dest) {
                    Ok((fname, nframes, nbytes)) => {
                        println!(
                            "[VIZ] Generated {:?} for `{}` ({} frames, {} bytes)",
                            gif_dest, fname, nframes, nbytes
                        );
                    }
                    Err(msg) => {
                        eprintln!("{}", msg);
                        process::exit(1);
                    }
                }
            }
        }
        "fmt" => match format_str(filepath, &src) {
            Ok(formatted) => {
                if fmt_check {
                    if formatted != src {
                        eprintln!("error: `{}` is not formatted; run `qgo fmt -w {}`", filepath, filepath);
                        process::exit(1);
                    }
                } else if fmt_write {
                    if let Err(e) = fs::write(filepath, &formatted) {
                        eprintln!("error: failed to write `{}`: {}", filepath, e);
                        process::exit(1);
                    }
                } else {
                    print!("{}", formatted);
                }
            }
            Err((sm, diags)) => {
                for d in diags {
                    eprint!("{}", d.render(&sm));
                }
                process::exit(1);
            }
        },
        "bench" => {
            let mut iters: usize = 5;
            let mut use_bytecode = true;
            let mut auto_stab = false;
            for flag in &args[flag_start..] {
                if let Some(v) = flag.strip_prefix("--iters=") {
                    if let Ok(n) = v.parse::<usize>() {
                        iters = n.max(1);
                    }
                } else if let Some(v) = flag.strip_prefix("--vm=") {
                    use_bytecode = !v.eq_ignore_ascii_case("ast");
                } else if let Some(v) = flag.strip_prefix("--backend=") {
                    auto_stab = v.eq_ignore_ascii_case("auto")
                        || v.eq_ignore_ascii_case("stabilizer");
                }
            }
            let (ast, diags) = qgo_syntax::parse_source(qgo_span::FileId(0), &src);
            if !diags.is_empty() {
                for d in diags {
                    eprintln!("error[{}]: {}", d.code, d.message);
                }
                process::exit(1);
            }
            // Warm-up run
            {
                let mut warm_vm = qgo_sim::QGoVM::new(&ast, synth_mode)
                    .with_bytecode(use_bytecode)
                    .with_auto_stabilizer(auto_stab);
                if let Err(e) = warm_vm.run_main() {
                    eprintln!("bench error: {}", e);
                    process::exit(1);
                }
            }
            let mut times_ms = Vec::with_capacity(iters);
            for _ in 0..iters {
                let mut vm = qgo_sim::QGoVM::new(&ast, synth_mode)
                    .with_bytecode(use_bytecode)
                    .with_auto_stabilizer(auto_stab);
                let t0 = std::time::Instant::now();
                if let Err(e) = vm.run_main() {
                    eprintln!("bench error: {}", e);
                    process::exit(1);
                }
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let min_ms = times_ms[0];
            let max_ms = times_ms[times_ms.len() - 1];
            let median_ms = times_ms[times_ms.len() / 2];
            let mean_ms = times_ms.iter().sum::<f64>() / (times_ms.len() as f64);
            println!(
                "[BENCH] {} (iters={}, vm={}, backend={})",
                filepath,
                iters,
                if use_bytecode { "bytecode" } else { "ast" },
                if auto_stab { "auto" } else { "statevector" }
            );
            println!(
                "  min={:.3} ms  median={:.3} ms  mean={:.3} ms  max={:.3} ms",
                min_ms, median_ms, mean_ms, max_ms
            );
        }
        "lsp" => {
            println!("{}", publish_diagnostics_json(filepath, &src));
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}
