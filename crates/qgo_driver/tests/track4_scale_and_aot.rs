//! Track 4 Verification:
//! 1. Multi-threaded 15-qubit `StatevectorSim` exactness (both inner-qubit and top-qubit parallel splits)
//! 2. Native AOT real closure body execution (`Expr::FuncLit`)
//! 3. Persistent `BuildCache` and `discover_project_files` project-mode resolution

use std::fs;
use std::process::Command;
use qgo_driver::{build_native_executable, discover_project_files, BuildCache};
use qgo_mir::{MirGateKind, QubitWire};
use qgo_opt::SynthMode;
use qgo_sim::StatevectorSim;

#[test]
fn test_multithreaded_15_qubit_statevector_exactness() {
    let mut sim = StatevectorSim::new();
    let n = 15usize; // 2^15 = 32,768 amplitudes -> activates parallel `std::thread::scope`!
    let wires: Vec<QubitWire> = (0..n).map(|i| QubitWire::new("q", i)).collect();
    for w in &wires {
        sim.allocate_wire(w.clone(), false);
    }
    // Prepare 15-qubit GHZ state (tests both inner-qubit chunks and top-qubit split!)
    sim.apply_gate(&MirGateKind::H, &[], std::slice::from_ref(&wires[0]));
    for i in 0..(n - 1) {
        sim.apply_gate(
            &MirGateKind::X,
            std::slice::from_ref(&wires[i]),
            std::slice::from_ref(&wires[i + 1]),
        );
    }
    // Apply a phase on the top-most qubit (exercises `block_len == dim` parallel path)
    sim.apply_gate(&MirGateKind::Z, &[], std::slice::from_ref(&wires[n - 1]));

    let p0 = sim.prob_wires_basis(&wires, 0);
    let p_all_one = sim.prob_wires_basis(&wires, (1usize << n) - 1);
    assert!((p0 - 0.5).abs() < 1e-12, "p0={}", p0);
    assert!((p_all_one - 0.5).abs() < 1e-12, "p_all_one={}", p_all_one);
    assert!((sim.state[(1usize << n) - 1].re + std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
}

#[test]
fn test_native_aot_real_closure_body_execution() {
    let src = r#"package main

func main() {
    scale := 3
    f := func(x int) int {
        return x * scale + 1
    }
    println(f(10), f(4))
}
"#;
    let bin = std::env::temp_dir().join("qgo_aot_closure_test_bin");
    let _ = fs::remove_file(&bin);
    build_native_executable("clos.qg", src, SynthMode::Width, &bin).expect("AOT closure build");
    let run = Command::new(&bin).output().expect("exec closure bin");
    let _ = fs::remove_file(&bin);
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let out = String::from_utf8_lossy(&run.stdout);
    assert_eq!(out.trim(), "31 13", "unexpected closure output: {}", out);
}

#[test]
fn test_build_cache_and_project_discovery() {
    let tmp = std::env::temp_dir().join("qgo_track4_cache_test");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let cache = BuildCache::new(&tmp);
    assert!(cache.get(0x1234, "qasm3").is_none());
    cache.put(0x1234, "qasm3", "OPENQASM 3.0;\n");
    assert_eq!(cache.get(0x1234, "qasm3").as_deref(), Some("OPENQASM 3.0;\n"));

    let single = discover_project_files(Some("foo.qg")).unwrap();
    assert_eq!(single.len(), 1);
    let _ = fs::remove_dir_all(&tmp);
}
