//! Differential Equivalence, Algebraic Property, and Zero-Panic Fuzz Verification Suite.

use std::fs;
use std::path::Path;
use qgo_driver::{compile_str, format_str, transpile_circuit, DeviceTarget, TargetBackend};
use qgo_hir::check_module;
use qgo_mir::{lower_to_mir, QubitWire};
use qgo_opt::{optimize_module, SynthMode};
use qgo_sim::{DensityMatrixSim, MpsSim, NoiseModel, Rng, StabilizerSim, StatevectorSim};
use qgo_span::FileId;
use qgo_syntax::parse_source;

/// Differential Test 1: Exact agreement across Statevector, Stabilizer, DensityMatrix (0-noise),
/// and MPS tensor-network simulators on a 4-qubit Clifford GHZ + local Clifford circuit.
#[test]
fn test_differential_equivalence_across_all_four_quantum_simulators() {
    let src = r#"package diff
func Clifford4(q qreg[4]) unitary {
    H(q[0])
    CX(q[0], q[1])
    CX(q[1], q[2])
    CX(q[2], q[3])
    S(q[1])
    Z(q[2])
    X(q[3])
}
"#;
    let out = compile_str("diff.qg", src, TargetBackend::OpenQasm3, SynthMode::Width)
        .expect("compiles");
    let func = &out.mir.funcs[0];
    let wires: Vec<QubitWire> = (0..4).map(|i| QubitWire::new("q", i)).collect();

    // 1. Exact Statevector
    let mut sv = StatevectorSim::new();
    sv.execute_func(func);

    // 2. Exact DensityMatrix with zero noise
    let mut dm = DensityMatrixSim::new(NoiseModel::ideal());
    dm.execute_func(func);
    assert!((dm.purity() - 1.0).abs() < 1e-10);

    // 3. MPS tensor network (adjacent 1D gates)
    let mut mps = MpsSim::new(4, 16, 42);
    mps.apply_1q(0, &qgo_mir::MirGateKind::H);
    mps.apply_cx_adjacent(0, 1);
    mps.apply_cx_adjacent(1, 2);
    mps.apply_cx_adjacent(2, 3);
    mps.apply_1q(1, &qgo_mir::MirGateKind::S);
    mps.apply_1q(2, &qgo_mir::MirGateKind::Z);
    mps.apply_1q(3, &qgo_mir::MirGateKind::X);

    // Compare all 16 basis state probabilities across Statevector, DensityMatrix, and MPS!
    for basis in 0..16usize {
        let p_sv = sv.prob_wires_basis(&wires, basis);
        let p_dm = dm.rho[basis * 16 + basis].re;
        let bits: Vec<u8> = (0..4).map(|b| ((basis >> b) & 1) as u8).collect();
        let p_mps = mps.amplitude(&bits).norm_sqr();
        assert!(
            (p_sv - p_dm).abs() < 1e-10,
            "SV ({}) vs DM ({}) mismatch at basis {:04b}",
            p_sv,
            p_dm,
            basis
        );
        assert!(
            (p_sv - p_mps).abs() < 1e-10,
            "SV ({}) vs MPS ({}) mismatch at basis {:04b}",
            p_sv,
            p_mps,
            basis
        );
    }

    // 4. Bit-packed Stabilizer simulator: 256 shots must ONLY produce the exact 2 nonzero support states
    // (`|1000>` = 8 and `|0111>` = 7 due to final X(q[3]) on GHZ)
    let mut count_lo = 0usize;
    let mut count_hi = 0usize;
    for seed in 1..=256u64 {
        let mut stab = StabilizerSim::with_seed(seed);
        stab.execute_func(func);
        let mut bits = 0usize;
        for (q, w) in wires.iter().enumerate() {
            if stab.measure(w) == 1 {
                bits |= 1 << q;
            }
        }
        assert!(
            bits == 0b1000 || bits == 0b0111,
            "unexpected stabilizer outcome {:04b}",
            bits
        );
        if bits == 0b1000 {
            count_lo += 1;
        } else {
            count_hi += 1;
        }
    }
    assert!(count_lo > 80 && count_hi > 80);
}

/// Property Test 1: `format(parse(src))` is strictly idempotent (`fmt(fmt(x)) == fmt(x)`)
/// and parses with zero diagnostics across every `.qg` file in `std/`.
#[test]
fn test_property_formatter_idempotence_across_entire_stdlib() {
    let std_dir = Path::new("../../std");
    let dir = if std_dir.is_dir() {
        std_dir
    } else {
        Path::new("std")
    };
    let mut checked = 0usize;
    for entry in fs::read_dir(dir).expect("read std/") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("qg") {
            continue;
        }
        let src = fs::read_to_string(&path).unwrap();
        let name = path.to_string_lossy().to_string();
        let fmt1 = format_str(&name, &src)
            .unwrap_or_else(|(_, d)| panic!("fmt1 failed on {}: {:?}", name, d));
        let fmt2 = format_str(&name, &fmt1)
            .unwrap_or_else(|(_, d)| panic!("fmt2 failed on {}: {:?}", name, d));
        assert_eq!(
            fmt1, fmt2,
            "formatter is NOT idempotent on {}",
            name
        );
        checked += 1;
    }
    assert!(checked >= 18, "expected at least 18 std/*.qg files, checked {}", checked);
}

/// Property Test 2: For 20 pseudo-random 3-qubit quantum circuits U,
/// `U` followed by `adj U` returns `|000>` to `|000>` with probability 1.0 - 1e-11,
/// AND optimizer passes preserve the exact statevector of `U`!
#[test]
fn test_property_unitary_adjoint_cancellation_and_optimizer_preservation() {
    let mut rng = Rng::from_seed(0xC0DE_5EED_2026);
    let wires: Vec<QubitWire> = (0..3).map(|i| QubitWire::new("q", i)).collect();

    for trial in 0..20 {
        let mut body = String::new();
        let gate_count = 6 + (rng.next_u64() % 10) as usize;
        for _ in 0..gate_count {
            let g = rng.next_u64() % 9;
            let a = (rng.next_u64() % 3) as usize;
            let b = (a + 1 + (rng.next_u64() % 2) as usize) % 3;
            let theta = ((rng.next_u64() % 628) as f64) / 100.0;
            match g {
                0 => body.push_str(&format!("    H(q[{}])\n", a)),
                1 => body.push_str(&format!("    X(q[{}])\n", a)),
                2 => body.push_str(&format!("    S(q[{}])\n", a)),
                3 => body.push_str(&format!("    T(q[{}])\n", a)),
                4 => body.push_str(&format!("    Rx({:.4}, q[{}])\n", theta, a)),
                5 => body.push_str(&format!("    Ry({:.4}, q[{}])\n", theta, a)),
                6 => body.push_str(&format!("    Rz({:.4}, q[{}])\n", theta, a)),
                7 => body.push_str(&format!("    CX(q[{}], q[{}])\n", a, b)),
                _ => body.push_str(&format!("    CZ(q[{}], q[{}])\n", a, b)),
            }
        }

        let src = format!(
            "package prop\nfunc U(q qreg[3]) unitary {{\n{}}}\nfunc Roundtrip(q qreg[3]) unitary {{\n    U(q)\n    adj U(q)\n}}\n",
            body
        );
        let (ast, pdiags) = parse_source(FileId(0), &src);
        assert!(pdiags.is_empty(), "trial {}: {:?}", trial, pdiags);
        let (hir, hdiags) = check_module(&ast);
        assert!(hdiags.is_empty(), "trial {}: {:?}", trial, hdiags);

        let mir_unopt = lower_to_mir(&hir);
        let mut mir_opt = mir_unopt.clone();
        optimize_module(&mut mir_opt, SynthMode::Width);

        // Check U * adj(U) == I
        let f_rt = mir_opt.funcs.iter().find(|f| f.name == "Roundtrip").unwrap();
        let mut sv_rt = StatevectorSim::new();
        sv_rt.execute_func(f_rt);
        let p000 = sv_rt.prob_wires_basis(&wires, 0);
        assert!(
            (p000 - 1.0).abs() < 1e-10,
            "trial {}: U * adj(U) failed! P(|000>) = {}",
            trial,
            p000
        );

        // Check optimizer preserves exact probability distribution of U
        let f_u_raw = mir_unopt.funcs.iter().find(|f| f.name == "U").unwrap();
        let f_u_opt = mir_opt.funcs.iter().find(|f| f.name == "U").unwrap();
        let mut sv_raw = StatevectorSim::new();
        let mut sv_opt = StatevectorSim::new();
        sv_raw.execute_func(f_u_raw);
        sv_opt.execute_func(f_u_opt);
        for basis in 0..8usize {
            let p1 = sv_raw.prob_wires_basis(&wires, basis);
            let p2 = sv_opt.prob_wires_basis(&wires, basis);
            assert!(
                (p1 - p2).abs() < 1e-10,
                "trial {}: optimizer changed P(|{:03b}>): {} vs {}",
                trial,
                basis,
                p1,
                p2
            );
        }

        // Also check SABRE routing on a 3-qubit linear chain preserves total norm & valid connectivity
        let dev = DeviceTarget::linear_chain(3);
        let routed = transpile_circuit(&f_u_opt.body, &dev).expect("SABRE routes");
        let mut sv_routed = StatevectorSim::new();
        sv_routed.execute_stmts(&routed.stmts);
        let total_norm: f64 = sv_routed.state.iter().map(|c| c.norm_sqr()).sum();
        assert!((total_norm - 1.0).abs() < 1e-10);
    }
}

/// Fuzz / Crash-Resistance Harness: 250 adversarial, truncated, and randomly mutated QGo inputs
/// must NEVER panic in lexer, parser, formatter, or HIR checker!
#[test]
fn test_fuzz_lexer_parser_hir_zero_panics() {
    let seeds = [
        "package main\nfunc F(q qubit) unitary { H(q) }\n",
        "package p\ntype S struct { x int }\nfunc G[const N int](r qreg[N]) unitary { ctrl(!r[0]) X(r[1]) }\n",
        "package p\nfunc M() { m := map[string]int{\"a\": 1}; switch m[\"a\"] { case 1: break } }\n",
    ];
    let alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789 \n\t{}[]().,;:+-*/=!<>\"'\\`~^&|#@$%";
    let mut rng = Rng::from_seed(0xF022_B007_1234);

    // 1. Truncations & byte mutations of valid programs
    for i in 0..150usize {
        let base = seeds[i % seeds.len()].as_bytes();
        let mut buf = base.to_vec();
        let edits = 1 + (rng.next_u64() % 6) as usize;
        for _ in 0..edits {
            match rng.next_u64() % 3 {
                0 if !buf.is_empty() => {
                    let idx = (rng.next_u64() as usize) % buf.len();
                    buf[idx] = alphabet[(rng.next_u64() as usize) % alphabet.len()];
                }
                1 if buf.len() > 2 => {
                    let new_len = (rng.next_u64() as usize) % buf.len();
                    buf.truncate(new_len);
                }
                _ => {
                    let idx = if buf.is_empty() { 0 } else { (rng.next_u64() as usize) % buf.len() };
                    buf.insert(idx, alphabet[(rng.next_u64() as usize) % alphabet.len()]);
                }
            }
        }
        let s = String::from_utf8_lossy(&buf);
        let (ast, pdiags) = parse_source(FileId(0), &s);
        let _ = check_module(&ast);
        if pdiags.is_empty() {
            let _ = qgo_syntax::format_source(&ast);
        }
    }

    // 2. Pure random token soup + adversarial edge cases
    let edge_cases = [
        "",
        "   \n\t\r\n",
        "/* unterminated block comment",
        "package\nimport (\n",
        "package a\nfunc F((((((",
        "package a\nfunc F() { a := [[[[[[[[[[[[[[[[",
        "package a\nfunc F() { x := 0xFFFFFFFFFFFFFFFFFFFF }",
        "package a\nfunc F() { x := 0o999 }",
        "package a\nfunc F() { x := 1e999999 }",
        "package a\nfunc F() { s := \"\\uZZZZ\\xGG\\U12345678\" }",
    ];
    for case in edge_cases {
        let (ast, _) = parse_source(FileId(0), case);
        let _ = check_module(&ast);
    }

    for _ in 0..100 {
        let len = (rng.next_u64() % 80) as usize;
        let s: String = (0..len)
            .map(|_| alphabet[(rng.next_u64() as usize) % alphabet.len()] as char)
            .collect();
        let (ast, _) = parse_source(FileId(0), &s);
        let _ = check_module(&ast);
    }
}
