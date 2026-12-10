//! Comprehensive correctness, equivalence, and regression tests for QVM performance optimizations:
//! - Compact 24-byte `VmVal` layout guard
//! - Differential Bytecode VM vs AST Interpreter equivalence
//! - Specialized Statevector kernels + 1Q Gate Fusion + Persistent ThreadPool vs naive reference matmul
//! - Single-pass CDF `sample_shots` Born-rule statistical accuracy & mid-circuit fallback
//! - Auto-Stabilizer 100-qubit Clifford fast-path & transparent non-Clifford promotion

use qgo_mir::{MirFunc, MirGateKind, MirParam, MirStmt, QubitWire};
use qgo_opt::SynthMode;
use qgo_sim::{gate_matrix_2x2, Complex, QGoVM, Rng, StatevectorSim, VmVal};
use qgo_span::FileId;
use qgo_syntax::{parse_source, PurityMod};

#[test]
fn test_vmval_compact_size_guard() {
    let sz = std::mem::size_of::<VmVal>();
    assert!(
        sz <= 24,
        "VmVal enum regressed in size: expected <= 24 bytes, got {} bytes",
        sz
    );
}

#[test]
fn test_bytecode_vs_ast_differential_equivalence() {
    let src = r#"
package main

type Pair struct {
    A int
    B string
}

func fib(n int) int {
    if n <= 1 {
        return n
    }
    return fib(n - 1) + fib(n - 2)
}

func main(q qreg[6]) float {
    // 1. Tight integer loop, recursion, bitwise, modulo
    acc := fib(12)
    for i := 0; i < 200; i = i + 1 {
        if i % 3 == 0 && i > 5 {
            acc = acc + (i ^ 7)
        } else if i % 5 == 0 || i == 1 {
            acc = acc + i * 2
        }
    }

    // 2. CoW string concat, slice append, struct indexing & field mutation
    s := "qgo"
    items := []Pair{}
    for k := 0; k < 25; k = k + 1 {
        s = s + "_x"
        items = append(items, Pair{A: k * 3, B: s})
    }
    p := items[10]
    p.A = p.A + byte_at(p.B, 0) + len(s)
    items[10] = p

    // 3. Hybrid quantum gates + ctrl + 1Q fusion chains
    X(q[0])
    for i := 0; i < 6; i = i + 1 {
        H(q[i])
        T(q[i])
        H(q[i])
        S(q[i])
        Sdg(q[i])
        Rz(0.25 * float64(i + 1), q[i])
        Rx(0.17, q[i])
        Ry(0.31, q[i])
    }
    for i := 0; i < 5; i = i + 1 {
        CX(q[i], q[i + 1])
        ctrl(q[i]) Phase(0.42, q[i + 1])
    }
    CZ(q[0], q[5])
    CCX(q[0], q[1], q[2])
    SWAP(q[1], q[4])

    println(acc, items[10].A, len(items[10].B))
    return prob_zero(q[2])
}
"#;
    let (ast, diags) = parse_source(FileId(0), src);
    assert!(diags.is_empty(), "parse errors: {:?}", diags);

    let mut vm_bc = QGoVM::new(&ast, SynthMode::Width).with_bytecode(true);
    let mut vm_ast = QGoVM::new(&ast, SynthMode::Width).with_bytecode(false);

    let r_bc = vm_bc.run_main().expect("bytecode run_main failed");
    let r_ast = vm_ast.run_main().expect("ast run_main failed");

    assert_eq!(vm_bc.stdout, vm_ast.stdout, "stdout mismatch between Bytecode and AST");
    assert!(
        (r_bc.as_float() - r_ast.as_float()).abs() < 1e-12,
        "return value mismatch: bc={:?}, ast={:?}",
        r_bc,
        r_ast
    );
    assert_eq!(vm_bc.sim.state.len(), vm_ast.sim.state.len());
    for (i, (a, b)) in vm_bc.sim.state.iter().zip(vm_ast.sim.state.iter()).enumerate() {
        let diff = (*a - *b).norm_sqr();
        assert!(
            diff < 1e-22,
            "state amplitude mismatch at basis {}: bc={:?}, ast={:?}",
            i,
            a,
            b
        );
    }
}

/// Simple naive single-threaded 2x2 reference matmul simulator to verify specialized kernels,
/// 1-qubit fusion, strided control skipping, and `SimThreadPool` parallelism.
fn naive_apply_gate(
    state: &mut [Complex],
    kind: &MirGateKind,
    ctrl_mask: usize,
    targets: &[usize],
) {
    let dim = state.len();
    if matches!(kind, MirGateKind::Swap) && targets.len() == 2 {
        let t0 = targets[0];
        let t1 = targets[1];
        for basis in 0..dim {
            if (basis & ctrl_mask) == ctrl_mask
                && ((basis >> t0) & 1) == 0
                && ((basis >> t1) & 1) == 1
            {
                let partner = (basis | (1 << t0)) & !(1 << t1);
                state.swap(basis, partner);
            }
        }
        return;
    }
    let t = targets[0];
    let t_bit = 1usize << t;
    let (u00, u01, u10, u11) = gate_matrix_2x2(kind);
    for i0 in 0..dim {
        if (i0 & t_bit) == 0 && (i0 & ctrl_mask) == ctrl_mask {
            let i1 = i0 | t_bit;
            let a0 = state[i0];
            let a1 = state[i1];
            state[i0] = u00 * a0 + u01 * a1;
            state[i1] = u10 * a0 + u11 * a1;
        }
    }
}

#[test]
fn test_specialized_kernels_fusion_and_thread_pool_match_naive_reference() {
    // Test both sequential (6 qubits) and parallel SimThreadPool (16 qubits, dim = 65536 >= 32768)
    for nq in [6usize, 16usize] {
        let mut rng = Rng::from_seed(0xC0FFEE_u64 + nq as u64);
        let mut ref_state = vec![Complex::ZERO; 1usize << nq];
        ref_state[0] = Complex::ONE;

        let mut body = Vec::new();
        let all_gates = [
            MirGateKind::X,
            MirGateKind::Y,
            MirGateKind::Z,
            MirGateKind::H,
            MirGateKind::S,
            MirGateKind::Sdg,
            MirGateKind::T,
            MirGateKind::Tdg,
            MirGateKind::Rx(0.73),
            MirGateKind::Ry(-1.19),
            MirGateKind::Rz(0.41),
            MirGateKind::Phase(0.95),
        ];

        // 1. Consecutive 1Q chains on every qubit (exercises 1Q fusion + identity cancellation)
        for q in 0..nq {
            let w = QubitWire::new("q", q);
            for _ in 0..4 {
                let g = all_gates[(rng.next_u64() as usize) % all_gates.len()].clone();
                naive_apply_gate(&mut ref_state, &g, 0, &[q]);
                body.push(MirStmt::Gate {
                    kind: g,
                    controls: vec![],
                    targets: vec![w.clone()],
                });
            }
            // Explicit H; H identity cancellation inside fusion buffer
            naive_apply_gate(&mut ref_state, &MirGateKind::H, 0, &[q]);
            naive_apply_gate(&mut ref_state, &MirGateKind::H, 0, &[q]);
            body.push(MirStmt::Gate {
                kind: MirGateKind::H,
                controls: vec![],
                targets: vec![w.clone()],
            });
            body.push(MirStmt::Gate {
                kind: MirGateKind::H,
                controls: vec![],
                targets: vec![w],
            });
        }

        // 2. Random controlled gates across low, mid, and top qubits (exercises both parallel paths!)
        for _ in 0..48 {
            let t = (rng.next_u64() as usize) % nq;
            let c0 = (t + 1 + ((rng.next_u64() as usize) % (nq - 1))) % nq;
            let g = all_gates[(rng.next_u64() as usize) % all_gates.len()].clone();
            let use_two_ctrls = (rng.next_u64() & 3) == 0 && nq >= 3;
            let mut ctrls = vec![QubitWire::new("q", c0)];
            let mut cm = 1usize << c0;
            if use_two_ctrls {
                let mut c1 = (c0 + 1) % nq;
                if c1 == t {
                    c1 = (c1 + 1) % nq;
                }
                ctrls.push(QubitWire::new("q", c1));
                cm |= 1usize << c1;
            }
            naive_apply_gate(&mut ref_state, &g, cm, &[t]);
            body.push(MirStmt::Gate {
                kind: g,
                controls: ctrls,
                targets: vec![QubitWire::new("q", t)],
            });
        }

        // 3. Uncontrolled and controlled SWAPs
        naive_apply_gate(&mut ref_state, &MirGateKind::Swap, 0, &[0, nq - 1]);
        body.push(MirStmt::Gate {
            kind: MirGateKind::Swap,
            controls: vec![],
            targets: vec![QubitWire::new("q", 0), QubitWire::new("q", nq - 1)],
        });
        naive_apply_gate(&mut ref_state, &MirGateKind::Swap, 1usize << 1, &[2, nq - 2]);
        body.push(MirStmt::Gate {
            kind: MirGateKind::Swap,
            controls: vec![QubitWire::new("q", 1)],
            targets: vec![QubitWire::new("q", 2), QubitWire::new("q", nq - 2)],
        });

        let func = MirFunc {
            name: format!("equiv_{}q", nq),
            params: vec![MirParam {
                name: "q".to_string(),
                width: nq,
                is_quantum: true,
            }],
            purity: PurityMod::Unitary,
            body,
        };

        let mut sim = StatevectorSim::new();
        sim.execute_func(&func);

        assert_eq!(sim.state.len(), ref_state.len());
        let mut max_err = 0.0f64;
        for (a, b) in sim.state.iter().zip(ref_state.iter()) {
            let err = (*a - *b).norm_sqr().sqrt();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 1e-12,
            "{}q specialized/fused/parallel StatevectorSim diverged from naive reference: max_err={}",
            nq,
            max_err
        );
    }
}

#[test]
fn test_single_pass_cdf_shot_sampling_accuracy() {
    // 3-qubit biased state: Ry(pi/3) on q0, H on q1, CX(q0, q2)
    let func = MirFunc {
        name: "cdf_test".to_string(),
        params: vec![MirParam {
            name: "q".to_string(),
            width: 3,
            is_quantum: true,
        }],
        purity: PurityMod::Unitary,
        body: vec![
            MirStmt::Gate {
                kind: MirGateKind::Ry(std::f64::consts::FRAC_PI_3),
                controls: vec![],
                targets: vec![QubitWire::new("q", 0)],
            },
            MirStmt::Gate {
                kind: MirGateKind::H,
                controls: vec![],
                targets: vec![QubitWire::new("q", 1)],
            },
            MirStmt::Gate {
                kind: MirGateKind::X,
                controls: vec![QubitWire::new("q", 0)],
                targets: vec![QubitWire::new("q", 2)],
            },
        ],
    };

    let mut exact = StatevectorSim::new();
    exact.execute_func(&func);

    let shots = 20_000usize;
    let counts = StatevectorSim::sample_shots(&func, shots, 12345);
    let total: usize = counts.values().sum();
    assert_eq!(total, shots);

    // Compare empirical distribution against exact statevector probabilities
    let mut tvd = 0.0f64;
    for basis in 0..8usize {
        let p_exact = exact.state[basis].norm_sqr();
        let bits: String = (0..3)
            .map(|b| if ((basis >> b) & 1) == 0 { '0' } else { '1' })
            .collect();
        let p_emp = (*counts.get(&bits).unwrap_or(&0) as f64) / (shots as f64);
        tvd += (p_exact - p_emp).abs();
    }
    tvd *= 0.5;
    assert!(
        tvd < 0.02,
        "CDF shot sampling total variation distance too large: {}",
        tvd
    );
}

#[test]
fn test_auto_stabilizer_100q_ghz_and_transparent_non_clifford_promotion() {
    // 1. Pure 100-qubit Clifford GHZ state in QGoVM (impossible in 2^100 statevector!)
    let ghz100_src = r#"
package main

func main(q qreg[100]) float {
    H(q[0])
    for i := 0; i < 99; i = i + 1 {
        CX(q[i], q[i + 1])
    }
    return prob_zero(q[0]) + prob_zero(q[99])
}
"#;
    let (ast100, diags100) = parse_source(FileId(0), ghz100_src);
    assert!(diags100.is_empty(), "parse errors: {:?}", diags100);
    let mut vm100 = QGoVM::new(&ast100, SynthMode::Width).with_auto_stabilizer(true);
    let res100 = vm100.run_main().expect("100q Clifford GHZ failed");
    assert!(vm100.stab_sim.is_some(), "pure Clifford circuit should stay in StabilizerSim");
    assert!(
        (res100.as_float() - 1.0).abs() < 1e-12,
        "expected prob_zero(q[0]) + prob_zero(q[99]) == 1.0, got {:?}",
        res100
    );

    // 2. Hybrid Clifford prefix followed by non-Clifford T + Ry -> seamless promotion to StatevectorSim!
    let hybrid_src = r#"
package main

func main(q qreg[4]) float {
    H(q[0])
    CX(q[0], q[1])
    S(q[1])
    // Non-Clifford triggers transparent promotion
    T(q[0])
    Ry(0.7, q[2])
    CX(q[2], q[3])
    H(q[0])
    return prob_zero(q[0]) + prob_zero(q[3])
}
"#;
    let (ast_h, diags_h) = parse_source(FileId(0), hybrid_src);
    assert!(diags_h.is_empty(), "parse errors: {:?}", diags_h);

    let mut vm_auto = QGoVM::new(&ast_h, SynthMode::Width).with_auto_stabilizer(true);
    let mut vm_sv = QGoVM::new(&ast_h, SynthMode::Width).with_auto_stabilizer(false);

    let r_auto = vm_auto.run_main().expect("auto promotion run failed");
    let r_sv = vm_sv.run_main().expect("sv run failed");

    assert!(
        vm_auto.stab_sim.is_none(),
        "non-Clifford circuit must promote out of StabilizerSim"
    );
    assert!(
        (r_auto.as_float() - r_sv.as_float()).abs() < 1e-12,
        "promoted statevector diverged from direct statevector: auto={:?}, sv={:?}",
        r_auto,
        r_sv
    );
}
