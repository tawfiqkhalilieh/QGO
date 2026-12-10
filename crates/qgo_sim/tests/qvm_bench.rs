//! Reproducible QVM & StatevectorSim Benchmark Suite.
//! Run with:
//!   cargo test --release -p qgo_sim --test qvm_bench -- --ignored --nocapture

use std::time::Instant;
use qgo_mir::{MirFunc, MirGateKind, MirParam, MirStmt, QubitWire};
use qgo_opt::SynthMode;
use qgo_sim::{QGoVM, StatevectorSim, VmVal};
use qgo_span::FileId;
use qgo_syntax::{parse_source, PurityMod};

fn run_qgo_program(src: &str) -> (VmVal, std::time::Duration) {
    let (ast, diags) = parse_source(FileId(0), src);
    assert!(diags.is_empty(), "parse errors: {:?}", diags);
    let mut vm = QGoVM::new(&ast, SynthMode::Width);
    let t0 = Instant::now();
    let res = vm.run_main().expect("QGoVM run_main failed");
    let elapsed = t0.elapsed();
    (res, elapsed)
}

#[test]
#[ignore]
fn bench_all_qvm_workloads() {
    println!("\n================ QVM PERFORMANCE BENCHMARK SUITE ================");

    // -------------------------------------------------------------------------
    // Bench 1: Classical Tight Integer Loop & Function Calls (300,000 iters)
    // -------------------------------------------------------------------------
    let loop_src = r#"
package main

func step(acc int, i int) int {
    return (acc * 3 + i) % 1000000007
}

func main() int {
    acc := 1
    for i := 0; i < 300000; i = i + 1 {
        acc = (acc + i * 7) % 1000000007
        if i % 10 == 0 {
            acc = step(acc, i)
        }
    }
    return acc
}
"#;
    let (v1, d1) = run_qgo_program(loop_src);
    println!("[Bench 1] Classical 300k loop + calls     : {:>9.2} ms  (result={:?})", d1.as_secs_f64() * 1000.0, v1);

    // -------------------------------------------------------------------------
    // Bench 2: String Scanning + Slice Append + Structs (Self-Host Proxy)
    // -------------------------------------------------------------------------
    let str_src = r#"
package main

type Tok struct {
    Kind int
    Pos  int
}

func build_src(reps int) string {
    chunk := "func qft(q qreg[4]) { H(q[0]); CX(q[0], q[1]); Rz(q[2], 0.5); }\n"
    out := ""
    for i := 0; i < reps; i = i + 1 {
        out = out + chunk
    }
    return out
}

func scan_tokens(src string) int {
    n := len(src)
    toks := []Tok{}
    i := 0
    for i < n {
        b := byte_at(src, i)
        if b == 40 || b == 41 || b == 123 || b == 125 || b == 59 {
            toks = append(toks, Tok{Kind: b, Pos: i})
        }
        i = i + 1
    }
    sum := 0
    for j := 0; j < len(toks); j = j + 1 {
        t := toks[j]
        sum = sum + t.Kind + t.Pos
    }
    return sum
}

func main() int {
    src := build_src(400)
    return scan_tokens(src)
}
"#;
    let (v2, d2) = run_qgo_program(str_src);
    println!("[Bench 2] 25KB String scan + slice/struct : {:>9.2} ms  (result={:?})", d2.as_secs_f64() * 1000.0, v2);

    // -------------------------------------------------------------------------
    // Bench 3: Hybrid QGoVM Gate Dispatch (16-qubit QFT + 1Q chains)
    // -------------------------------------------------------------------------
    let qvm_circuit_src = r#"
package main

func main(q qreg[16]) float {
    n := 16
    X(q[0])
    for i := 0; i < n; i = i + 1 {
        H(q[i])
        angle := 3.141592653589793 / 2.0
        for j := i + 1; j < n; j = j + 1 {
            ctrl(q[j]) Phase(angle, q[i])
            angle = angle / 2.0
        }
    }
    for k := 0; k < n / 2; k = k + 1 {
        SWAP(q[k], q[n - 1 - k])
    }
    for i := 0; i < n; i = i + 1 {
        H(q[i])
        T(q[i])
        H(q[i])
        S(q[i])
        Rz(0.37, q[i])
    }
    return prob_zero(q[0])
}
"#;
    let (v3, d3) = run_qgo_program(qvm_circuit_src);
    println!("[Bench 3] QGoVM 16q QFT + 1Q chains       : {:>9.2} ms  (result={:?})", d3.as_secs_f64() * 1000.0, v3);

    // -------------------------------------------------------------------------
    // Bench 4: Raw StatevectorSim 18-qubit Deep Circuit (Specialized + Fusion)
    // -------------------------------------------------------------------------
    let nq = 18usize;
    let mut body = Vec::new();
    // GHZ ladder
    body.push(MirStmt::Gate {
        kind: MirGateKind::H,
        controls: vec![],
        targets: vec![QubitWire::new("q", 0)],
    });
    for i in 0..(nq - 1) {
        body.push(MirStmt::Gate {
            kind: MirGateKind::X,
            controls: vec![QubitWire::new("q", i)],
            targets: vec![QubitWire::new("q", i + 1)],
        });
    }
    // Deep consecutive 1Q chains (5 gates per qubit -> ideal for 1Q fusion)
    for _layer in 0..3 {
        for i in 0..nq {
            let w = QubitWire::new("q", i);
            for g in [
                MirGateKind::H,
                MirGateKind::T,
                MirGateKind::H,
                MirGateKind::S,
                MirGateKind::Rz(0.25 * (i as f64 + 1.0)),
            ] {
                body.push(MirStmt::Gate {
                    kind: g,
                    controls: vec![],
                    targets: vec![w.clone()],
                });
            }
        }
        // Entangling layer + diagonal CZ + SWAP
        for i in (0..(nq - 1)).step_by(2) {
            body.push(MirStmt::Gate {
                kind: MirGateKind::Z,
                controls: vec![QubitWire::new("q", i)],
                targets: vec![QubitWire::new("q", i + 1)],
            });
        }
        for i in 0..(nq - 2) {
            body.push(MirStmt::Gate {
                kind: MirGateKind::X,
                controls: vec![QubitWire::new("q", i), QubitWire::new("q", i + 1)],
                targets: vec![QubitWire::new("q", i + 2)],
            });
        }
        body.push(MirStmt::Gate {
            kind: MirGateKind::Swap,
            controls: vec![],
            targets: vec![QubitWire::new("q", 0), QubitWire::new("q", nq - 1)],
        });
    }
    let mir_18q = MirFunc {
        name: "bench_18q".to_string(),
        params: vec![MirParam {
            name: "q".to_string(),
            width: nq,
            is_quantum: true,
        }],
        purity: PurityMod::Unitary,
        body,
    };
    let t4 = Instant::now();
    let mut sim4 = StatevectorSim::new();
    sim4.execute_func(&mir_18q);
    let p0 = sim4.prob_zero(&QubitWire::new("q", 0));
    let d4 = t4.elapsed();
    println!("[Bench 4] StatevectorSim 18q deep circuit : {:>9.2} ms  (p0={:.6})", d4.as_secs_f64() * 1000.0, p0);

    // -------------------------------------------------------------------------
    // Bench 5: Multi-Shot Sampling (12-qubit QFT x 2,048 shots)
    // -------------------------------------------------------------------------
    let nq5 = 12usize;
    let mut body5 = Vec::new();
    for i in 0..nq5 {
        body5.push(MirStmt::Gate {
            kind: MirGateKind::H,
            controls: vec![],
            targets: vec![QubitWire::new("q", i)],
        });
        for j in (i + 1)..nq5 {
            let theta = std::f64::consts::PI / (1u64 << (j - i)) as f64;
            body5.push(MirStmt::Gate {
                kind: MirGateKind::Phase(theta),
                controls: vec![QubitWire::new("q", j)],
                targets: vec![QubitWire::new("q", i)],
            });
        }
    }
    let mir_12q = MirFunc {
        name: "bench_qft12".to_string(),
        params: vec![MirParam {
            name: "q".to_string(),
            width: nq5,
            is_quantum: true,
        }],
        purity: PurityMod::Unitary,
        body: body5,
    };
    let t5 = Instant::now();
    let counts = StatevectorSim::sample_shots(&mir_12q, 2048, 42);
    let d5 = t5.elapsed();
    println!(
        "[Bench 5] sample_shots 12q QFT x 2048     : {:>9.2} ms  (unique_outcomes={})",
        d5.as_secs_f64() * 1000.0,
        counts.len()
    );
    println!("=================================================================\n");
}

#[test]
#[ignore]
fn bench_qvm_qft16() {
    let qvm_circuit_src = r#"
package main

func main(q qreg[16]) float {
    n := 16
    X(q[0])
    for i := 0; i < n; i = i + 1 {
        H(q[i])
        angle := 3.141592653589793 / 2.0
        for j := i + 1; j < n; j = j + 1 {
            ctrl(q[j]) Phase(angle, q[i])
            angle = angle / 2.0
        }
    }
    for k := 0; k < n / 2; k = k + 1 {
        SWAP(q[k], q[n - 1 - k])
    }
    for i := 0; i < n; i = i + 1 {
        H(q[i])
        T(q[i])
        H(q[i])
        S(q[i])
        Rz(0.37, q[i])
    }
    return prob_zero(q[0])
}
"#;
    let (v3, d3) = run_qgo_program(qvm_circuit_src);
    println!("[Bench 3] QGoVM 16q QFT + 1Q chains       : {:>9.2} ms  (result={:?})", d3.as_secs_f64() * 1000.0, v3);
}
