//! Track 3 Verification:
//! 1. Live mock REST servers verifying `IonQProvider`, `IbmQuantumProvider`, and `AzureQuantumProvider`
//! 2. Exact equivalence between Parameter-Shift Rule, Fast Adjoint Differentiation, and Finite Differences
//! 3. Full VQE convergence on a 2-qubit Ising Hamiltonian ($H = -Z_0 Z_1 - 0.5 X_0 - 0.5 X_1$)
//! 4. Pure-QGo `std/q_opt.qg` parameter-shift optimization running on `QGoVM`

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use qgo_driver::{
    compile_str, run_main_vm, AzureQuantumProvider, IbmQuantumProvider, IonQProvider, JobSpec,
    QpuProvider, TargetBackend,
};
use qgo_opt::SynthMode;
use qgo_sim::autodiff::{AdamOptimizer, Hamiltonian, ParamCircuit, ParamOp};

fn spawn_mock_qpu_server(expected_path: &'static str, expected_auth: &'static str, resp_json: &'static str) -> (String, thread::JoinHandle<()>) {
    let ln = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = ln.local_addr().unwrap().to_string();
    let handle = thread::spawn(move || {
        let (mut s, _) = ln.accept().unwrap();
        let mut buf = [0u8; 8192];
        let n = s.read(&mut buf).unwrap_or(0);
        let req = String::from_utf8_lossy(&buf[..n]);
        assert!(
            req.contains(expected_path),
            "mock QPU expected path `{}` in request:\n{}",
            expected_path,
            req
        );
        assert!(
            req.contains(expected_auth),
            "mock QPU expected auth `{}` in request:\n{}",
            expected_auth,
            req
        );
        let wire = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            resp_json.len(),
            resp_json
        );
        let _ = s.write_all(wire.as_bytes());
    });
    (format!("http://{}", addr), handle)
}

#[test]
fn test_cloud_qpu_rest_providers_ionq_ibm_and_azure() {
    let src = r#"package demo
func Bell(a qubit, b qubit) unitary {
    H(a)
    CX(a, b)
}
"#;
    let out = compile_str("bell.qg", src, TargetBackend::OpenQasm3, SynthMode::Width).unwrap();
    let spec = JobSpec {
        entry_func: Some("Bell".into()),
        shots: 1000,
        ..JobSpec::default()
    };

    // 1. IonQ REST provider
    let (ionq_url, h1) = spawn_mock_qpu_server(
        "POST /v0.3/jobs HTTP/1.1",
        "Authorization: apiKey test-ionq-key",
        r#"{"id":"ionq-1","status":"completed","histogram":{"00":0.5,"11":0.5}}"#,
    );
    let ionq = IonQProvider {
        api_key: "test-ionq-key".into(),
        target: "simulator".into(),
        base_url: ionq_url,
        insecure_tls: true,
    };
    let r1 = ionq.submit(&out.mir, &spec).expect("IonQ submit");
    h1.join().unwrap();
    assert_eq!(r1.counts.get("00"), Some(&500));
    assert_eq!(r1.counts.get("11"), Some(&500));

    // 2. IBM Quantum REST provider (OpenQASM 3.0)
    let (ibm_url, h2) = spawn_mock_qpu_server(
        "POST /v1/jobs HTTP/1.1",
        "Authorization: Bearer test-ibm-tok",
        r#"{"id":"ibm-1","counts":{"00":490,"11":510}}"#,
    );
    let ibm = IbmQuantumProvider {
        token: "test-ibm-tok".into(),
        backend: "ibm_brisbane".into(),
        base_url: ibm_url,
        insecure_tls: true,
    };
    let r2 = ibm.submit(&out.mir, &spec).expect("IBM submit");
    h2.join().unwrap();
    assert_eq!(r2.counts.get("00"), Some(&490));
    assert_eq!(r2.counts.get("11"), Some(&510));
    assert!(r2.exported_payload.unwrap().contains("OPENQASM 3.0;"));

    // 3. Azure Quantum REST provider (QIR Base Profile)
    let (az_url, h3) = spawn_mock_qpu_server(
        "POST /jobs HTTP/1.1",
        "Authorization: Bearer test-az-tok",
        r#"{"id":"az-1","counts":{"00":505,"11":495}}"#,
    );
    let az = AzureQuantumProvider {
        token: "test-az-tok".into(),
        target: "quantinuum.sim.h1-1e".into(),
        base_url: az_url,
        insecure_tls: true,
    };
    let r3 = az.submit(&out.mir, &spec).expect("Azure submit");
    h3.join().unwrap();
    assert_eq!(r3.counts.get("00"), Some(&505));
    assert!(r3.exported_payload.unwrap().contains("base_profile"));
}

#[test]
fn test_adjoint_and_parameter_shift_autodiff_and_vqe_convergence() {
    // 2-qubit hardware-efficient ansatz with 4 variational parameters
    let mut circ = ParamCircuit::new(2, 4);
    circ.push(ParamOp::Ry { param: 0, qubit: 0 });
    circ.push(ParamOp::Ry { param: 1, qubit: 1 });
    circ.push(ParamOp::CX(0, 1));
    circ.push(ParamOp::Rz { param: 2, qubit: 0 });
    circ.push(ParamOp::Rx { param: 3, qubit: 1 });

    // Transverse-field Ising Hamiltonian: H = -Z0 Z1 - 0.5 X0 - 0.5 X1
    // Exact ground-state eigenvalue is -sqrt(2) ≈ -1.41421356237
    let ham = Hamiltonian::new(vec![(-1.0, "ZZ"), (-0.5, "XI"), (-0.5, "IX")]);

    let probe = [0.3, -0.7, 0.5, 1.1];
    let g_ps = circ.parameter_shift_grad(&ham, &probe);
    let g_adj = circ.adjoint_grad(&ham, &probe);

    // Finite-difference check
    let eps = 1e-6;
    for k in 0..4 {
        let mut p1 = probe;
        let mut p2 = probe;
        p1[k] += eps;
        p2[k] -= eps;
        let g_fd = (circ.expectation(&ham, &p1) - circ.expectation(&ham, &p2)) / (2.0 * eps);
        assert!(
            (g_ps[k] - g_fd).abs() < 1e-6,
            "param-shift mismatch at {}: {} vs {}",
            k,
            g_ps[k],
            g_fd
        );
        assert!(
            (g_adj[k] - g_ps[k]).abs() < 1e-10,
            "adjoint vs param-shift mismatch at {}: {} vs {}",
            k,
            g_adj[k],
            g_ps[k]
        );
    }

    // Run VQE with Adam + Fast Adjoint Differentiation to converge to exact ground state -sqrt(2)!
    let mut params = vec![0.2, 0.4, 0.1, -0.3];
    let mut opt = AdamOptimizer::new(4, 0.1);
    for _ in 0..120 {
        let g = circ.adjoint_grad(&ham, &params);
        opt.step(&mut params, &g);
    }
    let final_e = circ.expectation(&ham, &params);
    let exact_gs = -std::f64::consts::SQRT_2;
    assert!(
        (final_e - exact_gs).abs() < 1e-3,
        "VQE failed to converge to exact ground state {}: got {}",
        exact_gs,
        final_e
    );

    // Also verify pure-QGo `std/q_opt.qg` parameter-shift minimization of <Z> = cos(theta) -> -1 at pi!
    let qgo_vqe = r#"package main
import "std/q_opt"

func EnergyZ(theta float64) float64 {
    return cos(theta)
}

func main() {
    best := qopt.Optimize1D(EnergyZ, 0.5, 0.3, 40)
    e := EnergyZ(best)
    assert(e < -0.999, "expected energy near -1.0")
    println("QOPT_OK")
}
"#;
    let out = compile_str("qopt_vqe.qg", qgo_vqe, TargetBackend::OpenQasm3, SynthMode::Width)
        .expect("std/q_opt compiles");
    let stdout = run_main_vm(&out.ast, SynthMode::Width, vec![])
        .expect("std/q_opt vm runs")
        .unwrap_or_default();
    assert!(stdout.contains("QOPT_OK"), "got: {}", stdout);
}
