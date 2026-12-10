//! End-to-End Verification Suite for QGo Networking & HTTPS (`std/net` & `std/http`):
//! 1. Compile-time quantum purity enforcement (`http.Get` rejected in `unitary` & `qfree`)
//! 2. `QGoVM` `std/net` TCP socket client/server roundtrip
//! 3. `QGoVM` `std/http` HTTP/1.1 quantum Bell-state server + client (`Get` & `Post`)
//! 4. `QGoVM` `std/http` real OpenSSL TLS 1.2/1.3 HTTPS server + client (`ListenTLS` + `GetInsecure`)
//! 5. Standalone Native AOT binary (`rustc`, zero external crates) executing `std/http` client & server

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::Command;
use std::thread;
use qgo_driver::{build_native_executable, compile_str, run_main_vm, TargetBackend};
use qgo_opt::SynthMode;

#[test]
fn test_networking_forbidden_in_unitary_and_qfree_quantum_functions() {
    let unitary_src = r#"package main
import "std/http"
func BadUnitary(q qubit) unitary {
    _ := http.Get("https://example.com")
    H(q)
}
"#;
    let err_u = compile_str("bad_u.qg", unitary_src, TargetBackend::OpenQasm3, SynthMode::Width)
        .err()
        .expect("http.Get must be rejected inside unitary function");
    assert!(
        err_u.1.iter().any(|d| d.code == "E0303"),
        "expected E0303, got {:?}",
        err_u.1
    );

    let qfree_src = r#"package main
import "std/net"
func BadQFree(q qubit) qfree {
    _ := net.Dial("127.0.0.1:80")
    X(q)
}
"#;
    let err_q = compile_str("bad_q.qg", qfree_src, TargetBackend::OpenQasm3, SynthMode::Width)
        .err()
        .expect("net.Dial must be rejected inside qfree function");
    assert!(
        err_q.1.iter().any(|d| d.code == "E0301"),
        "expected E0301, got {:?}",
        err_q.1
    );
}

#[test]
fn test_qgovm_std_net_tcp_and_std_http_quantum_server_client() {
    // Spawn a real QGo HTTP/1.1 quantum Bell-state server on a background thread using `QGoVM`
    let server_src = r#"package main
import (
    "std/net"
    "std/http"
)

func Bell(a qubit, b qubit) unitary {
    H(a)
    CX(a, b)
}

func QuantumHandler(req http.Request) http.Response {
    if req.Method == "POST" && req.Path == "/echo" {
        return http.JSONResponse(200, format("{\"echo\":\"", req.Body, "\"}"))
    }
    if req.Path == "/bell" {
        a := qalloc()
        b := qalloc()
        Bell(a, b)
        m0 := measure(a)
        m1 := measure(b)
        return http.JSONResponse(200, format("{\"eq\":", int_to_str(m0 == m1), "}"))
    }
    return http.NewResponse(404, "not found")
}

func main() {
    a := args()
    addrFile := a[0]
    ln := net.Listen("127.0.0.1:0")
    write_file(addrFile, ln.LocalAddr())
    http.ServeOne(ln, QuantumHandler)
    http.ServeOne(ln, QuantumHandler)
    ln.Close()
}
"#;
    let srv_out = compile_str("srv.qg", server_src, TargetBackend::OpenQasm3, SynthMode::Width)
        .unwrap_or_else(|(sm, ds)| {
            panic!(
                "server compile failed:\n{}",
                ds.iter().map(|d| d.render(&sm)).collect::<Vec<_>>().join("\n")
            )
        });

    let tmp = std::env::temp_dir().join("qgo_http_vm_test_addr.txt");
    let _ = std::fs::remove_file(&tmp);
    let addr_file = tmp.to_string_lossy().to_string();
    let srv_ast = srv_out.ast.clone();
    let addr_file_clone = addr_file.clone();

    let srv_thread = thread::spawn(move || {
        run_main_vm(&srv_ast, SynthMode::Width, vec![addr_file_clone])
            .expect("QGoVM HTTP server failed");
    });

    // Wait briefly until server writes its ephemeral bound port
    let mut bound_addr = String::new();
    for _ in 0..100 {
        if let Ok(s) = std::fs::read_to_string(&tmp) {
            if !s.trim().is_empty() {
                bound_addr = s.trim().to_string();
                break;
            }
        }
        thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(!bound_addr.is_empty(), "server did not write bound address");

    // Client written in QGo calling `http.Get` and `http.Post`!
    let client_src = r#"package main
import "std/http"

func main() {
    a := args()
    base := a[0]
    r1 := http.Get(format("http://", base, "/bell"))
    r2 := http.Post(format("http://", base, "/echo"), "text/plain", "hello-quantum")
    println(r1.StatusCode, r1.Body, r2.StatusCode, r2.Body)
}
"#;
    let cli_out = compile_str("cli.qg", client_src, TargetBackend::OpenQasm3, SynthMode::Width)
        .unwrap_or_else(|(sm, ds)| {
            panic!(
                "client compile failed:\n{}",
                ds.iter().map(|d| d.render(&sm)).collect::<Vec<_>>().join("\n")
            )
        });
    let stdout = run_main_vm(&cli_out.ast, SynthMode::Width, vec![bound_addr])
        .expect("QGoVM HTTP client failed")
        .unwrap_or_default();

    srv_thread.join().unwrap();
    let _ = std::fs::remove_file(&tmp);

    assert!(
        stdout.contains("200") && stdout.contains("{\"eq\":1}") && stdout.contains("{\"echo\":\"hello-quantum\"}"),
        "unexpected HTTP client output: {}",
        stdout
    );
}

#[cfg(unix)]
#[test]
fn test_qgovm_https_tls_server_and_client_end_to_end() {
    let tmp_dir = std::env::temp_dir().join("qgo_https_e2e_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let cert = tmp_dir.join("cert.pem");
    let key = tmp_dir.join("key.pem");
    let addr_file = tmp_dir.join("addr.txt");

    let status = Command::new("openssl")
        .args([
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            key.to_str().unwrap(),
            "-out",
            cert.to_str().unwrap(),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
        ])
        .output();
    if status.map(|o| !o.status.success()).unwrap_or(true) {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return;
    }

    let srv_src = r#"package main
import (
    "std/net"
    "std/http"
)

func SecureHandler(req http.Request) http.Response {
    return http.JSONResponse(200, format("{\"secure_path\":\"", req.Path, "\"}"))
}

func main() {
    a := args()
    ln := net.ListenTLS("127.0.0.1:0", a[1], a[2])
    assert(ln.Handle > 0, ln.Error)
    write_file(a[0], ln.LocalAddr())
    http.ServeOne(ln, SecureHandler)
    ln.Close()
}
"#;
    let srv_out = compile_str("tls_srv.qg", srv_src, TargetBackend::OpenQasm3, SynthMode::Width)
        .expect("TLS server compiles");
    let srv_ast = srv_out.ast.clone();
    let srv_args = vec![
        addr_file.to_string_lossy().to_string(),
        cert.to_string_lossy().to_string(),
        key.to_string_lossy().to_string(),
    ];

    let srv_thread = thread::spawn(move || {
        run_main_vm(&srv_ast, SynthMode::Width, srv_args).expect("QGoVM TLS server failed");
    });

    let mut bound = String::new();
    for _ in 0..100 {
        if let Ok(s) = std::fs::read_to_string(&addr_file) {
            if !s.trim().is_empty() {
                bound = s.trim().to_string();
                break;
            }
        }
        thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(!bound.is_empty(), "TLS server did not bind");

    let cli_src = r#"package main
import "std/http"

func main() {
    a := args()
    resp := http.GetInsecure(format("https://", a[0], "/quantum-tls"))
    println(resp.StatusCode, resp.Body, resp.Error)
}
"#;
    let cli_out = compile_str("tls_cli.qg", cli_src, TargetBackend::OpenQasm3, SynthMode::Width)
        .expect("TLS client compiles");
    let stdout = run_main_vm(&cli_out.ast, SynthMode::Width, vec![bound])
        .expect("QGoVM TLS client failed")
        .unwrap_or_default();

    srv_thread.join().unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        stdout.contains("200") && stdout.contains("{\"secure_path\":\"/quantum-tls\"}"),
        "unexpected HTTPS client output: {}",
        stdout
    );
}

#[test]
fn test_native_aot_binary_executes_std_http_client_and_server_callback() {
    // Stand up a tiny Rust TCP HTTP/1.1 endpoint for the standalone AOT binary to query
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let srv = thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            let mut buf = [0u8; 2048];
            let _ = s.read(&mut buf);
            let _ = s.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 10\r\nConnection: close\r\n\r\naot-net-ok",
            );
        }
    });

    let aot_src = r#"package main
import "std/http"

func LocalHandler(req http.Request) http.Response {
    return http.NewResponse(200, format("handled:", req.Path))
}

func main() {
    a := args()
    // Verify compiling a typed fn(Request)->Response server callback AND executing live HTTP GET!
    req := http.ParseRequest("GET /aot-route HTTP/1.1\r\nHost: localhost\r\n\r\n")
    hresp := LocalHandler(req)
    resp := http.Get(format("http://", a[0], "/ping"))
    println(resp.StatusCode, resp.Body, hresp.Body)
}
"#;
    let bin_path = std::env::temp_dir().join("qgo_aot_http_test_bin");
    let _ = std::fs::remove_file(&bin_path);
    build_native_executable("aot_http.qg", aot_src, SynthMode::Width, &bin_path)
        .expect("AOT build with std/http must succeed with zero external crates");

    let run = Command::new(&bin_path)
        .arg(&addr)
        .output()
        .expect("execute AOT binary");
    srv.join().unwrap();
    let _ = std::fs::remove_file(&bin_path);

    assert!(
        run.status.success(),
        "AOT binary failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let out = String::from_utf8_lossy(&run.stdout);
    assert!(
        out.contains("200") && out.contains("aot-net-ok") && out.contains("handled:/aot-route"),
        "unexpected AOT stdout: {}",
        out
    );
}
