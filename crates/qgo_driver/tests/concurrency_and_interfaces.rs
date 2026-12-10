//! Track 1 Verification: Goroutines (`go`), Channels (`chan T`, `<-`, `select`),
//! Quantum Thread Escape (`E0405`), Structural Interfaces (`E0315`), and `panic`/`recover`.

use std::process::Command;
use qgo_driver::{build_native_executable, compile_str, run_main_vm, TargetBackend};
use qgo_opt::SynthMode;

#[test]
fn test_quantum_thread_escape_e0405_and_interface_satisfaction_e0315() {
    // 1. E0405: cannot create `chan qubit`
    let bad_chan = r#"package main
func Bad() {
    _ := make(chan qubit, 1)
}
"#;
    let err1 = compile_str("bad_chan.qg", bad_chan, TargetBackend::OpenQasm3, SynthMode::Width)
        .err()
        .expect("chan qubit must fail with E0405");
    assert!(
        err1.1.iter().any(|d| d.code == "E0405"),
        "expected E0405, got {:?}",
        err1.1
    );

    // 2. E0405: cannot pass linear qubit into `go` goroutine
    let bad_go = r#"package main
func Touch(q qubit) unitary { H(q) }
func Bad() {
    q := qalloc()
    go Touch(q)
}
"#;
    let err2 = compile_str("bad_go.qg", bad_go, TargetBackend::OpenQasm3, SynthMode::Width)
        .err()
        .expect("go Touch(q) must fail with E0405");
    assert!(
        err2.1.iter().any(|d| d.code == "E0405"),
        "expected E0405, got {:?}",
        err2.1
    );

    // 3. E0315: struct missing required interface method
    let bad_iface = r#"package main
import "std/errors"

type NotAnError struct {
    Code int
}

func PrintErr(e errors.Error) {
    println(e)
}

func main() {
    x := NotAnError{Code: 500}
    PrintErr(x)
}
"#;
    let err3 = compile_str("bad_iface.qg", bad_iface, TargetBackend::OpenQasm3, SynthMode::Width)
        .err()
        .expect("struct missing Error() must fail with E0315");
    assert!(
        err3.1.iter().any(|d| d.code == "E0315"),
        "expected E0315, got {:?}",
        err3.1
    );

    // 4. Positive interface satisfaction: errors.BasicError satisfies errors.Error!
    let ok_iface = r#"package main
import "std/errors"

func AcceptErr(e errors.Error) int {
    return 1
}

func main() {
    e := errors.New("boom")
    println(AcceptErr(e), e.Error())
}
"#;
    let out = compile_str("ok_iface.qg", ok_iface, TargetBackend::OpenQasm3, SynthMode::Width)
        .unwrap_or_else(|(sm, ds)| {
            panic!(
                "valid interface program failed:\n{}",
                ds.iter().map(|d| d.render(&sm)).collect::<Vec<_>>().join("\n")
            )
        });
    let stdout = run_main_vm(&out.ast, SynthMode::Width, vec![])
        .expect("vm ok")
        .unwrap_or_default();
    assert!(stdout.contains("1 boom"), "got stdout: {}", stdout);
}

#[test]
fn test_goroutines_channels_select_and_panic_recover_on_vm_and_native_aot() {
    let conc_src = r#"package main

func Worker(id int, out chan int) {
    out <- id * 10
}

func main() {
    ch := make(chan int, 4)
    go Worker(1, ch)
    go Worker(2, ch)
    go Worker(3, ch)
    a := <-ch
    b := <-ch
    c := <-ch

    emptyCh := make(chan int, 1)
    sel := 0
    select {
    case v := <-emptyCh:
        sel = v
    default:
        sel = 99
    }
    close(ch)
    println(a + b + c, sel)
}
"#;
    let out = compile_str("conc.qg", conc_src, TargetBackend::OpenQasm3, SynthMode::Width)
        .unwrap_or_else(|(sm, ds)| {
            panic!(
                "concurrency compile failed:\n{}",
                ds.iter().map(|d| d.render(&sm)).collect::<Vec<_>>().join("\n")
            )
        });

    // 1. Run on QGoVM
    let vm_out = run_main_vm(&out.ast, SynthMode::Width, vec![])
        .expect("QGoVM concurrency failed")
        .unwrap_or_default();
    assert!(
        vm_out.trim() == "60 99",
        "expected `60 99` on QGoVM, got `{}`",
        vm_out
    );

    // 2. Run on standalone Native AOT binary!
    let bin = std::env::temp_dir().join("qgo_aot_conc_test_bin");
    let _ = std::fs::remove_file(&bin);
    build_native_executable("conc.qg", conc_src, SynthMode::Width, &bin)
        .expect("AOT concurrency build failed");
    let run = Command::new(&bin).output().expect("exec AOT");
    let _ = std::fs::remove_file(&bin);
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(
        aot_out.trim() == "60 99",
        "expected `60 99` on AOT, got `{}`",
        aot_out
    );

    // 3. Test `defer` + `panic` + `recover` in QGoVM
    let rec_src = r#"package main

func CatchHelper() {
    msg := recover()
    if len(msg) > 0 {
        println("recovered:", msg)
    }
}

func Risky() int {
    defer CatchHelper()
    panic("something broke")
    return 42
}

func main() {
    r := Risky()
    println("after:", r)
}
"#;
    let rec_out = compile_str("rec.qg", rec_src, TargetBackend::OpenQasm3, SynthMode::Width)
        .expect("recover compiles");
    let rec_stdout = run_main_vm(&rec_out.ast, SynthMode::Width, vec![])
        .expect("recover should prevent crash")
        .unwrap_or_default();
    assert!(
        rec_stdout.contains("recovered: something broke") && rec_stdout.contains("after: 0"),
        "unexpected recover output: {}",
        rec_stdout
    );
}
