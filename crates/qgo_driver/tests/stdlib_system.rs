//! Track 2 Verification: `std/json`, `std/os`, `std/time`, `std/crypto`, and `std/strings`
//! verified on BOTH `QGoVM` and standalone Native AOT binaries!

use std::process::Command;
use qgo_driver::{build_native_executable, compile_str, run_main_vm, TargetBackend};
use qgo_opt::SynthMode;

#[test]
fn test_system_stdlib_json_os_time_crypto_strings_on_vm_and_aot() {
    let src = r#"package main

import (
    "std/json"
    "std/os"
    "std/time"
    "std/crypto"
    "std/strings"
)

func main() {
    // 1. std/crypto: NIST FIPS 180-4 SHA-256 test vector for "abc" & Base64 roundtrip
    h_abc := crypto.Sha256("abc")
    h_hmac := crypto.HmacSha256("key", "The quick brown fox jumps over the lazy dog")
    b64 := crypto.Base64Encode("QGo Quantum!")
    dec := crypto.Base64Decode(b64)
    rnd := crypto.RandomHex(16)

    // 2. std/json: Marshal, ParseObject, GetInt, nested GetPath
    m := map[string]string{"lang": "QGo", "mode": "quantum"}
    marshaled := json.MarshalMap(m)
    nested := "{\"job\":{\"id\":\"j-42\",\"shots\":1024}}"
    jid := json.GetPath(nested, "job.id")
    shots := json.GetInt(json.GetString(nested, "job"), "shots")

    // 3. std/strings
    up := strings.ToUpper("qgo")
    lo := strings.ToLower("HELLO")
    idx := strings.Index("quantum-go", "go")
    rep := strings.Repeat("ab", 3)

    // 4. std/time & std/os
    t0 := time.Now()
    time.SleepMs(5)
    elapsed := time.SinceMs(t0)
    os.Setenv("QGO_TRACK2_ENV", "ok_env")
    envv := os.Getenv("QGO_TRACK2_ENV")

    assert(h_abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc")
    assert(h_hmac == "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8", "hmac-sha256")
    assert(dec == "QGo Quantum!", "base64 roundtrip")
    assert(len(rnd) == 32, "random hex length")
    assert(json.GetString(marshaled, "lang") == "QGo", "json marshal/parse")
    assert(jid == "j-42", "json nested path")
    assert(shots == 1024, "json int")
    assert(up == "QGO" && lo == "hello" && idx == 8 && rep == "ababab", "strings")
    assert(elapsed >= 0, "time elapsed")
    assert(envv == "ok_env", "os env")
    println("TRACK2_OK", jid, shots)
}
"#;
    let out = compile_str("track2.qg", src, TargetBackend::OpenQasm3, SynthMode::Width)
        .unwrap_or_else(|(sm, ds)| {
            panic!(
                "track2 compile failed:\n{}",
                ds.iter().map(|d| d.render(&sm)).collect::<Vec<_>>().join("\n")
            )
        });

    // 1. QGoVM
    let vm_out = run_main_vm(&out.ast, SynthMode::Width, vec![])
        .expect("QGoVM track2 failed")
        .unwrap_or_default();
    assert!(vm_out.contains("TRACK2_OK j-42 1024"), "vm_out: {}", vm_out);

    // 2. Native AOT binary!
    let bin = std::env::temp_dir().join("qgo_aot_track2_test_bin");
    let _ = std::fs::remove_file(&bin);
    build_native_executable("track2.qg", src, SynthMode::Width, &bin)
        .expect("AOT track2 build failed");
    let run = Command::new(&bin).output().expect("exec AOT");
    let _ = std::fs::remove_file(&bin);
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let aot_out = String::from_utf8_lossy(&run.stdout);
    assert!(aot_out.contains("TRACK2_OK j-42 1024"), "aot_out: {}", aot_out);
}
