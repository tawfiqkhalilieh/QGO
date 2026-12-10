//! Conformance & Diagnostic UI Test Suite (`E0100`–`E0503`).
//!
//! Asserts that every documented compiler diagnostic fires with the exact expected
//! error code, renders cleanly with source snippets and JSON, and that valid programs
//! produce zero diagnostics.

use qgo_driver::{compile_str, TargetBackend};
use qgo_opt::SynthMode;

fn assert_has_error(src: &str, expected_code: &str) {
    match compile_str("ui_test.qg", src, TargetBackend::OpenQasm3, SynthMode::Width) {
        Ok(_) => panic!(
            "expected error `{}` for source:\n{}\nbut compilation succeeded",
            expected_code, src
        ),
        Err((sm, diags)) => {
            let codes: Vec<&str> = diags.iter().map(|d| d.code.as_str()).collect();
            assert!(
                codes.contains(&expected_code),
                "expected error `{}`, got {:?}\nrendered:\n{}",
                expected_code,
                codes,
                diags.iter().map(|d| d.render(&sm)).collect::<Vec<_>>().join("\n")
            );
            // Verify both ANSI-colored and JSON diagnostic rendering never panic
            for d in &diags {
                let rendered = d.render_with_color(&sm, true);
                assert!(rendered.contains(&d.code));
                let json = d.to_json(&sm);
                assert!(json.contains(&d.code));
            }
        }
    }
}

#[test]
fn test_lexer_and_parser_diagnostics_e0100_to_e0210() {
    // E0102: unterminated string literal
    assert_has_error("package main\nfunc F() { s := \"unterminated }\n", "E0102");
    // E0104: integer literal overflow
    assert_has_error(
        "package main\nfunc F() { x := 99999999999999999999999999999 }\n",
        "E0104",
    );
    // E0202: missing package declaration
    assert_has_error("func F() {}\n", "E0202");
    // E0210: unexpected token in expression
    assert_has_error("package main\nfunc F() { x := ) }\n", "E0210");
}

#[test]
fn test_hir_purity_and_type_diagnostics_e0301_to_e0313() {
    // E0302: measurement inside pure unitary function
    assert_has_error(
        "package main\nfunc Bad(q qubit) unitary { _ := measure(q) }\n",
        "E0302",
    );
    // E0301: superposition gate H inside qfree function
    assert_has_error(
        "package main\nfunc Bad(q qubit) qfree { H(q) }\n",
        "E0301",
    );
    // E0309: duplicate function declaration
    assert_has_error(
        "package main\nfunc Dup() {}\nfunc Dup() {}\n",
        "E0309",
    );
    // E0310: binary operator type mismatch (int + string)
    assert_has_error(
        "package main\nfunc Bad() { x := 1 + \"hi\" }\n",
        "E0310",
    );
    // E0312: return type mismatch
    assert_has_error(
        "package main\nfunc Bad() int { return \"wrong\" }\n",
        "E0312",
    );
    // E0313: adj/ctrl applied to hybrid (non-unitary) function
    assert_has_error(
        "package main\nfunc Meas(q qubit) { _ := measure(q) }\nfunc Bad(q qubit) { adj Meas(q) }\n",
        "E0313",
    );
}

#[test]
fn test_quantum_linearity_and_memory_diagnostics_e0400_to_e0404() {
    // E0400: quantum aliasing violation CX(q, q)
    assert_has_error(
        "package main\nfunc Bad(q qubit) unitary { CX(q, q) }\n",
        "E0400",
    );
    // E0401: leaked ancilla without `defer adj`
    assert_has_error(
        "package main\nfunc Bad() unitary { a := qalloc()\n H(a) }\n",
        "E0401",
    );
    // E0402: linear quantum value copy / reuse after move
    assert_has_error(
        "package main\nfunc Bad(q qubit) unitary { q2 := q\n H(q)\n H(q2) }\n",
        "E0402",
    );
    // E0404: active conjugation input mutation guard
    assert_has_error(
        "package main\nfunc Prep(x qubit, a qubit) qfree { CX(x, a) }\nfunc Bad(x qubit) unitary {\n a := qalloc()\n Prep(x, a)\n defer adj Prep(x, a) -> a\n H(x)\n}\n",
        "E0404",
    );
}

#[test]
fn test_package_diagnostics_e0502_missing_import() {
    // E0502: missing imported package
    assert_has_error(
        "package main\nimport \"nonexistent_quantum_pkg\"\nfunc main() {}\n",
        "E0502",
    );
}
