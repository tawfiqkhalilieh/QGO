//! `qgo_opt::arith`: Polynomial-time $O(n)$ reversible quantum comparators,
//! constant/modular adders, reversible shift-and-add multipliers, and Gidney T-count adders.

use qgo_mir::{apply_controls_to_stmt, invert_stmts, MirGateKind, MirStmt, QuantumCmpKind, QubitWire};
use crate::{synthesize_cuccaro_adder, synthesize_draper_qft_adder, SynthMode};

/// Synthesizes a reversible $O(n)$ comparator setting `flag ^= [lhs_reg <op> const_val]`
/// for arbitrary register width `width` (no exponential $2^n$ blowup and no 8-bit cap!).
/// Restores `lhs_reg` and all internal ancillas cleanly to $|0\rangle$.
pub fn synthesize_const_comparator(
    op: &QuantumCmpKind,
    lhs_reg: &str,
    const_val: i64,
    width: usize,
    flag_wire: &QubitWire,
    uid: usize,
) -> Vec<MirStmt> {
    let n = width.max(1);
    let max_val: i128 = if n >= 63 { i128::MAX } else { 1i128 << n };
    let k = const_val as i128;

    match op {
        QuantumCmpKind::Eq | QuantumCmpKind::NotEq => {
            let mut stmts = Vec::new();
            if k < 0 || k >= max_val {
                if matches!(op, QuantumCmpKind::NotEq) {
                    stmts.push(MirStmt::Gate {
                        kind: MirGateKind::X,
                        controls: vec![],
                        targets: vec![flag_wire.clone()],
                    });
                }
                return stmts;
            }
            let ku = k as u128;
            let mut mask_x = Vec::new();
            for bit in 0..n {
                if ((ku >> bit) & 1) == 0 {
                    mask_x.push(MirStmt::Gate {
                        kind: MirGateKind::X,
                        controls: vec![],
                        targets: vec![QubitWire::new(lhs_reg.to_owned(), bit)],
                    });
                }
            }
            let ctrls: Vec<QubitWire> = (0..n).map(|b| QubitWire::new(lhs_reg.to_owned(), b)).collect();
            let action = vec![MirStmt::Gate {
                kind: MirGateKind::X,
                controls: ctrls,
                targets: vec![flag_wire.clone()],
            }];
            stmts.push(MirStmt::Conjugate {
                compute: mask_x,
                action,
                target: None,
            });
            if matches!(op, QuantumCmpKind::NotEq) {
                stmts.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![],
                    targets: vec![flag_wire.clone()],
                });
            }
            stmts
        }
        QuantumCmpKind::GtEq | QuantumCmpKind::Lt | QuantumCmpKind::Gt | QuantumCmpKind::LtEq => {
            // Reduce all 4 inequalities to `[lhs >= threshold]` (with optional negation):
            //   x >= K  =>  x >= K
            //   x <  K  =>  !(x >= K)
            //   x >  K  =>  x >= K + 1
            //   x <= K  =>  !(x >= K + 1)
            let (threshold, negate) = match op {
                QuantumCmpKind::GtEq => (k, false),
                QuantumCmpKind::Lt => (k, true),
                QuantumCmpKind::Gt => (k + 1, false),
                QuantumCmpKind::LtEq => (k + 1, true),
                _ => unreachable!(),
            };

            let mut stmts = Vec::new();
            // Trivial boundary cases
            if threshold <= 0 {
                // `x >= 0` is always true for unsigned n-bit registers
                if !negate {
                    stmts.push(MirStmt::Gate {
                        kind: MirGateKind::X,
                        controls: vec![],
                        targets: vec![flag_wire.clone()],
                    });
                }
                return stmts;
            }
            if threshold >= max_val {
                // `x >= 2^n` is always false
                if negate {
                    stmts.push(MirStmt::Gate {
                        kind: MirGateKind::X,
                        controls: vec![],
                        targets: vec![flag_wire.clone()],
                    });
                }
                return stmts;
            }

            // General O(n) Classical-Bit Carry-Ripple Comparator (zero n-bit constant register!):
            //   x + (2^n - threshold) >= 2^n  <==>  x >= threshold!
            // Let C = 2^n - threshold with classical bits k_i = (C >> i) & 1:
            //   c_0 = 0
            //   c_{i+1} = (k_i == 0) ? (c_i & x_i) : (c_i | x_i)
            // After computing c_n into `flag_wire`, uncompute intermediate carry ancillas via `Conjugate`!
            let complement = (max_val - threshold) as u128;
            // Find first bit where k_i == 1 (before that, c_{i+1} is identically 0!)
            let first_one = (0..n).find(|&b| ((complement >> b) & 1) == 1).unwrap_or(n);
            if first_one >= n {
                if negate {
                    stmts.push(MirStmt::Gate {
                        kind: MirGateKind::X,
                        controls: vec![],
                        targets: vec![flag_wire.clone()],
                    });
                }
                return stmts;
            }
            if first_one == n - 1 {
                // Only MSB has k_{n-1} == 1 -> carry_out = x_{n-1} directly (0 ancillas, 0 Toffolis!)
                stmts.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![QubitWire::new(lhs_reg.to_owned(), n - 1)],
                    targets: vec![flag_wire.clone()],
                });
                if negate {
                    stmts.push(MirStmt::Gate {
                        kind: MirGateKind::X,
                        controls: vec![],
                        targets: vec![flag_wire.clone()],
                    });
                }
                return stmts;
            }

            // Need `(n - 1 - first_one) - 1` intermediate carry ancillas (since c_{first_one+1} = x_{first_one},
            // and the final step writes directly into `flag_wire`!).
            let num_inter = (n - 1) - first_one - 1;
            let carry_reg = format!("__cmp_c_{}", uid);
            if num_inter > 0 {
                stmts.push(MirStmt::QAlloc {
                    reg: carry_reg.clone(),
                    size: num_inter,
                    is_ancilla: true,
                });
            }

            let emit_carry_step = |k_bit: u128,
                                   prev_c: QubitWire,
                                   x_i: QubitWire,
                                   out_c: QubitWire,
                                   buf: &mut Vec<MirStmt>| {
                if k_bit == 0 {
                    // out_c ^= prev_c & x_i
                    buf.push(MirStmt::Gate {
                        kind: MirGateKind::X,
                        controls: vec![prev_c, x_i],
                        targets: vec![out_c],
                    });
                } else {
                    // out_c ^= prev_c | x_i = 1 ^ (~prev_c & ~x_i)
                    buf.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![], targets: vec![prev_c.clone()] });
                    buf.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![], targets: vec![x_i.clone()] });
                    buf.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![prev_c.clone(), x_i.clone()], targets: vec![out_c.clone()] });
                    buf.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![], targets: vec![out_c] });
                    buf.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![], targets: vec![x_i] });
                    buf.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![], targets: vec![prev_c] });
                }
            };

            let mut compute = Vec::new();
            let mut prev_wire = QubitWire::new(lhs_reg.to_owned(), first_one);
            for step in 0..num_inter {
                let bit = first_one + 1 + step;
                let k_bit = (complement >> bit) & 1;
                let x_i = QubitWire::new(lhs_reg.to_owned(), bit);
                let out_c = QubitWire::new(carry_reg.clone(), step);
                emit_carry_step(k_bit, prev_wire, x_i, out_c.clone(), &mut compute);
                prev_wire = out_c;
            }

            let mut action = Vec::new();
            let last_k = (complement >> (n - 1)) & 1;
            let last_x = QubitWire::new(lhs_reg.to_owned(), n - 1);
            emit_carry_step(last_k, prev_wire, last_x, flag_wire.clone(), &mut action);

            if compute.is_empty() {
                stmts.extend(action);
            } else {
                stmts.push(MirStmt::Conjugate {
                    compute,
                    action,
                    target: None,
                });
            }
            if negate {
                stmts.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![],
                    targets: vec![flag_wire.clone()],
                });
            }
            if num_inter > 0 {
                stmts.push(MirStmt::QFree {
                    reg: carry_reg,
                    size: num_inter,
                });
            }
            stmts
        }
        _ => Vec::new(),
    }
}

/// Synthesizes a reversible $O(n)$ comparator between two quantum registers `lhs_reg <op> rhs_reg`,
/// writing the boolean result into `flag_wire` while leaving both registers untouched.
pub fn synthesize_reg_comparator(
    op: &QuantumCmpKind,
    lhs_reg: &str,
    rhs_reg: &str,
    width: usize,
    flag_wire: &QubitWire,
    uid: usize,
) -> Vec<MirStmt> {
    let n = width.max(1);
    match op {
        QuantumCmpKind::Eq | QuantumCmpKind::NotEq => {
            let mut compute = Vec::new();
            for bit in 0..n {
                compute.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![QubitWire::new(rhs_reg.to_owned(), bit)],
                    targets: vec![QubitWire::new(lhs_reg.to_owned(), bit)],
                });
                compute.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![],
                    targets: vec![QubitWire::new(lhs_reg.to_owned(), bit)],
                });
            }
            let ctrls: Vec<QubitWire> = (0..n).map(|b| QubitWire::new(lhs_reg.to_owned(), b)).collect();
            let action = vec![MirStmt::Gate {
                kind: MirGateKind::X,
                controls: ctrls,
                targets: vec![flag_wire.clone()],
            }];
            let mut stmts = vec![MirStmt::Conjugate {
                compute,
                action,
                target: None,
            }];
            if matches!(op, QuantumCmpKind::NotEq) {
                stmts.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![],
                    targets: vec![flag_wire.clone()],
                });
            }
            stmts
        }
        QuantumCmpKind::GtEq | QuantumCmpKind::Lt | QuantumCmpKind::Gt | QuantumCmpKind::LtEq => {
            // `a >= b`  <==>  carry-out of `a + (~b) + 1` == 1!
            // `a <  b`  <==>  !(a >= b)
            // `a >  b`  <==>  !(b >= a)
            // `a <= b`  <==>  b >= a
            let (a_reg, b_reg, negate) = match op {
                QuantumCmpKind::GtEq => (lhs_reg, rhs_reg, false),
                QuantumCmpKind::Lt => (lhs_reg, rhs_reg, true),
                QuantumCmpKind::Gt => (rhs_reg, lhs_reg, true),
                QuantumCmpKind::LtEq => (rhs_reg, lhs_reg, false),
                _ => unreachable!(),
            };
            let cin_reg = format!("__rcmp_cin_{}", uid);
            let mut stmts = vec![MirStmt::QAlloc {
                reg: cin_reg.clone(),
                size: 1,
                is_ancilla: true,
            }];

            let mut compute = Vec::new();
            // Set cin = |1> and flip all bits of `b_reg` to compute `~b`
            compute.push(MirStmt::Gate {
                kind: MirGateKind::X,
                controls: vec![],
                targets: vec![QubitWire::new(cin_reg.clone(), 0)],
            });
            for bit in 0..n {
                compute.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![],
                    targets: vec![QubitWire::new(b_reg.to_owned(), bit)],
                });
            }
            for i in 0..n {
                let c_in = if i == 0 {
                    QubitWire::new(cin_reg.clone(), 0)
                } else {
                    QubitWire::new(a_reg.to_owned(), i - 1)
                };
                let b_i = QubitWire::new(b_reg.to_owned(), i);
                let a_i = QubitWire::new(a_reg.to_owned(), i);
                compute.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![a_i.clone()],
                    targets: vec![b_i.clone()],
                });
                compute.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![a_i.clone()],
                    targets: vec![c_in.clone()],
                });
                compute.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![c_in, b_i],
                    targets: vec![a_i],
                });
            }
            let action = vec![MirStmt::Gate {
                kind: MirGateKind::X,
                controls: vec![QubitWire::new(a_reg.to_owned(), n - 1)],
                targets: vec![flag_wire.clone()],
            }];
            stmts.push(MirStmt::Conjugate {
                compute,
                action,
                target: None,
            });
            if negate {
                stmts.push(MirStmt::Gate {
                    kind: MirGateKind::X,
                    controls: vec![],
                    targets: vec![flag_wire.clone()],
                });
            }
            stmts.push(MirStmt::QFree {
                reg: cin_reg,
                size: 1,
            });
            stmts
        }
        _ => Vec::new(),
    }
}

/// Synthesizes classical constant addition `reg = (reg + k) mod 2^width` in-place.
pub fn synthesize_const_adder(
    reg: &str,
    k: u64,
    width: usize,
    mode: SynthMode,
    uid: usize,
) -> Vec<MirStmt> {
    let n = width.max(1);
    let k_reg = format!("__cadd_k_{}", uid);
    let mut stmts = vec![MirStmt::QAlloc {
        reg: k_reg.clone(),
        size: n,
        is_ancilla: true,
    }];
    let mut prep = Vec::new();
    for bit in 0..n {
        if ((k >> bit) & 1) == 1 {
            prep.push(MirStmt::Gate {
                kind: MirGateKind::X,
                controls: vec![],
                targets: vec![QubitWire::new(k_reg.clone(), bit)],
            });
        }
    }
    let add = match mode {
        SynthMode::Width => synthesize_cuccaro_adder(&k_reg, reg, n),
        SynthMode::Depth => synthesize_draper_qft_adder(&k_reg, reg, n),
    };
    stmts.push(MirStmt::Conjugate {
        compute: prep,
        action: add,
        target: None,
    });
    stmts.push(MirStmt::QFree { reg: k_reg, size: n });
    stmts
}

/// Synthesizes reversible out-of-place/accumulating modular addition:
/// `b = (a + b) mod modulus` assuming `0 <= a, b < modulus < 2^(width - 1)`.
pub fn synthesize_mod_adder(
    a_reg: &str,
    b_reg: &str,
    modulus: u64,
    width: usize,
    mode: SynthMode,
    uid: usize,
) -> Vec<MirStmt> {
    let n = width.max(2);
    let mut stmts = Vec::new();
    // 1. b = a + b
    let add_ab = match mode {
        SynthMode::Width => synthesize_cuccaro_adder(a_reg, b_reg, n),
        SynthMode::Depth => synthesize_draper_qft_adder(a_reg, b_reg, n),
    };
    stmts.extend(add_ab);

    // 2. Compare [b >= modulus] -> flag, conditionally subtract modulus from b
    let flag_reg = format!("__mod_flag_{}", uid);
    let flag_w = QubitWire::new(flag_reg.clone(), 0);
    stmts.push(MirStmt::QAlloc {
        reg: flag_reg.clone(),
        size: 1,
        is_ancilla: true,
    });
    stmts.extend(synthesize_const_comparator(
        &QuantumCmpKind::GtEq,
        b_reg,
        modulus as i64,
        n,
        &flag_w,
        uid * 10 + 1,
    ));
    let sub_mod = invert_stmts(&synthesize_const_adder(b_reg, modulus, n, mode, uid * 10 + 2));
    for s in sub_mod {
        stmts.push(apply_controls_to_stmt(s, std::slice::from_ref(&flag_w)));
    }
    // 3. Uncompute flag: after conditional subtraction, `b < a` iff a wrap occurred (`flag == 1`)!
    stmts.extend(synthesize_reg_comparator(
        &QuantumCmpKind::Lt,
        b_reg,
        a_reg,
        n,
        &flag_w,
        uid * 10 + 3,
    ));
    stmts.push(MirStmt::QFree {
        reg: flag_reg,
        size: 1,
    });
    stmts
}

/// Synthesizes reversible shift-and-add multiplication: `out = (out + a * b) mod 2^width`.
pub fn synthesize_multiplier(
    a_reg: &str,
    b_reg: &str,
    out_reg: &str,
    width: usize,
    mode: SynthMode,
) -> Vec<MirStmt> {
    let n = width.max(1);
    let mut stmts = Vec::new();
    for bit in 0..n {
        let ctrl_wire = QubitWire::new(a_reg.to_owned(), bit);
        let shift_width = n - bit;
        // Controlled add of `b[0..shift_width]` into `out[bit..n]`
        let add_stmts = match mode {
            SynthMode::Width => synthesize_cuccaro_adder_offset(b_reg, 0, out_reg, bit, shift_width),
            SynthMode::Depth => synthesize_cuccaro_adder_offset(b_reg, 0, out_reg, bit, shift_width),
        };
        for s in add_stmts {
            stmts.push(apply_controls_to_stmt(s, std::slice::from_ref(&ctrl_wire)));
        }
    }
    stmts
}

fn synthesize_cuccaro_adder_offset(
    a_reg: &str,
    a_off: usize,
    b_reg: &str,
    b_off: usize,
    width: usize,
) -> Vec<MirStmt> {
    let n = width.max(1);
    let carry_reg = format!("__mul_cin_{}_{}_{}", a_reg, b_reg, b_off);
    let mut stmts = vec![MirStmt::QAlloc {
        reg: carry_reg.clone(),
        size: 1,
        is_ancilla: true,
    }];
    for i in 0..n {
        let c_in = if i == 0 {
            QubitWire::new(carry_reg.clone(), 0)
        } else {
            QubitWire::new(a_reg.to_owned(), a_off + i - 1)
        };
        let b_i = QubitWire::new(b_reg.to_owned(), b_off + i);
        let a_i = QubitWire::new(a_reg.to_owned(), a_off + i);
        stmts.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![a_i.clone()], targets: vec![b_i.clone()] });
        stmts.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![a_i.clone()], targets: vec![c_in.clone()] });
        stmts.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![c_in, b_i], targets: vec![a_i] });
    }
    for i in (0..n).rev() {
        let c_in = if i == 0 {
            QubitWire::new(carry_reg.clone(), 0)
        } else {
            QubitWire::new(a_reg.to_owned(), a_off + i - 1)
        };
        let b_i = QubitWire::new(b_reg.to_owned(), b_off + i);
        let a_i = QubitWire::new(a_reg.to_owned(), a_off + i);
        stmts.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![c_in.clone(), b_i.clone()], targets: vec![a_i.clone()] });
        stmts.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![a_i], targets: vec![c_in.clone()] });
        stmts.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![c_in], targets: vec![b_i] });
    }
    stmts.push(MirStmt::QFree { reg: carry_reg, size: 1 });
    stmts
}
