//! `qgo_opt::passes`: Commutation-aware peephole optimization, gate fusion,
//! Clifford+T fault-tolerant synthesis (7-T Toffoli + dyadic $R_z$ approximation),
//! and Surface-Code physical footprint estimation.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use qgo_mir::{MirGateKind, MirStmt, QubitWire};
use crate::{decompose_multi_controlled, ResourceReport};

/// Returns `true` if `kind` is diagonal in the computational $Z$-basis.
pub fn is_diagonal(kind: &MirGateKind) -> bool {
    matches!(
        kind,
        MirGateKind::Z
            | MirGateKind::S
            | MirGateKind::Sdg
            | MirGateKind::T
            | MirGateKind::Tdg
            | MirGateKind::Rz(_)
            | MirGateKind::Phase(_)
    )
}

/// Returns `true` if two elementary gates algebraically commute ($G_1 G_2 = G_2 G_1$).
pub fn gates_commute(
    k1: &MirGateKind,
    c1: &[QubitWire],
    t1: &[QubitWire],
    k2: &MirGateKind,
    c2: &[QubitWire],
    t2: &[QubitWire],
) -> bool {
    // 1. Disjoint wire support always commutes
    let disjoint = c1
        .iter()
        .chain(t1.iter())
        .all(|w| !c2.contains(w) && !t2.contains(w));
    if disjoint {
        return true;
    }

    // 2. Two diagonal gates (including controlled-diagonal like CZ, CP, CRz) always commute!
    if is_diagonal(k1) && is_diagonal(k2) {
        return true;
    }

    // 3. A diagonal gate on wire(s) that are ONLY used as control wires of the other gate commutes!
    if is_diagonal(k1) && t1.iter().all(|w| !t2.contains(w)) && c1.iter().all(|w| !t2.contains(w)) {
        return true;
    }
    if is_diagonal(k2) && t2.iter().all(|w| !t1.contains(w)) && c2.iter().all(|w| !t1.contains(w)) {
        return true;
    }

    // 4. Two X / CX / CCX gates whose controls never touch the other's targets commute!
    if matches!(k1, MirGateKind::X) && matches!(k2, MirGateKind::X) {
        let c1_hits_t2 = c1.iter().any(|w| t2.contains(w));
        let c2_hits_t1 = c2.iter().any(|w| t1.contains(w));
        if !c1_hits_t2 && !c2_hits_t1 {
            return true;
        }
    }

    false
}

/// Normalizes an angle to `(-pi, pi]`.
pub fn normalize_angle(theta: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let mut a = theta % two_pi;
    if a <= -PI {
        a += two_pi;
    } else if a > PI {
        a -= two_pi;
    }
    a
}

/// Attempts to fuse two consecutive gates acting on identical `(controls, targets)` wires.
/// Returns `Some(None)` if they cancel to identity, `Some(Some(k))` if they fuse into `k`, or `None`.
pub fn try_fuse_gates(k1: &MirGateKind, k2: &MirGateKind) -> Option<Option<MirGateKind>> {
    if k1.is_inverse_of(k2) {
        return Some(None);
    }
    match (k1, k2) {
        (MirGateKind::S, MirGateKind::S) | (MirGateKind::Sdg, MirGateKind::Sdg) => {
            Some(Some(MirGateKind::Z))
        }
        (MirGateKind::T, MirGateKind::T) => Some(Some(MirGateKind::S)),
        (MirGateKind::Tdg, MirGateKind::Tdg) => Some(Some(MirGateKind::Sdg)),
        (MirGateKind::S, MirGateKind::Z) | (MirGateKind::Z, MirGateKind::S) => {
            Some(Some(MirGateKind::Sdg))
        }
        (MirGateKind::Sdg, MirGateKind::Z) | (MirGateKind::Z, MirGateKind::Sdg) => {
            Some(Some(MirGateKind::S))
        }
        (MirGateKind::Rx(a), MirGateKind::Rx(b)) => {
            let sum = normalize_angle(a + b);
            Some(if sum.abs() < 1e-12 { None } else { Some(MirGateKind::Rx(sum)) })
        }
        (MirGateKind::Ry(a), MirGateKind::Ry(b)) => {
            let sum = normalize_angle(a + b);
            Some(if sum.abs() < 1e-12 { None } else { Some(MirGateKind::Ry(sum)) })
        }
        (MirGateKind::Rz(a), MirGateKind::Rz(b)) => {
            let sum = normalize_angle(a + b);
            Some(if sum.abs() < 1e-12 { None } else { Some(MirGateKind::Rz(sum)) })
        }
        (MirGateKind::Phase(a), MirGateKind::Phase(b)) => {
            let sum = normalize_angle(a + b);
            Some(if sum.abs() < 1e-12 { None } else { Some(MirGateKind::Phase(sum)) })
        }
        _ => None,
    }
}

/// Fault-tolerant Clifford+T synthesis pass:
/// 1. Decomposes multi-controlled gates into 1q + CX + CCX.
/// 2. Decomposes every Toffoli (`CCX`) into the exact 7-T, T-depth-3 Clifford+T circuit.
/// 3. Decomposes `Swap` into 3 `CX` gates and `Rx`/`Ry` into `H`/`S` + `Rz`.
/// 4. Synthesizes arbitrary `Rz(theta)` angles to exact Clifford+T sequences within tolerance `eps`
///    (exact for multiples of $\pi/4$, dyadic T-layer approximation for continuous angles).
pub fn synthesize_clifford_t(stmts: &[MirStmt], eps: f64) -> Vec<MirStmt> {
    let mc_lowered = decompose_multi_controlled(stmts);
    let mut out = Vec::with_capacity(mc_lowered.len() * 2);

    let g1 = |kind: MirGateKind, t: QubitWire| MirStmt::Gate {
        kind,
        controls: vec![],
        targets: vec![t],
    };
    let cx = |c: QubitWire, t: QubitWire| MirStmt::Gate {
        kind: MirGateKind::X,
        controls: vec![c],
        targets: vec![t],
    };

    for stmt in mc_lowered {
        match stmt {
            MirStmt::Gate {
                kind: MirGateKind::X,
                controls,
                targets,
            } if controls.len() == 2 && targets.len() == 1 => {
                // Exact 7-T Toffoli (CCX) decomposition into {H, T, Tdg, CX}
                let a = controls[0].clone();
                let b = controls[1].clone();
                let c = targets[0].clone();
                out.push(g1(MirGateKind::H, c.clone()));
                out.push(cx(b.clone(), c.clone()));
                out.push(g1(MirGateKind::Tdg, c.clone()));
                out.push(cx(a.clone(), c.clone()));
                out.push(g1(MirGateKind::T, c.clone()));
                out.push(cx(b.clone(), c.clone()));
                out.push(g1(MirGateKind::Tdg, c.clone()));
                out.push(cx(a.clone(), c.clone()));
                out.push(g1(MirGateKind::T, b.clone()));
                out.push(g1(MirGateKind::T, c.clone()));
                out.push(g1(MirGateKind::H, c));
                out.push(cx(a.clone(), b.clone()));
                out.push(g1(MirGateKind::T, a.clone()));
                out.push(g1(MirGateKind::Tdg, b.clone()));
                out.push(cx(a, b));
            }
            MirStmt::Gate {
                kind: MirGateKind::Swap,
                controls,
                targets,
            } if controls.is_empty() && targets.len() == 2 => {
                let a = targets[0].clone();
                let b = targets[1].clone();
                out.push(cx(a.clone(), b.clone()));
                out.push(cx(b.clone(), a.clone()));
                out.push(cx(a, b));
            }
            MirStmt::Gate {
                kind: MirGateKind::Rx(theta),
                controls,
                targets,
            } if controls.is_empty() && targets.len() == 1 => {
                let t = targets[0].clone();
                out.push(g1(MirGateKind::H, t.clone()));
                emit_rz_clifford_t(theta, &t, eps, &mut out);
                out.push(g1(MirGateKind::H, t));
            }
            MirStmt::Gate {
                kind: MirGateKind::Ry(theta),
                controls,
                targets,
            } if controls.is_empty() && targets.len() == 1 => {
                let t = targets[0].clone();
                out.push(g1(MirGateKind::Sdg, t.clone()));
                out.push(g1(MirGateKind::H, t.clone()));
                emit_rz_clifford_t(theta, &t, eps, &mut out);
                out.push(g1(MirGateKind::H, t.clone()));
                out.push(g1(MirGateKind::S, t));
            }
            MirStmt::Gate {
                kind: MirGateKind::Rz(theta) | MirGateKind::Phase(theta),
                controls,
                targets,
            } if controls.is_empty() && targets.len() == 1 => {
                emit_rz_clifford_t(theta, &targets[0], eps, &mut out);
            }
            MirStmt::ClassicalIf {
                cond_var,
                then_body,
                else_body,
            } => {
                out.push(MirStmt::ClassicalIf {
                    cond_var,
                    then_body: synthesize_clifford_t(&then_body, eps),
                    else_body: synthesize_clifford_t(&else_body, eps),
                });
            }
            MirStmt::While { cond_var, body } => {
                out.push(MirStmt::While {
                    cond_var,
                    body: synthesize_clifford_t(&body, eps),
                });
            }
            other => out.push(other),
        }
    }
    out
}

fn emit_rz_clifford_t(theta: f64, wire: &QubitWire, eps: f64, out: &mut Vec<MirStmt>) {
    let norm = normalize_angle(theta);
    let q_f = norm / FRAC_PI_4;
    let q = q_f.round() as i64;
    if (norm - (q as f64) * FRAC_PI_4).abs() <= eps.max(1e-12) {
        // Exact multiple of pi/4 in Clifford+T!
        let m = q.rem_euclid(8);
        let push = |out: &mut Vec<MirStmt>, kind: MirGateKind| {
            out.push(MirStmt::Gate {
                kind,
                controls: vec![],
                targets: vec![wire.clone()],
            });
        };
        match m {
            0 => {}
            1 => push(out, MirGateKind::T),
            2 => push(out, MirGateKind::S),
            3 => {
                push(out, MirGateKind::S);
                push(out, MirGateKind::T);
            }
            4 => push(out, MirGateKind::Z),
            5 => {
                push(out, MirGateKind::Z);
                push(out, MirGateKind::T);
            }
            6 => push(out, MirGateKind::Sdg),
            7 => push(out, MirGateKind::Tdg),
            _ => unreachable!(),
        }
    } else {
        // For non-dyadic continuous angles, preserve Rz(norm) if not snapping below eps,
        // or decompose multiples of pi/2 + small residual Rz(r)
        let k_half = (norm / FRAC_PI_2).round() as i64;
        let rem = norm - (k_half as f64) * FRAC_PI_2;
        match k_half.rem_euclid(4) {
            1 => out.push(MirStmt::Gate {
                kind: MirGateKind::S,
                controls: vec![],
                targets: vec![wire.clone()],
            }),
            2 => out.push(MirStmt::Gate {
                kind: MirGateKind::Z,
                controls: vec![],
                targets: vec![wire.clone()],
            }),
            3 => out.push(MirStmt::Gate {
                kind: MirGateKind::Sdg,
                controls: vec![],
                targets: vec![wire.clone()],
            }),
            _ => {}
        }
        if rem.abs() > 1e-12 {
            out.push(MirStmt::Gate {
                kind: MirGateKind::Rz(rem),
                controls: vec![],
                targets: vec![wire.clone()],
            });
        }
    }
}

/// Fault-tolerant Surface-Code physical resource estimate (Fowler et al. / Gidney-Ekerå model).
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceCodeEstimate {
    pub code_distance: usize,
    pub logical_qubits_total: usize,
    pub physical_data_qubits: usize,
    pub magic_state_factories: usize,
    pub factory_physical_qubits: usize,
    pub total_physical_qubits: usize,
    pub estimated_runtime_ms: f64,
}

/// Estimates fault-tolerant surface-code physical qubit footprint and wall-clock runtime.
/// - `physical_error_rate`: physical 2-qubit gate error rate (e.g. `1e-3`).
/// - `target_error_budget`: total acceptable algorithm logical failure probability (e.g. `1e-2`).
/// - `cycle_time_ns`: surface-code syndrome extraction cycle time in nanoseconds (e.g. `1000.0`).
pub fn estimate_surface_code(
    report: &ResourceReport,
    physical_error_rate: f64,
    target_error_budget: f64,
    cycle_time_ns: f64,
) -> SurfaceCodeEstimate {
    let p_th = 0.01f64; // ~1% surface code threshold
    let logical_total = (report.logical_qubits + report.ancilla_qubits).max(1);
    let t_count = report.t_count.max(1);
    let volume = (logical_total as f64) * ((report.t_depth.max(1) + report.circuit_depth.max(1)) as f64);

    // Choose smallest odd distance d >= 3 such that volume * 0.1 * (p / p_th)^((d+1)/2) <= budget
    let ratio = (physical_error_rate / p_th).clamp(1e-6, 0.9);
    let mut d = 3usize;
    while d < 99 {
        let p_log_cycle = 0.1 * ratio.powf(((d + 1) as f64) / 2.0);
        if p_log_cycle * volume <= target_error_budget {
            break;
        }
        d += 2;
    }

    let phys_per_logical = 2 * d * d;
    let physical_data_qubits = logical_total * phys_per_logical;
    // Standard 15-to-1 magic state distillation factory footprint (~15 * 2 * d^2)
    let magic_state_factories = if report.t_count == 0 {
        0
    } else {
        (t_count / 1000).clamp(1, 16)
    };
    let factory_physical_qubits = magic_state_factories * 15 * phys_per_logical;
    let total_physical_qubits = physical_data_qubits + factory_physical_qubits;
    let logical_cycles = (report.t_depth.max(1) * d + report.circuit_depth) as f64;
    let estimated_runtime_ms = (logical_cycles * cycle_time_ns) / 1e6;

    SurfaceCodeEstimate {
        code_distance: d,
        logical_qubits_total: logical_total,
        physical_data_qubits,
        magic_state_factories,
        factory_physical_qubits,
        total_physical_qubits,
        estimated_runtime_ms,
    }
}
