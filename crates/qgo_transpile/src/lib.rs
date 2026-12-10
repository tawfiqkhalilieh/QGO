//! `qgo_transpile`: Hardware Device Profiles, Native Basis Gate Translation,
//! and SABRE-Inspired Bidirectional Heuristic Qubit Layout & SWAP Routing.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use qgo_mir::{MirGateKind, MirStmt, QubitWire};
use qgo_opt::{decompose_multi_controlled, flatten_conjugates};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeBasis {
    /// IBM-style `{CX, Rz, Rx, Ry}` basis (decomposing H, S, T, Y, Z, Swap, CCX).
    CxRzRxRy,
    /// Universal Clifford+T `{CX, H, S, Sdg, T, Tdg, X, Z, Rz}`.
    CliffordT,
    /// All-to-all trapped-ion `{CX, Rz, Rx, Ry}`.
    TrappedIon,
}

/// Hardware quantum processor coupling graph and native gate set description.
#[derive(Debug, Clone)]
pub struct DeviceTarget {
    pub name: String,
    pub num_qubits: usize,
    pub basis: NativeBasis,
    /// Undirected physical coupling edges `(p0, p1)`.
    pub edges: Vec<(usize, usize)>,
}

impl DeviceTarget {
    /// Linear nearest-neighbor chain `0 - 1 - 2 - ... - (n-1)`.
    pub fn linear_chain(n: usize) -> Self {
        let edges = (0..n.saturating_sub(1)).map(|i| (i, i + 1)).collect();
        Self {
            name: format!("linear-{}", n),
            num_qubits: n,
            basis: NativeBasis::CxRzRxRy,
            edges,
        }
    }

    /// 2D grid topology `rows x cols`.
    pub fn grid(rows: usize, cols: usize) -> Self {
        let mut edges = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let id = r * cols + c;
                if c + 1 < cols {
                    edges.push((id, id + 1));
                }
                if r + 1 < rows {
                    edges.push((id, id + cols));
                }
            }
        }
        Self {
            name: format!("grid-{}x{}", rows, cols),
            num_qubits: rows * cols,
            basis: NativeBasis::CxRzRxRy,
            edges,
        }
    }

    /// Quantinuum-style all-to-all trapped-ion processor.
    pub fn all_to_all(n: usize) -> Self {
        let mut edges = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                edges.push((i, j));
            }
        }
        Self {
            name: format!("all-to-all-{}", n),
            num_qubits: n,
            basis: NativeBasis::TrappedIon,
            edges,
        }
    }

    pub fn are_adjacent(&self, a: usize, b: usize) -> bool {
        self.edges
            .iter()
            .any(|&(u, v)| (u == a && v == b) || (u == b && v == a))
    }

    /// Computes all-pairs shortest path distance matrix via Floyd-Warshall.
    pub fn distance_matrix(&self) -> Vec<Vec<usize>> {
        let n = self.num_qubits;
        let inf = usize::MAX / 4;
        let mut dist = vec![vec![inf; n]; n];
        for (i, row) in dist.iter_mut().enumerate().take(n) {
            row[i] = 0;
        }
        for &(u, v) in &self.edges {
            if u < n && v < n {
                dist[u][v] = 1;
                dist[v][u] = 1;
            }
        }
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    let cand = dist[i][k].saturating_add(dist[k][j]);
                    if cand < dist[i][j] {
                        dist[i][j] = cand;
                    }
                }
            }
        }
        dist
    }
}

/// Result of hardware transpilation (basis translation + SABRE qubit routing).
#[derive(Debug, Clone)]
pub struct TranspileResult {
    pub stmts: Vec<MirStmt>,
    /// Final mapping from logical [`QubitWire`] to physical hardware qubit index `phys[p]`.
    pub final_layout: BTreeMap<QubitWire, usize>,
    pub inserted_swaps: usize,
    pub total_two_qubit_gates: usize,
}

/// Translates any flattened MIR gate sequence into the target device's native basis gate set.
pub fn translate_to_basis(stmts: &[MirStmt], basis: NativeBasis) -> Vec<MirStmt> {
    let flat = flatten_conjugates(stmts);
    let mc = decompose_multi_controlled(&flat);
    if basis == NativeBasis::CliffordT {
        return qgo_opt::synthesize_clifford_t(&mc, 1e-10);
    }

    let mut out = Vec::with_capacity(mc.len() * 2);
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

    for stmt in mc {
        match stmt {
            MirStmt::Gate {
                kind: MirGateKind::X,
                controls,
                targets,
            } if controls.len() == 2 && targets.len() == 1 => {
                // Decompose CCX into {H, T, Tdg, CX} then lower 1q gates to Rz/Ry/Rx
                let ct = qgo_opt::synthesize_clifford_t(
                    &[MirStmt::Gate {
                        kind: MirGateKind::X,
                        controls,
                        targets,
                    }],
                    1e-12,
                );
                out.extend(translate_to_basis(&ct, basis));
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
                kind,
                controls,
                targets,
            } if controls.is_empty() && targets.len() == 1 => {
                let t = targets[0].clone();
                match kind {
                    MirGateKind::H => {
                        // H = Rz(pi) * Ry(pi/2) (up to global phase)
                        out.push(g1(MirGateKind::Ry(FRAC_PI_2), t.clone()));
                        out.push(g1(MirGateKind::Rz(PI), t));
                    }
                    MirGateKind::X => out.push(g1(MirGateKind::Rx(PI), t)),
                    MirGateKind::Y => out.push(g1(MirGateKind::Ry(PI), t)),
                    MirGateKind::Z => out.push(g1(MirGateKind::Rz(PI), t)),
                    MirGateKind::S => out.push(g1(MirGateKind::Rz(FRAC_PI_2), t)),
                    MirGateKind::Sdg => out.push(g1(MirGateKind::Rz(-FRAC_PI_2), t)),
                    MirGateKind::T => out.push(g1(MirGateKind::Rz(FRAC_PI_4), t)),
                    MirGateKind::Tdg => out.push(g1(MirGateKind::Rz(-FRAC_PI_4), t)),
                    MirGateKind::Phase(theta) => out.push(g1(MirGateKind::Rz(theta), t)),
                    other => out.push(g1(other, t)),
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Transpiles and routes a MIR statement sequence onto a target [`DeviceTarget`] using
/// SABRE-inspired lookahead SWAP routing so every 2-qubit gate executes on physically adjacent qubits.
pub fn transpile_circuit(stmts: &[MirStmt], device: &DeviceTarget) -> Result<TranspileResult, String> {
    let basis_stmts = translate_to_basis(stmts, device.basis);

    // Collect logical wires in deterministic order
    let mut logical_wires: Vec<QubitWire> = Vec::new();
    let mut seen: HashSet<QubitWire> = HashSet::new();
    for s in &basis_stmts {
        match s {
            MirStmt::QAlloc { reg, size, .. } => {
                for i in 0..(*size).max(1) {
                    let w = QubitWire::new(reg.clone(), i);
                    if seen.insert(w.clone()) {
                        logical_wires.push(w);
                    }
                }
            }
            MirStmt::Gate { controls, targets, .. } => {
                for w in controls.iter().chain(targets.iter()) {
                    if seen.insert(w.clone()) {
                        logical_wires.push(w.clone());
                    }
                }
            }
            MirStmt::Measure { qubit, .. } | MirStmt::Reset { qubit } => {
                if seen.insert(qubit.clone()) {
                    logical_wires.push(qubit.clone());
                }
            }
            _ => {}
        }
    }

    logical_wires.sort();

    if logical_wires.len() > device.num_qubits {
        return Err(format!(
            "circuit requires {} qubits but target device `{}` has only {} physical qubits",
            logical_wires.len(),
            device.name,
            device.num_qubits
        ));
    }

    let dist = device.distance_matrix();

    // Initial trivial layout: logical_wires[i] -> physical qubit i
    let mut log_to_phys: HashMap<QubitWire, usize> = HashMap::new();
    let mut phys_to_log: Vec<Option<QubitWire>> = vec![None; device.num_qubits];
    for (i, w) in logical_wires.iter().enumerate() {
        log_to_phys.insert(w.clone(), i);
        phys_to_log[i] = Some(w.clone());
    }

    let mut routed: Vec<MirStmt> = Vec::with_capacity(basis_stmts.len());
    routed.push(MirStmt::QAlloc {
        reg: "phys".to_owned(),
        size: logical_wires.len().max(1),
        is_ancilla: false,
    });

    let mut inserted_swaps = 0usize;
    let mut total_two_qubit_gates = 0usize;

    for (stmt_idx, stmt) in basis_stmts.iter().enumerate() {
        match stmt {
            MirStmt::QAlloc { .. } | MirStmt::QFree { .. } => {}
            MirStmt::Gate {
                kind,
                controls,
                targets,
            } => {
                if controls.is_empty() && targets.len() == 1 {
                    let p = log_to_phys[&targets[0]];
                    routed.push(MirStmt::Gate {
                        kind: kind.clone(),
                        controls: vec![],
                        targets: vec![QubitWire::new("phys", p)],
                    });
                } else if controls.len() == 1 && targets.len() == 1 {
                    let c_log = &controls[0];
                    let t_log = &targets[0];

                    // SABRE heuristic routing loop until `log_to_phys[c_log]` and `log_to_phys[t_log]` are adjacent!
                    let mut guard = 0usize;
                    while !device.are_adjacent(log_to_phys[c_log], log_to_phys[t_log]) {
                        guard += 1;
                        if guard > device.num_qubits * device.num_qubits + 16 {
                            return Err(format!(
                                "SABRE routing failed: coupling graph of `{}` may be disconnected",
                                device.name
                            ));
                        }
                        let pc = log_to_phys[c_log];
                        let pt = log_to_phys[t_log];

                        // Collect lookahead 2-qubit gates (next 6 gates)
                        let lookahead: Vec<(&QubitWire, &QubitWire)> = basis_stmts[stmt_idx + 1..]
                            .iter()
                            .filter_map(|s| match s {
                                MirStmt::Gate { controls: cs, targets: ts, .. }
                                    if cs.len() == 1 && ts.len() == 1 =>
                                {
                                    Some((&cs[0], &ts[0]))
                                }
                                _ => None,
                            })
                            .take(6)
                            .collect();

                        // Evaluate candidate SWAP edges incident to `pc` or `pt`
                        let mut best_edge: Option<(usize, usize)> = None;
                        let mut best_score = f64::INFINITY;
                        for &(u, v) in &device.edges {
                            if u != pc && v != pc && u != pt && v != pt {
                                continue;
                            }
                            let map_after = |p: usize| {
                                if p == u {
                                    v
                                } else if p == v {
                                    u
                                } else {
                                    p
                                }
                            };
                            let new_pc = map_after(pc);
                            let new_pt = map_after(pt);
                            let mut score = dist[new_pc][new_pt] as f64;
                            if !lookahead.is_empty() {
                                let ext: f64 = lookahead
                                    .iter()
                                    .map(|(lc, lt)| {
                                        let a = map_after(log_to_phys[lc]);
                                        let b = map_after(log_to_phys[lt]);
                                        dist[a][b] as f64
                                    })
                                    .sum();
                                score += 0.35 * (ext / lookahead.len() as f64);
                            }
                            if score < best_score {
                                best_score = score;
                                best_edge = Some((u, v));
                            }
                        }

                        let (u, v) = best_edge.ok_or_else(|| {
                            format!("no candidate SWAP edge found on device `{}`", device.name)
                        })?;

                        // Emit SWAP(phys[u], phys[v]) decomposed into 3 native CX gates
                        let pu = QubitWire::new("phys", u);
                        let pv = QubitWire::new("phys", v);
                        routed.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![pu.clone()], targets: vec![pv.clone()] });
                        routed.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![pv.clone()], targets: vec![pu.clone()] });
                        routed.push(MirStmt::Gate { kind: MirGateKind::X, controls: vec![pu], targets: vec![pv] });
                        inserted_swaps += 1;
                        total_two_qubit_gates += 3;

                        // Update logical <-> physical maps
                        let lu = phys_to_log[u].clone();
                        let lv = phys_to_log[v].clone();
                        phys_to_log[u] = lv.clone();
                        phys_to_log[v] = lu.clone();
                        if let Some(w) = lu {
                            log_to_phys.insert(w, v);
                        }
                        if let Some(w) = lv {
                            log_to_phys.insert(w, u);
                        }
                    }

                    let pc = log_to_phys[c_log];
                    let pt = log_to_phys[t_log];
                    routed.push(MirStmt::Gate {
                        kind: kind.clone(),
                        controls: vec![QubitWire::new("phys", pc)],
                        targets: vec![QubitWire::new("phys", pt)],
                    });
                    total_two_qubit_gates += 1;
                }
            }
            MirStmt::Measure { qubit, dst_var } => {
                let p = log_to_phys[qubit];
                routed.push(MirStmt::Measure {
                    qubit: QubitWire::new("phys", p),
                    dst_var: dst_var.clone(),
                });
            }
            MirStmt::Reset { qubit } => {
                let p = log_to_phys[qubit];
                routed.push(MirStmt::Reset {
                    qubit: QubitWire::new("phys", p),
                });
            }
            other => routed.push(other.clone()),
        }
    }

    let final_layout: BTreeMap<QubitWire, usize> = log_to_phys.into_iter().collect();
    Ok(TranspileResult {
        stmts: routed,
        final_layout,
        inserted_swaps,
        total_two_qubit_gates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sabre_routing_on_linear_chain_satisfies_connectivity() {
        // GHZ + long-range CX(q[0], q[3]) on a 4-qubit linear chain 0-1-2-3
        let stmts = vec![
            MirStmt::Gate { kind: MirGateKind::H, controls: vec![], targets: vec![QubitWire::new("q", 0)] },
            MirStmt::Gate { kind: MirGateKind::X, controls: vec![QubitWire::new("q", 0)], targets: vec![QubitWire::new("q", 3)] },
            MirStmt::Gate { kind: MirGateKind::X, controls: vec![QubitWire::new("q", 3)], targets: vec![QubitWire::new("q", 1)] },
            MirStmt::Gate { kind: MirGateKind::X, controls: vec![QubitWire::new("q", 1)], targets: vec![QubitWire::new("q", 2)] },
        ];
        let device = DeviceTarget::linear_chain(4);
        let res = transpile_circuit(&stmts, &device).expect("routing succeeds");
        assert!(res.inserted_swaps >= 2);
        // Verify EVERY 2-qubit gate in the routed circuit acts on physically adjacent qubits!
        for s in &res.stmts {
            if let MirStmt::Gate { controls, targets, .. } = s {
                if controls.len() == 1 && targets.len() == 1 {
                    assert!(
                        device.are_adjacent(controls[0].index, targets[0].index),
                        "2-qubit gate on non-adjacent physical qubits ({}, {})!",
                        controls[0].index,
                        targets[0].index
                    );
                }
            }
        }
    }
}
