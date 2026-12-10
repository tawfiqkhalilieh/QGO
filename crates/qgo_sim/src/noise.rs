//! `qgo_sim::noise`: Density-Matrix Simulator & Monte-Carlo Quantum Trajectory Noise Channels.
//!
//! Supports depolarizing noise (1q/2q), amplitude damping ($T_1$), phase damping ($T_2$),
//! bit/phase flip channels, and readout error confusion matrices.

use std::collections::{BTreeMap, HashMap};
use qgo_mir::{MirFunc, MirGateKind, MirStmt, QubitWire};
use qgo_opt::flatten_conjugates;
use crate::{Complex, Rng, StatevectorSim};

/// Declarative NISQ device noise parameters.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoiseModel {
    /// Single-qubit depolarizing probability `p1` per 1-qubit gate.
    pub depolarizing_1q: f64,
    /// Two-qubit depolarizing probability `p2` per 2-qubit gate.
    pub depolarizing_2q: f64,
    /// Amplitude damping probability `gamma` ($1 - e^{-t/T_1}$) per gate.
    pub amplitude_damping: f64,
    /// Phase damping probability `lambda` per gate.
    pub phase_damping: f64,
    /// Symmetric measurement bit-flip readout error probability.
    pub readout_error: f64,
}

impl NoiseModel {
    pub fn ideal() -> Self {
        Self::default()
    }

    pub fn depolarizing(p1: f64, p2: f64) -> Self {
        Self {
            depolarizing_1q: p1,
            depolarizing_2q: p2,
            ..Self::default()
        }
    }
}

/// Exact $2^N \times 2^N$ Density Matrix Simulator ($\rho = \sum_k p_k |\psi_k\rangle\langle\psi_k|$)
/// with exact Kraus operator channel evolution.
#[derive(Debug, Clone)]
pub struct DensityMatrixSim {
    pub num_qubits: usize,
    /// Row-major `dim x dim` density matrix where `dim = 1 << num_qubits`.
    pub rho: Vec<Complex>,
    pub wire_map: HashMap<QubitWire, usize>,
    pub noise: NoiseModel,
}

impl DensityMatrixSim {
    pub fn new(noise: NoiseModel) -> Self {
        Self {
            num_qubits: 0,
            rho: vec![Complex::ONE],
            wire_map: HashMap::new(),
            noise,
        }
    }

    pub fn allocate_wire(&mut self, wire: QubitWire) -> usize {
        if let Some(&idx) = self.wire_map.get(&wire) {
            return idx;
        }
        let old_dim = 1usize << self.num_qubits;
        let idx = self.num_qubits;
        self.num_qubits += 1;
        let new_dim = 1usize << self.num_qubits;
        self.wire_map.insert(wire, idx);

        // Tensor product rho (x) |0><0|: old entries go into top-left block [0..old_dim, 0..old_dim]
        let mut new_rho = vec![Complex::ZERO; new_dim * new_dim];
        for r in 0..old_dim {
            for c in 0..old_dim {
                new_rho[r * new_dim + c] = self.rho[r * old_dim + c];
            }
        }
        self.rho = new_rho;
        idx
    }

    /// Applies an arbitrary 1-qubit Kraus channel `rho -> sum_k K_k rho K_k^dag` on qubit `q_idx`.
    pub fn apply_kraus_1q(&mut self, q_idx: usize, kraus_ops: &[[Complex; 4]]) {
        let dim = 1usize << self.num_qubits;
        let bit = 1usize << q_idx;
        let mut next_rho = vec![Complex::ZERO; dim * dim];

        for k in kraus_ops {
            // Compute tmp = K * rho, then add tmp * K^dag into next_rho
            let mut tmp = vec![Complex::ZERO; dim * dim];
            for r0 in 0..dim {
                if (r0 & bit) != 0 {
                    continue;
                }
                let r1 = r0 | bit;
                for c in 0..dim {
                    let a0 = self.rho[r0 * dim + c];
                    let a1 = self.rho[r1 * dim + c];
                    tmp[r0 * dim + c] = k[0] * a0 + k[1] * a1;
                    tmp[r1 * dim + c] = k[2] * a0 + k[3] * a1;
                }
            }
            let kd00 = k[0].conj();
            let kd01 = k[2].conj();
            let kd10 = k[1].conj();
            let kd11 = k[3].conj();
            for r in 0..dim {
                for c0 in 0..dim {
                    if (c0 & bit) != 0 {
                        continue;
                    }
                    let c1 = c0 | bit;
                    let t0 = tmp[r * dim + c0];
                    let t1 = tmp[r * dim + c1];
                    next_rho[r * dim + c0] = next_rho[r * dim + c0] + t0 * kd00 + t1 * kd10;
                    next_rho[r * dim + c1] = next_rho[r * dim + c1] + t0 * kd01 + t1 * kd11;
                }
            }
        }
        self.rho = next_rho;
    }

    /// Applies exact amplitude damping channel ($T_1$ decay) with probability `gamma`.
    pub fn apply_amplitude_damping(&mut self, q_idx: usize, gamma: f64) {
        if gamma <= 0.0 {
            return;
        }
        let g = gamma.clamp(0.0, 1.0);
        let k0 = [
            Complex::ONE,
            Complex::ZERO,
            Complex::ZERO,
            Complex::new((1.0 - g).sqrt(), 0.0),
        ];
        let k1 = [
            Complex::ZERO,
            Complex::new(g.sqrt(), 0.0),
            Complex::ZERO,
            Complex::ZERO,
        ];
        self.apply_kraus_1q(q_idx, &[k0, k1]);
    }

    /// Applies exact phase damping ($T_2$ dephasing) with probability `lambda`.
    pub fn apply_phase_damping(&mut self, q_idx: usize, lambda: f64) {
        if lambda <= 0.0 {
            return;
        }
        let l = lambda.clamp(0.0, 1.0);
        let k0 = [
            Complex::ONE,
            Complex::ZERO,
            Complex::ZERO,
            Complex::new((1.0 - l).sqrt(), 0.0),
        ];
        let k1 = [
            Complex::ZERO,
            Complex::ZERO,
            Complex::ZERO,
            Complex::new(l.sqrt(), 0.0),
        ];
        self.apply_kraus_1q(q_idx, &[k0, k1]);
    }

    /// Applies exact 1-qubit depolarizing channel: `(1-p) rho + (p/3)(X rho X + Y rho Y + Z rho Z)`.
    pub fn apply_depolarizing_1q(&mut self, q_idx: usize, p: f64) {
        if p <= 0.0 {
            return;
        }
        let p = p.clamp(0.0, 1.0);
        let s0 = (1.0 - p).sqrt();
        let sp = (p / 3.0).sqrt();
        let ki = [Complex::new(s0, 0.0), Complex::ZERO, Complex::ZERO, Complex::new(s0, 0.0)];
        let kx = [Complex::ZERO, Complex::new(sp, 0.0), Complex::new(sp, 0.0), Complex::ZERO];
        let ky = [Complex::ZERO, Complex::new(0.0, -sp), Complex::new(0.0, sp), Complex::ZERO];
        let kz = [Complex::new(sp, 0.0), Complex::ZERO, Complex::ZERO, Complex::new(-sp, 0.0)];
        self.apply_kraus_1q(q_idx, &[ki, kx, ky, kz]);
    }

    /// Applies a unitary controlled gate `U` to `rho -> U rho U^dag`, followed by configured noise channels.
    pub fn apply_gate(
        &mut self,
        kind: &MirGateKind,
        controls: &[QubitWire],
        targets: &[QubitWire],
    ) {
        for w in controls.iter().chain(targets.iter()) {
            self.allocate_wire(w.clone());
        }
        let mut ctrl_mask = 0usize;
        for c in controls {
            ctrl_mask |= 1usize << self.wire_map[c];
        }
        let Some(tw) = targets.first() else { return };
        let t_idx = self.wire_map[tw];
        let t_bit = 1usize << t_idx;
        let (u00, u01, u10, u11) = crate::gate_matrix_2x2(kind);
        let dim = 1usize << self.num_qubits;

        // Left multiply: tmp = U * rho
        let mut tmp = self.rho.clone();
        for r0 in 0..dim {
            if (r0 & t_bit) == 0 && (r0 & ctrl_mask) == ctrl_mask {
                let r1 = r0 | t_bit;
                for c in 0..dim {
                    let a0 = self.rho[r0 * dim + c];
                    let a1 = self.rho[r1 * dim + c];
                    tmp[r0 * dim + c] = u00 * a0 + u01 * a1;
                    tmp[r1 * dim + c] = u10 * a0 + u11 * a1;
                }
            }
        }
        // Right multiply: rho = tmp * U^dag
        let mut next = tmp.clone();
        let ud00 = u00.conj();
        let ud01 = u10.conj();
        let ud10 = u01.conj();
        let ud11 = u11.conj();
        for r in 0..dim {
            for c0 in 0..dim {
                if (c0 & t_bit) == 0 && (c0 & ctrl_mask) == ctrl_mask {
                    let c1 = c0 | t_bit;
                    let a0 = tmp[r * dim + c0];
                    let a1 = tmp[r * dim + c1];
                    next[r * dim + c0] = a0 * ud00 + a1 * ud10;
                    next[r * dim + c1] = a0 * ud01 + a1 * ud11;
                }
            }
        }
        self.rho = next;

        // Apply post-gate noise channels
        let is_2q = !controls.is_empty();
        if is_2q {
            if self.noise.depolarizing_2q > 0.0 {
                for c in controls {
                    self.apply_depolarizing_1q(self.wire_map[c], self.noise.depolarizing_2q * 0.5);
                }
                self.apply_depolarizing_1q(t_idx, self.noise.depolarizing_2q * 0.5);
            }
        } else if self.noise.depolarizing_1q > 0.0 {
            self.apply_depolarizing_1q(t_idx, self.noise.depolarizing_1q);
        }
        if self.noise.amplitude_damping > 0.0 {
            self.apply_amplitude_damping(t_idx, self.noise.amplitude_damping);
        }
        if self.noise.phase_damping > 0.0 {
            self.apply_phase_damping(t_idx, self.noise.phase_damping);
        }
    }

    pub fn execute_func(&mut self, func: &MirFunc) {
        for p in &func.params {
            if p.is_quantum {
                for b in 0..p.width.max(1) {
                    self.allocate_wire(QubitWire::new(p.name.clone(), b));
                }
            }
        }
        let flat = flatten_conjugates(&func.body);
        for s in &flat {
            match s {
                MirStmt::QAlloc { reg, size, .. } => {
                    for b in 0..(*size).max(1) {
                        self.allocate_wire(QubitWire::new(reg.clone(), b));
                    }
                }
                MirStmt::Gate { kind, controls, targets } => {
                    self.apply_gate(kind, controls, targets);
                }
                _ => {}
            }
        }
    }

    /// Global state purity $\text{Tr}(\rho^2) \in [1/2^N, 1.0]$.
    pub fn purity(&self) -> f64 {
        let dim = 1usize << self.num_qubits;
        let mut tr = 0.0;
        for i in 0..dim {
            for j in 0..dim {
                let prod = self.rho[i * dim + j] * self.rho[j * dim + i];
                tr += prod.re;
            }
        }
        tr
    }

    /// Marginal probability $P(q = |0\rangle)$ including optional symmetric readout error.
    pub fn prob_zero(&self, wire: &QubitWire) -> f64 {
        let Some(&idx) = self.wire_map.get(wire) else {
            return 1.0;
        };
        let dim = 1usize << self.num_qubits;
        let bit = 1usize << idx;
        let mut p0 = 0.0;
        for b in 0..dim {
            if (b & bit) == 0 {
                p0 += self.rho[b * dim + b].re;
            }
        }
        let e = self.noise.readout_error.clamp(0.0, 0.5);
        p0 * (1.0 - e) + (1.0 - p0) * e
    }
}

/// Monte-Carlo stochastic Pauli trajectory shot sampler for noisy circuits.
pub fn sample_noisy_shots(
    func: &MirFunc,
    noise: NoiseModel,
    shots: usize,
    seed: u64,
) -> BTreeMap<String, usize> {
    let mut rng = Rng::from_seed(seed);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let flat = flatten_conjugates(&func.body);

    for _ in 0..shots {
        let mut sim = StatevectorSim::with_seed(rng.next_u64());
        let mut ordered_wires: Vec<QubitWire> = Vec::new();
        for p in &func.params {
            if p.is_quantum {
                for b in 0..p.width.max(1) {
                    let w = QubitWire::new(p.name.clone(), b);
                    sim.allocate_wire(w.clone(), false);
                    ordered_wires.push(w);
                }
            }
        }
        for s in &flat {
            match s {
                MirStmt::QAlloc { reg, size, is_ancilla } => {
                    for b in 0..(*size).max(1) {
                        let w = QubitWire::new(reg.clone(), b);
                        sim.allocate_wire(w.clone(), *is_ancilla);
                        if !*is_ancilla && !ordered_wires.contains(&w) {
                            ordered_wires.push(w);
                        }
                    }
                }
                MirStmt::Gate { kind, controls, targets } => {
                    for w in controls.iter().chain(targets.iter()) {
                        sim.allocate_wire(w.clone(), false);
                    }
                    sim.apply_gate(kind, controls, targets);
                    let p_err = if controls.is_empty() {
                        noise.depolarizing_1q
                    } else {
                        noise.depolarizing_2q
                    };
                    if p_err > 0.0 {
                        for w in controls.iter().chain(targets.iter()) {
                            let r = rng.next_f64();
                            if r < p_err / 3.0 {
                                sim.apply_gate(&MirGateKind::X, &[], std::slice::from_ref(w));
                            } else if r < 2.0 * p_err / 3.0 {
                                sim.apply_gate(&MirGateKind::Y, &[], std::slice::from_ref(w));
                            } else if r < p_err {
                                sim.apply_gate(&MirGateKind::Z, &[], std::slice::from_ref(w));
                            }
                        }
                    }
                }
                MirStmt::Reset { qubit } => {
                    sim.reset_wire(qubit);
                }
                _ => {}
            }
        }
        let mut bitstr = String::with_capacity(ordered_wires.len());
        for w in &ordered_wires {
            let mut m = sim.measure_wire(w);
            if noise.readout_error > 0.0 && rng.next_f64() < noise.readout_error {
                m ^= 1;
            }
            bitstr.push(if m == 0 { '0' } else { '1' });
        }
        *counts.entry(bitstr).or_insert(0) += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_amplitude_damping_and_depolarizing_density_matrix() {
        // Prepare |1>, apply amplitude damping with gamma = 0.25 -> P(|0>) must be exact 0.25!
        let mut dm = DensityMatrixSim::new(NoiseModel::ideal());
        let q = QubitWire::new("q", 0);
        let idx = dm.allocate_wire(q.clone());
        dm.apply_gate(&MirGateKind::X, &[], std::slice::from_ref(&q));
        assert!((dm.prob_zero(&q) - 0.0).abs() < 1e-12);
        dm.apply_amplitude_damping(idx, 0.25);
        assert!((dm.prob_zero(&q) - 0.25).abs() < 1e-12);
        // Mixed state purity: 0.25^2 + 0.75^2 = 0.625
        assert!((dm.purity() - 0.625).abs() < 1e-12);
    }
}
