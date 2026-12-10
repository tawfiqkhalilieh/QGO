//! Bit-Packed Aaronson-Gottesman CHP Stabilizer Tableau Simulator (`StabilizerSim`).
//! Uses `u64` word-level bit-packing for $64\times$ memory compression and word-parallel
//! symplectic row operations, supporting 1,000+ qubit Clifford & QEC circuits with seeded
//! Born-rule measurement sampling and Pauli noise injection.

use std::collections::HashMap;
use qgo_mir::{MirFunc, MirGateKind, MirStmt, QubitWire};
use qgo_opt::flatten_conjugates;
use crate::{MeasureMode, Rng};

#[inline]
fn words_for(n: usize) -> usize {
    n.div_ceil(64)
}

#[inline]
fn get_bit(row: &[u64], col: usize) -> bool {
    ((row[col >> 6] >> (col & 63)) & 1) != 0
}

#[inline]
fn set_bit(row: &mut [u64], col: usize, val: bool) {
    let w = col >> 6;
    let mask = 1u64 << (col & 63);
    if val {
        row[w] |= mask;
    } else {
        row[w] &= !mask;
    }
}

#[inline]
fn xor_bit(row: &mut [u64], col: usize, val: bool) {
    if val {
        row[col >> 6] ^= 1u64 << (col & 63);
    }
}

#[derive(Debug, Clone)]
pub struct StabilizerSim {
    pub num_qubits: usize,
    pub words: usize,
    /// `2 * n` bit-packed rows of `words` u64s. Rows `0..n` = destabilizers, `n..2n` = stabilizers.
    pub x: Vec<Vec<u64>>,
    pub z: Vec<Vec<u64>>,
    /// `2 * n` phase bits (`false` = +1, `true` = -1).
    pub r: Vec<bool>,
    pub wire_map: HashMap<QubitWire, usize>,
    pub classical_vars: HashMap<String, i64>,
    pub ancilla_wires: Vec<QubitWire>,
    pub free_qubit_pool: Vec<usize>,
    pub recycled_qubit_count: usize,
    pub measure_mode: MeasureMode,
    pub rng: Rng,
}

impl StabilizerSim {
    pub fn new() -> Self {
        Self {
            num_qubits: 0,
            words: 0,
            x: Vec::new(),
            z: Vec::new(),
            r: Vec::new(),
            wire_map: HashMap::new(),
            classical_vars: HashMap::new(),
            ancilla_wires: Vec::new(),
            free_qubit_pool: Vec::new(),
            recycled_qubit_count: 0,
            measure_mode: MeasureMode::Deterministic,
            rng: Rng::from_seed(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn with_seed(seed: u64) -> Self {
        let mut s = Self::new();
        s.measure_mode = MeasureMode::Sample;
        s.rng = Rng::from_seed(seed);
        s
    }

    /// Pre-allocates an `n`-qubit stabilizer tableau in $|0\dots 0\rangle$ in $O(n^2 / 64)$ time.
    pub fn with_qubits(n: usize) -> Self {
        let w = words_for(n);
        let mut x = vec![vec![0u64; w]; 2 * n];
        let mut z = vec![vec![0u64; w]; 2 * n];
        for i in 0..n {
            set_bit(&mut x[i], i, true);
            set_bit(&mut z[n + i], i, true);
        }
        Self {
            num_qubits: n,
            words: w,
            x,
            z,
            r: vec![false; 2 * n],
            wire_map: HashMap::new(),
            classical_vars: HashMap::new(),
            ancilla_wires: Vec::new(),
            free_qubit_pool: Vec::new(),
            recycled_qubit_count: 0,
            measure_mode: MeasureMode::Deterministic,
            rng: Rng::from_seed(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub fn allocate_wire(&mut self, wire: QubitWire, is_ancilla: bool) -> usize {
        if let Some(&idx) = self.wire_map.get(&wire) {
            return idx;
        }
        if is_ancilla && !self.ancilla_wires.contains(&wire) {
            self.ancilla_wires.push(wire.clone());
        }
        if let Some(recycled_idx) = self.free_qubit_pool.pop() {
            self.wire_map.insert(wire, recycled_idx);
            self.recycled_qubit_count += 1;
            return recycled_idx;
        }
        let old_n = self.num_qubits;
        let new_n = old_n + 1;
        let new_w = words_for(new_n);
        self.num_qubits = new_n;
        self.wire_map.insert(wire, old_n);

        if new_w > self.words {
            for row in &mut self.x {
                row.resize(new_w, 0u64);
            }
            for row in &mut self.z {
                row.resize(new_w, 0u64);
            }
            self.words = new_w;
        }

        let mut new_destab_x = vec![0u64; new_w];
        set_bit(&mut new_destab_x, old_n, true);
        let new_destab_z = vec![0u64; new_w];
        self.x.insert(old_n, new_destab_x);
        self.z.insert(old_n, new_destab_z);
        self.r.insert(old_n, false);

        let new_stab_x = vec![0u64; new_w];
        let mut new_stab_z = vec![0u64; new_w];
        set_bit(&mut new_stab_z, old_n, true);
        self.x.push(new_stab_x);
        self.z.push(new_stab_z);
        self.r.push(false);

        old_n
    }

    pub fn execute_func(&mut self, func: &MirFunc) {
        for p in &func.params {
            if p.is_quantum {
                for b in 0..p.width.max(1) {
                    self.allocate_wire(QubitWire::new(p.name.clone(), b), false);
                }
            }
        }
        let flat = flatten_conjugates(&func.body);
        self.execute_stmts(&flat);
    }

    pub fn is_clifford_func(func: &MirFunc) -> bool {
        let flat = flatten_conjugates(&func.body);
        Self::are_stmts_clifford(&flat)
    }

    fn are_stmts_clifford(stmts: &[MirStmt]) -> bool {
        for stmt in stmts {
            match stmt {
                MirStmt::Gate { kind, controls, .. } => {
                    let ok = matches!(
                        (kind, controls.len()),
                        (
                            MirGateKind::H
                                | MirGateKind::S
                                | MirGateKind::Sdg
                                | MirGateKind::X
                                | MirGateKind::Y
                                | MirGateKind::Z
                                | MirGateKind::Swap,
                            0,
                        ) | (MirGateKind::X | MirGateKind::Z, 1)
                    );
                    if !ok {
                        return false;
                    }
                }
                MirStmt::ClassicalIf { then_body, else_body, .. } => {
                    if !Self::are_stmts_clifford(then_body) || !Self::are_stmts_clifford(else_body) {
                        return false;
                    }
                }
                MirStmt::While { body, .. } => {
                    if !Self::are_stmts_clifford(body) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    pub fn execute_stmts(&mut self, stmts: &[MirStmt]) {
        for stmt in stmts {
            match stmt {
                MirStmt::QAlloc { reg, size, is_ancilla } => {
                    for b in 0..(*size).max(1) {
                        self.allocate_wire(QubitWire::new(reg.clone(), b), *is_ancilla);
                    }
                }
                MirStmt::QFree { reg, size } => {
                    for b in 0..*size {
                        let w = QubitWire::new(reg.clone(), b);
                        let p0 = self.prob_zero(&w);
                        assert!(
                            (1.0 - p0).abs() < 1e-12,
                            "StabilizerSim: ancilla wire {} not uncomputed to |0>! P(0) = {}",
                            w,
                            p0
                        );
                        if let Some(idx) = self.wire_map.remove(&w) {
                            if !self.free_qubit_pool.contains(&idx) {
                                self.free_qubit_pool.push(idx);
                            }
                        }
                    }
                }
                MirStmt::Gate { kind, controls, targets } => {
                    for c in controls {
                        self.allocate_wire(c.clone(), false);
                    }
                    for t in targets {
                        self.allocate_wire(t.clone(), false);
                    }
                    self.apply_gate(kind, controls, targets);
                }
                MirStmt::Measure { qubit, dst_var } => {
                    self.allocate_wire(qubit.clone(), false);
                    let outcome = self.measure(qubit);
                    self.classical_vars.insert(dst_var.clone(), outcome as i64);
                }
                MirStmt::Reset { qubit } => {
                    self.allocate_wire(qubit.clone(), false);
                    self.reset(qubit);
                }
                MirStmt::ClassicalIf { cond_var, then_body, else_body } => {
                    let v = self.classical_vars.get(cond_var).copied().unwrap_or(0);
                    if v != 0 {
                        self.execute_stmts(then_body);
                    } else {
                        self.execute_stmts(else_body);
                    }
                }
                MirStmt::While { cond_var, body } => {
                    let mut guard = 0;
                    while self.classical_vars.get(cond_var).copied().unwrap_or(0) != 0 && guard < 64 {
                        self.execute_stmts(body);
                        guard += 1;
                    }
                }
                _ => {}
            }
        }
    }

    pub fn h(&mut self, a: usize) {
        let rows = 2 * self.num_qubits;
        for i in 0..rows {
            let xa = get_bit(&self.x[i], a);
            let za = get_bit(&self.z[i], a);
            self.r[i] ^= xa & za;
            set_bit(&mut self.x[i], a, za);
            set_bit(&mut self.z[i], a, xa);
        }
    }

    pub fn s(&mut self, a: usize) {
        let rows = 2 * self.num_qubits;
        for i in 0..rows {
            let xa = get_bit(&self.x[i], a);
            let za = get_bit(&self.z[i], a);
            self.r[i] ^= xa & za;
            xor_bit(&mut self.z[i], a, xa);
        }
    }

    pub fn sdg(&mut self, a: usize) {
        let rows = 2 * self.num_qubits;
        for i in 0..rows {
            let xa = get_bit(&self.x[i], a);
            let za = get_bit(&self.z[i], a);
            self.r[i] ^= xa & !za;
            xor_bit(&mut self.z[i], a, xa);
        }
    }

    pub fn x_gate(&mut self, a: usize) {
        let rows = 2 * self.num_qubits;
        for i in 0..rows {
            self.r[i] ^= get_bit(&self.z[i], a);
        }
    }

    pub fn z_gate(&mut self, a: usize) {
        let rows = 2 * self.num_qubits;
        for i in 0..rows {
            self.r[i] ^= get_bit(&self.x[i], a);
        }
    }

    pub fn y_gate(&mut self, a: usize) {
        let rows = 2 * self.num_qubits;
        for i in 0..rows {
            self.r[i] ^= get_bit(&self.x[i], a) ^ get_bit(&self.z[i], a);
        }
    }

    pub fn cx(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let rows = 2 * self.num_qubits;
        for i in 0..rows {
            let xa = get_bit(&self.x[i], a);
            let za = get_bit(&self.z[i], a);
            let xb = get_bit(&self.x[i], b);
            let zb = get_bit(&self.z[i], b);
            self.r[i] ^= xa & zb & (xb ^ za ^ true);
            xor_bit(&mut self.x[i], b, xa);
            xor_bit(&mut self.z[i], a, zb);
        }
    }

    pub fn swap(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        self.cx(a, b);
        self.cx(b, a);
        self.cx(a, b);
    }

    /// Injects stochastic single-qubit depolarizing Pauli noise with probability `p` on qubit `a`.
    pub fn apply_depolarizing_noise(&mut self, a: usize, p: f64) {
        let r = self.rng.next_f64();
        if r < p / 3.0 {
            self.x_gate(a);
        } else if r < 2.0 * p / 3.0 {
            self.y_gate(a);
        } else if r < p {
            self.z_gate(a);
        }
    }

    pub fn apply_gate(
        &mut self,
        kind: &MirGateKind,
        controls: &[QubitWire],
        targets: &[QubitWire],
    ) {
        if matches!(kind, MirGateKind::Swap) && targets.len() == 2 && controls.is_empty() {
            let t0 = self.wire_map[&targets[0]];
            let t1 = self.wire_map[&targets[1]];
            self.swap(t0, t1);
            return;
        }
        let Some(tw) = targets.first() else { return };
        let t = self.wire_map[tw];

        match (kind, controls) {
            (MirGateKind::H, []) => self.h(t),
            (MirGateKind::S, []) => self.s(t),
            (MirGateKind::Sdg, []) => self.sdg(t),
            (MirGateKind::X, []) => self.x_gate(t),
            (MirGateKind::Y, []) => self.y_gate(t),
            (MirGateKind::Z, []) => self.z_gate(t),
            (MirGateKind::X, [c0]) => {
                let c = self.wire_map[c0];
                self.cx(c, t);
            }
            (MirGateKind::Z, [c0]) => {
                let c = self.wire_map[c0];
                self.h(t);
                self.cx(c, t);
                self.h(t);
            }
            _ => {}
        }
    }

    /// Direct physical-index Clifford gate dispatch.
    /// Returns `true` if `kind` + `ctrl_mask` is a Clifford gate and was applied;
    /// returns `false` for non-Clifford / multi-controlled gates (signaling promotion to `StatevectorSim`).
    pub fn try_apply_clifford_idx(
        &mut self,
        kind: &MirGateKind,
        ctrl_mask: usize,
        t_idx: usize,
    ) -> bool {
        match ctrl_mask.count_ones() {
            0 => match kind {
                MirGateKind::H => {
                    self.h(t_idx);
                    true
                }
                MirGateKind::S => {
                    self.s(t_idx);
                    true
                }
                MirGateKind::Sdg => {
                    self.sdg(t_idx);
                    true
                }
                MirGateKind::X => {
                    self.x_gate(t_idx);
                    true
                }
                MirGateKind::Y => {
                    self.y_gate(t_idx);
                    true
                }
                MirGateKind::Z => {
                    self.z_gate(t_idx);
                    true
                }
                _ => false,
            },
            1 => {
                let c = ctrl_mask.trailing_zeros() as usize;
                match kind {
                    MirGateKind::X => {
                        self.cx(c, t_idx);
                        true
                    }
                    MirGateKind::Z => {
                        self.h(t_idx);
                        self.cx(c, t_idx);
                        self.h(t_idx);
                        true
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Word-parallel symplectic row multiplication (`h <- i * h`) using `u64::count_ones`!
    fn row_mult_packed(
        xh: &mut [u64],
        zh: &mut [u64],
        rh: &mut bool,
        xi: &[u64],
        zi: &[u64],
        ri: bool,
    ) {
        let mut exp_sum: i32 = 2 * (*rh as i32) + 2 * (ri as i32);
        for w in 0..xh.len() {
            let x1 = xi[w];
            let z1 = zi[w];
            let x2 = xh[w];
            let z2 = zh[w];

            // Compute sum_j g(x1_j, z1_j, x2_j, z2_j) across all 64 bits simultaneously!
            // +1 cases:
            //   (x1=1, z1=1): z2 & !x2
            //   (x1=1, z1=0): z2 & x2
            //   (x1=0, z1=1): x2 & !z2
            let pos = (x1 & z1 & z2 & !x2) | (x1 & !z1 & z2 & x2) | (!x1 & z1 & x2 & !z2);
            // -1 cases:
            //   (x1=1, z1=1): x2 & !z2
            //   (x1=1, z1=0): z2 & !x2
            //   (x1=0, z1=1): x2 & z2
            let neg = (x1 & z1 & x2 & !z2) | (x1 & !z1 & z2 & !x2) | (!x1 & z1 & x2 & z2);

            exp_sum += (pos.count_ones() as i32) - (neg.count_ones() as i32);
            xh[w] = x2 ^ x1;
            zh[w] = z2 ^ z1;
        }
        *rh = exp_sum.rem_euclid(4) == 2;
    }

    fn rowsum(&mut self, h: usize, i: usize) {
        let xi = self.x[i].clone();
        let zi = self.z[i].clone();
        let ri = self.r[i];
        Self::row_mult_packed(
            &mut self.x[h],
            &mut self.z[h],
            &mut self.r[h],
            &xi,
            &zi,
            ri,
        );
    }

    pub fn prob_zero_idx(&self, a: usize) -> f64 {
        let n = self.num_qubits;
        if (n..2 * n).any(|p| get_bit(&self.x[p], a)) {
            return 0.5;
        }
        let mut sx = vec![0u64; self.words];
        let mut sz = vec![0u64; self.words];
        let mut sr = false;
        for k in 0..n {
            if get_bit(&self.x[k], a) {
                Self::row_mult_packed(
                    &mut sx,
                    &mut sz,
                    &mut sr,
                    &self.x[k + n],
                    &self.z[k + n],
                    self.r[k + n],
                );
            }
        }
        if sr { 0.0 } else { 1.0 }
    }

    pub fn prob_zero(&self, wire: &QubitWire) -> f64 {
        let Some(&a) = self.wire_map.get(wire) else {
            return 1.0;
        };
        self.prob_zero_idx(a)
    }

    pub fn measure_idx(&mut self, a: usize) -> u8 {
        let n = self.num_qubits;
        if let Some(p) = (n..2 * n).find(|&row| get_bit(&self.x[row], a)) {
            for i in 0..2 * n {
                if i != p && get_bit(&self.x[i], a) {
                    self.rowsum(i, p);
                }
            }
            self.x[p - n] = self.x[p].clone();
            self.z[p - n] = self.z[p].clone();
            self.r[p - n] = self.r[p];
            self.x[p].fill(0);
            self.z[p].fill(0);
            set_bit(&mut self.z[p], a, true);
            let outcome = match self.measure_mode {
                MeasureMode::Deterministic => 0u8,
                MeasureMode::Sample => (self.rng.next_u64() & 1) as u8,
            };
            self.r[p] = outcome == 1;
            outcome
        } else if self.prob_zero_idx(a) >= 0.5 { 0 } else { 1 }
    }

    pub fn measure(&mut self, wire: &QubitWire) -> u8 {
        let a = self.wire_map[wire];
        self.measure_idx(a)
    }

    pub fn reset(&mut self, wire: &QubitWire) {
        let outcome = self.measure(wire);
        if outcome == 1 {
            let a = self.wire_map[wire];
            self.x_gate(a);
        }
    }
}

impl Default for StabilizerSim {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bitpacked_stabilizer_512_qubit_ghz_and_born_sampling() {
        // Simulate a 512-qubit GHZ state in milliseconds using bit-packed u64 words!
        let n = 512;
        let mut stab = StabilizerSim::with_qubits(n);
        stab.measure_mode = MeasureMode::Sample;
        stab.rng = Rng::from_seed(123456);
        stab.h(0);
        for i in 0..(n - 1) {
            stab.cx(i, i + 1);
        }
        assert!((stab.prob_zero_idx(0) - 0.5).abs() < 1e-12);
        assert!((stab.prob_zero_idx(n - 1) - 0.5).abs() < 1e-12);

        let m0 = stab.measure_idx(0);
        // Every remaining qubit in the 512-qubit GHZ state must deterministically match m0!
        for q in [1, 63, 64, 255, 511] {
            assert_eq!(stab.measure_idx(q), m0);
        }
    }
}
