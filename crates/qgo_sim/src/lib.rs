//! `qgo_sim`: Built-in exact complex statevector and Clifford/stabilizer simulator for `qgo test` and `qgo run`.
//! Supports end-to-end verification of `MirFunc` circuits, including verifying that `defer adj`
//! uncomputes ancilla qubits back to exact state $|0\rangle$ with probability $1.0 - \epsilon$ ($\epsilon < 10^{-12}$).

use std::collections::{BTreeMap, HashMap};
use qgo_mir::{MirFunc, MirGateKind, MirStmt, QubitWire};
use qgo_opt::flatten_conjugates;

pub mod autodiff;
pub mod gc;
pub mod hybrid_exec;
pub mod mps;
pub mod net;
pub mod noise;
pub mod stabilizer;
pub mod sys_rt;
pub mod viz;
pub mod vm;

pub use gc::{ClassicalHeapGC, GcColor, GcHandle, HeapObjKind, HeapSlot};
pub use hybrid_exec::{HybridExecutor, HybridVal};
pub use mps::MpsSim;
pub use net::NetRuntime;
pub use noise::{sample_noisy_shots, DensityMatrixSim, NoiseModel};
pub use stabilizer::StabilizerSim;
pub use viz::{
    format_debug_trace, render_circuit_svg, render_trace_gif, trace_func_memory, ConjStage,
    MemorySnapshot, MemoryTrace, WireMemorySlot,
};
pub use vm::{QGoVM, VmVal};

/// Zero-dependency deterministic `Xoshiro256++` PRNG for reproducible Born-rule shot sampling.
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn from_seed(seed: u64) -> Self {
        // SplitMix64 seeding
        let mut z = seed;
        let mut next_sm = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut r = z;
            r = (r ^ (r >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            r = (r ^ (r >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            r ^ (r >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Measurement collapse mode for [`StatevectorSim`] and [`StabilizerSim`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeasureMode {
    /// Deterministically picks `0` whenever $P(|0\rangle) \ge 0.5$ (unit-test friendly).
    Deterministic,
    /// Faithfully samples Born-rule probabilities using the seeded [`Rng`].
    Sample,
}

/// Returns the 2x2 unitary matrix `(u00, u01, u10, u11)` for any single-qubit [`MirGateKind`].
pub fn gate_matrix_2x2(kind: &MirGateKind) -> (Complex, Complex, Complex, Complex) {
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    match kind {
        MirGateKind::X => (Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO),
        MirGateKind::Y => (
            Complex::ZERO,
            Complex::new(0.0, -1.0),
            Complex::I,
            Complex::ZERO,
        ),
        MirGateKind::Z => (
            Complex::ONE,
            Complex::ZERO,
            Complex::ZERO,
            Complex::new(-1.0, 0.0),
        ),
        MirGateKind::H => (
            Complex::new(s2, 0.0),
            Complex::new(s2, 0.0),
            Complex::new(s2, 0.0),
            Complex::new(-s2, 0.0),
        ),
        MirGateKind::S => (Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::I),
        MirGateKind::Sdg => (
            Complex::ONE,
            Complex::ZERO,
            Complex::ZERO,
            Complex::new(0.0, -1.0),
        ),
        MirGateKind::T => (
            Complex::ONE,
            Complex::ZERO,
            Complex::ZERO,
            Complex::from_polar(1.0, std::f64::consts::FRAC_PI_4),
        ),
        MirGateKind::Tdg => (
            Complex::ONE,
            Complex::ZERO,
            Complex::ZERO,
            Complex::from_polar(1.0, -std::f64::consts::FRAC_PI_4),
        ),
        MirGateKind::Rx(theta) => {
            let c = (theta / 2.0).cos();
            let s = (theta / 2.0).sin();
            (
                Complex::new(c, 0.0),
                Complex::new(0.0, -s),
                Complex::new(0.0, -s),
                Complex::new(c, 0.0),
            )
        }
        MirGateKind::Ry(theta) => {
            let c = (theta / 2.0).cos();
            let s = (theta / 2.0).sin();
            (
                Complex::new(c, 0.0),
                Complex::new(-s, 0.0),
                Complex::new(s, 0.0),
                Complex::new(c, 0.0),
            )
        }
        MirGateKind::Rz(theta) => (
            Complex::from_polar(1.0, -theta / 2.0),
            Complex::ZERO,
            Complex::ZERO,
            Complex::from_polar(1.0, theta / 2.0),
        ),
        MirGateKind::Phase(theta) => (
            Complex::ONE,
            Complex::ZERO,
            Complex::ZERO,
            Complex::from_polar(1.0, *theta),
        ),
        MirGateKind::Swap => (Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ONE),
    }
}

/// Double-precision complex amplitude $a + b i$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    pub fn from_polar(r: f64, theta: f64) -> Self {
        Self {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }

    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
}

impl std::ops::Add for Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl std::ops::Sub for Complex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl std::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl std::ops::Mul<f64> for Complex {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}

/// Exact $2^N$-amplitude statevector simulator with a Physical Qubit Pool for ancilla recycling.
#[derive(Debug, Clone)]
pub struct StatevectorSim {
    pub num_qubits: usize,
    pub state: Vec<Complex>,
    pub wire_map: HashMap<QubitWire, usize>,
    pub classical_vars: HashMap<String, i64>,
    pub ancilla_wires: Vec<QubitWire>,
    /// Free-list pool of physical qubit indices verified in $|0\rangle$ and ready for reuse.
    pub free_qubit_pool: Vec<usize>,
    /// Total number of qubit allocations satisfied by recycling a freed physical qubit.
    pub recycled_qubit_count: usize,
    pub measure_mode: MeasureMode,
    pub rng: Rng,
}

impl StatevectorSim {
    pub fn new() -> Self {
        Self {
            num_qubits: 0,
            state: vec![Complex::ONE],
            wire_map: HashMap::new(),
            classical_vars: HashMap::new(),
            ancilla_wires: Vec::new(),
            free_qubit_pool: Vec::new(),
            recycled_qubit_count: 0,
            measure_mode: MeasureMode::Deterministic,
            rng: Rng::from_seed(0xA5A5_5A5A_1234_5678),
        }
    }

    /// Creates a statevector simulator configured for Born-rule shot sampling with `seed`.
    pub fn with_seed(seed: u64) -> Self {
        let mut s = Self::new();
        s.measure_mode = MeasureMode::Sample;
        s.rng = Rng::from_seed(seed);
        s
    }

    /// Runs `shots` independent Born-rule sampled executions of `func` and returns bitstring counts.
    pub fn sample_shots(func: &MirFunc, shots: usize, seed: u64) -> BTreeMap<String, usize> {
        let mut rng = Rng::from_seed(seed);
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for _ in 0..shots {
            let mut sim = StatevectorSim::with_seed(rng.next_u64());
            let mut wires: Vec<QubitWire> = Vec::new();
            for p in &func.params {
                if p.is_quantum {
                    for b in 0..p.width.max(1) {
                        let w = QubitWire::new(p.name.clone(), b);
                        sim.allocate_wire(w.clone(), false);
                        wires.push(w);
                    }
                }
            }
            sim.execute_func(func);
            if wires.is_empty() {
                let mut all: Vec<QubitWire> = sim.wire_map.keys().cloned().collect();
                all.sort();
                wires = all;
            }
            let mut bits = String::with_capacity(wires.len());
            for w in &wires {
                bits.push(if sim.measure_wire(w) == 0 { '0' } else { '1' });
            }
            *counts.entry(bits).or_insert(0) += 1;
        }
        counts
    }

    /// Computes exact expectation value $\langle \psi | P_0 \otimes \dots \otimes P_{k-1} | \psi \rangle$
    /// for a Pauli string (characters `'I'`, `'X'`, `'Y'`, `'Z'`) over `wires`.
    pub fn expect_pauli(&self, paulis: &str, wires: &[QubitWire]) -> f64 {
        let mut p_psi = self.state.clone();
        for (ch, w) in paulis.chars().zip(wires.iter()) {
            let Some(&idx) = self.wire_map.get(w) else { continue };
            let bit = 1usize << idx;
            let dim = p_psi.len();
            match ch {
                'I' | 'i' => {}
                'Z' | 'z' => {
                    for (basis, amp) in p_psi.iter_mut().enumerate().take(dim) {
                        if (basis & bit) != 0 {
                            *amp = Complex::new(-amp.re, -amp.im);
                        }
                    }
                }
                'X' | 'x' => {
                    for i0 in 0..dim {
                        if (i0 & bit) == 0 {
                            p_psi.swap(i0, i0 | bit);
                        }
                    }
                }
                'Y' | 'y' => {
                    for i0 in 0..dim {
                        if (i0 & bit) == 0 {
                            let i1 = i0 | bit;
                            let a0 = p_psi[i0];
                            let a1 = p_psi[i1];
                            // Y|0> = i|1>, Y|1> = -i|0>
                            p_psi[i0] = Complex::new(a1.im, -a1.re);
                            p_psi[i1] = Complex::new(-a0.im, a0.re);
                        }
                    }
                }
                _ => {}
            }
        }
        let mut re = 0.0;
        for (a, b) in self.state.iter().zip(p_psi.iter()) {
            re += (a.conj() * *b).re;
        }
        re
    }

    /// Non-panicking ancilla verification & release returning `Result<(), String>`.
    pub fn try_release_wire(&mut self, wire: &QubitWire) -> Result<(), String> {
        let p0 = self.prob_zero(wire);
        if (1.0 - p0).abs() >= 1e-12 {
            return Err(format!(
                "Ancilla wire {} was not uncomputed to |0>! P(0) = {:.15}",
                wire, p0
            ));
        }
        if let Some(idx) = self.wire_map.remove(wire) {
            let mask = 1usize << idx;
            for (basis, amp) in self.state.iter_mut().enumerate() {
                if (basis & mask) != 0 {
                    *amp = Complex::ZERO;
                }
            }
            if !self.free_qubit_pool.contains(&idx) {
                self.free_qubit_pool.push(idx);
            }
        }
        Ok(())
    }

    /// Allocates a new qubit wire initialized to $|0\rangle$.
    /// If a released $|0\rangle$ physical qubit is available in `free_qubit_pool`, recycles it
    /// in $O(1)$ without expanding the $2^N$ statevector.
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
        let idx = self.num_qubits;
        self.num_qubits += 1;
        self.wire_map.insert(wire, idx);
        // Tensor product |psi> (x) |0>: new bit `idx` is 0 for existing amplitudes, 1 for upper half
        let old_len = self.state.len();
        self.state.resize(old_len * 2, Complex::ZERO);
        idx
    }

    /// Verifies that `wire` has been uncomputed to $|0\rangle$ within $10^{-12}$,
    /// unbinds `wire` from `wire_map`, and returns its physical bit index to `free_qubit_pool`.
    pub fn release_wire(&mut self, wire: &QubitWire) {
        let p0 = self.prob_zero(wire);
        assert!(
            (1.0 - p0).abs() < 1e-12,
            "Ancilla wire {} was not uncomputed to |0>! P(0) = {}",
            wire,
            p0
        );
        if let Some(idx) = self.wire_map.remove(wire) {
            let mask = 1usize << idx;
            for (basis, amp) in self.state.iter_mut().enumerate() {
                if (basis & mask) != 0 {
                    *amp = Complex::ZERO;
                }
            }
            if !self.free_qubit_pool.contains(&idx) {
                self.free_qubit_pool.push(idx);
            }
        }
    }

    /// Prepares a register in a classical unsigned integer basis state $|val\rangle$.
    pub fn set_register_uint(&mut self, reg: &str, width: usize, val: usize) {
        for b in 0..width {
            let w = QubitWire::new(reg.to_owned(), b);
            self.allocate_wire(w.clone(), false);
            if ((val >> b) & 1) == 1 {
                self.apply_gate(&MirGateKind::X, &[], &[w]);
            }
        }
    }

    /// Executes a [`MirFunc`] on this simulator instance.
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

    pub fn execute_stmts(&mut self, stmts: &[MirStmt]) {
        for stmt in stmts {
            match stmt {
                MirStmt::QAlloc {
                    reg,
                    size,
                    is_ancilla,
                } => {
                    for b in 0..(*size).max(1) {
                        self.allocate_wire(QubitWire::new(reg.clone(), b), *is_ancilla);
                    }
                }
                MirStmt::QFree { reg, size } => {
                    // Verify uncomputed ancilla is in state |0> within tolerance 1e-12 and return to pool
                    for b in 0..*size {
                        let w = QubitWire::new(reg.clone(), b);
                        self.release_wire(&w);
                    }
                }
                MirStmt::Gate {
                    kind,
                    controls,
                    targets,
                } => {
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
                    let outcome = self.measure_deterministic_max_prob(qubit);
                    self.classical_vars.insert(dst_var.clone(), outcome as i64);
                }
                MirStmt::Reset { qubit } => {
                    self.allocate_wire(qubit.clone(), false);
                    self.reset_wire(qubit);
                }
                MirStmt::ClassicalIf {
                    cond_var,
                    then_body,
                    else_body,
                } => {
                    let v = self.classical_vars.get(cond_var).copied().unwrap_or(0);
                    if v != 0 {
                        self.execute_stmts(then_body);
                    } else {
                        self.execute_stmts(else_body);
                    }
                }
                MirStmt::While { cond_var, body } => {
                    let mut guard = 0;
                    while self.classical_vars.get(cond_var).copied().unwrap_or(0) != 0
                        && guard < 64
                    {
                        self.execute_stmts(body);
                        guard += 1;
                    }
                }
                _ => {}
            }
        }
    }

    pub fn apply_gate(
        &mut self,
        kind: &MirGateKind,
        controls: &[QubitWire],
        targets: &[QubitWire],
    ) {
        let mut ctrl_mask = 0usize;
        for c in controls {
            if let Some(&idx) = self.wire_map.get(c) {
                ctrl_mask |= 1usize << idx;
            }
        }

        if matches!(kind, MirGateKind::Swap) && targets.len() == 2 {
            let t0 = self.wire_map[&targets[0]];
            let t1 = self.wire_map[&targets[1]];
            let dim = 1usize << self.num_qubits;
            for basis in 0..dim {
                if (basis & ctrl_mask) == ctrl_mask {
                    let b0 = (basis >> t0) & 1;
                    let b1 = (basis >> t1) & 1;
                    if b0 == 0 && b1 == 1 {
                        let partner = (basis | (1 << t0)) & !(1 << t1);
                        self.state.swap(basis, partner);
                    }
                }
            }
            return;
        }

        let Some(target_wire) = targets.first() else {
            return;
        };
        let t_idx = self.wire_map[target_wire];
        let t_bit = 1usize << t_idx;

        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        let (u00, u01, u10, u11) = match kind {
            MirGateKind::X => (Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO),
            MirGateKind::Y => (
                Complex::ZERO,
                Complex::new(0.0, -1.0),
                Complex::I,
                Complex::ZERO,
            ),
            MirGateKind::Z => (
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new(-1.0, 0.0),
            ),
            MirGateKind::H => (
                Complex::new(s2, 0.0),
                Complex::new(s2, 0.0),
                Complex::new(s2, 0.0),
                Complex::new(-s2, 0.0),
            ),
            MirGateKind::S => (Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::I),
            MirGateKind::Sdg => (
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new(0.0, -1.0),
            ),
            MirGateKind::T => (
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::from_polar(1.0, std::f64::consts::FRAC_PI_4),
            ),
            MirGateKind::Tdg => (
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::from_polar(1.0, -std::f64::consts::FRAC_PI_4),
            ),
            MirGateKind::Rx(theta) => {
                let c = (theta / 2.0).cos();
                let s = (theta / 2.0).sin();
                (
                    Complex::new(c, 0.0),
                    Complex::new(0.0, -s),
                    Complex::new(0.0, -s),
                    Complex::new(c, 0.0),
                )
            }
            MirGateKind::Ry(theta) => {
                let c = (theta / 2.0).cos();
                let s = (theta / 2.0).sin();
                (
                    Complex::new(c, 0.0),
                    Complex::new(-s, 0.0),
                    Complex::new(s, 0.0),
                    Complex::new(c, 0.0),
                )
            }
            MirGateKind::Rz(theta) => (
                Complex::from_polar(1.0, -theta / 2.0),
                Complex::ZERO,
                Complex::ZERO,
                Complex::from_polar(1.0, theta / 2.0),
            ),
            MirGateKind::Phase(theta) => (
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::from_polar(1.0, *theta),
            ),
            MirGateKind::Swap => return,
        };

        let dim = 1usize << self.num_qubits;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        if dim >= 16384 && threads > 1 {
            let block_len = t_bit << 1;
            if block_len == dim {
                // Top-most qubit: split into lower (bit=0) and upper (bit=1) halves in parallel
                let (lo, hi) = self.state.split_at_mut(t_bit);
                let chunk = (t_bit / threads).max(1024);
                std::thread::scope(|scope| {
                    for (idx, (lo_c, hi_c)) in
                        lo.chunks_mut(chunk).zip(hi.chunks_mut(chunk)).enumerate()
                    {
                        let base = idx * chunk;
                        scope.spawn(move || {
                            for (off, (a0, a1)) in lo_c.iter_mut().zip(hi_c.iter_mut()).enumerate()
                            {
                                let i0 = base + off;
                                if (i0 & ctrl_mask) == ctrl_mask {
                                    let v0 = *a0;
                                    let v1 = *a1;
                                    *a0 = u00 * v0 + u01 * v1;
                                    *a1 = u10 * v0 + u11 * v1;
                                }
                            }
                        });
                    }
                });
            } else {
                // Align chunks to `block_len` so every (i0, i0 | t_bit) pair lives inside one chunk
                let blocks_per_thread = ((dim / block_len) / threads).max(1);
                let chunk_len = blocks_per_thread * block_len;
                std::thread::scope(|scope| {
                    for (c_idx, slice) in self.state.chunks_mut(chunk_len).enumerate() {
                        let base = c_idx * chunk_len;
                        scope.spawn(move || {
                            let len = slice.len();
                            let mut off = 0usize;
                            while off < len {
                                for local in 0..t_bit {
                                    let i0 = base + off + local;
                                    if (i0 & ctrl_mask) == ctrl_mask {
                                        let p0 = off + local;
                                        let p1 = p0 + t_bit;
                                        let a0 = slice[p0];
                                        let a1 = slice[p1];
                                        slice[p0] = u00 * a0 + u01 * a1;
                                        slice[p1] = u10 * a0 + u11 * a1;
                                    }
                                }
                                off += block_len;
                            }
                        });
                    }
                });
            }
            return;
        }

        for i0 in 0..dim {
            if (i0 & t_bit) == 0 && (i0 & ctrl_mask) == ctrl_mask {
                let i1 = i0 | t_bit;
                let a0 = self.state[i0];
                let a1 = self.state[i1];
                self.state[i0] = u00 * a0 + u01 * a1;
                self.state[i1] = u10 * a0 + u11 * a1;
            }
        }
    }

    /// Returns the marginal probability $P(q = |0\rangle)$ for a specific [`QubitWire`].
    pub fn prob_zero(&self, wire: &QubitWire) -> f64 {
        let Some(&idx) = self.wire_map.get(wire) else {
            return 1.0;
        };
        let mask = 1usize << idx;
        let mut p0 = 0.0;
        for (basis, amp) in self.state.iter().enumerate() {
            if (basis & mask) == 0 {
                p0 += amp.norm_sqr();
            }
        }
        p0
    }

    /// Reads the most probable unsigned integer value of a register `reg[0..width]`.
    pub fn measure_register_uint(&self, reg: &str, width: usize) -> usize {
        let wires: Vec<QubitWire> = (0..width)
            .map(|b| QubitWire::new(reg.to_owned(), b))
            .collect();
        self.peek_wires_uint(&wires)
    }

    /// Reads the most probable unsigned integer value across an arbitrary slice of [`QubitWire`]s.
    pub fn peek_wires_uint(&self, wires: &[QubitWire]) -> usize {
        let (best_basis, _) = self
            .state
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                a.norm_sqr()
                    .partial_cmp(&b.norm_sqr())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or((0, &Complex::ONE));
        let mut val = 0usize;
        for (b, w) in wires.iter().enumerate() {
            if let Some(&idx) = self.wire_map.get(w) {
                if ((best_basis >> idx) & 1) == 1 {
                    val |= 1 << b;
                }
            }
        }
        val
    }

    /// Returns the marginal probability that `wires` are in computational basis state `expected_val`.
    pub fn prob_wires_basis(&self, wires: &[QubitWire], expected_val: usize) -> f64 {
        let mut mask = 0usize;
        let mut target_bits = 0usize;
        for (b, w) in wires.iter().enumerate() {
            if let Some(&idx) = self.wire_map.get(w) {
                mask |= 1usize << idx;
                if ((expected_val >> b) & 1) == 1 {
                    target_bits |= 1usize << idx;
                }
            }
        }
        let mut prob = 0.0;
        for (basis, amp) in self.state.iter().enumerate() {
            if (basis & mask) == target_bits {
                prob += amp.norm_sqr();
            }
        }
        prob
    }

    pub fn measure_wire(&mut self, wire: &QubitWire) -> u8 {
        self.allocate_wire(wire.clone(), false);
        self.measure_deterministic_max_prob(wire)
    }

    pub fn reset_wire(&mut self, wire: &QubitWire) {
        self.allocate_wire(wire.clone(), false);
        let outcome = self.measure_deterministic_max_prob(wire);
        if outcome == 1 {
            self.apply_gate(&MirGateKind::X, &[], std::slice::from_ref(wire));
        }
    }

    fn measure_deterministic_max_prob(&mut self, wire: &QubitWire) -> u8 {
        let p0 = self.prob_zero(wire);
        let outcome = match self.measure_mode {
            MeasureMode::Deterministic => {
                if p0 >= 0.5 { 0u8 } else { 1u8 }
            }
            MeasureMode::Sample => {
                let r = self.rng.next_f64();
                if r < p0 { 0u8 } else { 1u8 }
            }
        };
        let idx = self.wire_map[wire];
        let mask = 1usize << idx;
        let norm = if outcome == 0 {
            p0.sqrt()
        } else {
            (1.0 - p0).sqrt()
        };
        for (basis, amp) in self.state.iter_mut().enumerate() {
            let bit = ((basis & mask) != 0) as u8;
            if bit != outcome {
                *amp = Complex::ZERO;
            } else if norm > 1e-15 {
                *amp = *amp * (1.0 / norm);
            }
        }
        outcome
    }
}

impl Default for StatevectorSim {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qgo_hir::check_module;
    use qgo_mir::lower_to_mir;
    use qgo_opt::{optimize_module, SynthMode};
    use qgo_span::FileId;
    use qgo_syntax::parse_source;

    #[test]
    fn test_defer_adj_returns_ancilla_to_exact_zero_state() {
        let src = r#"package main
func ComputeParity(x qreg[3], anc qubit) qfree {
    CX(x[0], anc)
    CX(x[1], anc)
    CX(x[2], anc)
}

func PhaseOracle(x qreg[3], out qubit) unitary {
    H(x[:])
    anc := qalloc()
    ComputeParity(x, anc)
    defer adj ComputeParity(x, anc) -> anc
    CX(anc, out)
}
"#;
        let (ast, pdiags) = parse_source(FileId(0), src);
        assert!(pdiags.is_empty());
        let (hir, hdiags) = check_module(&ast);
        assert!(hdiags.is_empty());
        let mut mir = lower_to_mir(&hir);
        optimize_module(&mut mir, SynthMode::Width);

        let func = mir.funcs.iter().find(|f| f.name == "PhaseOracle").unwrap();
        let mut sim = StatevectorSim::new();
        sim.execute_func(func);

        let anc_wire = QubitWire::new("anc", 0);
        let p0 = sim.prob_zero(&anc_wire);
        assert!(
            (1.0 - p0).abs() < 1e-12,
            "ancilla must return to |0> with probability 1.0 - eps (eps < 1e-12), got {}",
            p0
        );
    }

    #[test]
    fn test_cuccaro_and_draper_adders_on_statevector() {
        let src = r#"package arith
func AddTest(a qint[3], b qint[3]) unitary {
    CuccaroAdd(a, b)
}
"#;
        let (ast, _) = parse_source(FileId(0), src);
        let (hir, diags) = check_module(&ast);
        assert!(diags.is_empty());

        for mode in [SynthMode::Width, SynthMode::Depth] {
            let mut mir = lower_to_mir(&hir);
            optimize_module(&mut mir, mode);
            let func = &mir.funcs[0];
            let mut sim = StatevectorSim::new();
            // Prepare a = 3 (0b011), b = 4 (0b100) -> expected b = 7 (0b111)
            sim.set_register_uint("a", 3, 3);
            sim.set_register_uint("b", 3, 4);
            sim.execute_func(func);
            assert_eq!(sim.measure_register_uint("a", 3), 3);
            assert_eq!(sim.measure_register_uint("b", 3), 7);
        }
    }

    #[test]
    fn test_stabilizer_sim_clifford_equivalence() {
        let src = r#"package main
func MakeGHZ(reg qreg[4]) unitary {
    H(reg[0])
    CX(reg[0], reg[1])
    CX(reg[1], reg[2])
    CX(reg[2], reg[3])
    S(reg[0])
    Sdg(reg[0])
}
"#;
        let (ast, _) = parse_source(FileId(0), src);
        let (hir, diags) = check_module(&ast);
        assert!(diags.is_empty());
        let mut mir = lower_to_mir(&hir);
        optimize_module(&mut mir, SynthMode::Width);

        let func = &mir.funcs[0];
        let mut sv = StatevectorSim::new();
        sv.execute_func(func);

        let mut stab = StabilizerSim::new();
        assert!(StabilizerSim::is_clifford_func(func));
        stab.execute_func(func);

        for i in 0..4 {
            let w = QubitWire::new("reg", i);
            assert!((sv.prob_zero(&w) - 0.5).abs() < 1e-12);
            assert!((stab.prob_zero(&w) - 0.5).abs() < 1e-12);
        }
        // Collapse wire 0 -> all wires in GHZ must collapse to the same outcome
        let m0 = stab.measure(&QubitWire::new("reg", 0));
        for i in 1..4 {
            let w = QubitWire::new("reg", i);
            let expected_p0 = if m0 == 0 { 1.0 } else { 0.0 };
            assert!((stab.prob_zero(&w) - expected_p0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_qgovm_hybrid_quantum_and_classical_execution() {
        let src = r#"package main

type Pair struct {
    a int
    b int
}

func Oracle(x qreg[2], anc qubit) qfree {
    CCX(x[0], x[1], anc)
}

func main() {
    p := Pair{a: 3, b: 4}
    assert_eq(p.a + p.b, 7)

    reg := qalloc[2]()
    X(reg[0])
    X(reg[1])
    anc := qalloc()
    Oracle(reg, anc)
    defer adj Oracle(reg, anc) -> anc
    out := qalloc()
    CX(anc, out)
    m := measure(out)
    assert(prob_zero(anc) > 0.999999999)
    assert_eq(m, 1)
    println("QGoVM ok:", m)
}
"#;
        let (ast, pdiags) = parse_source(FileId(0), src);
        assert!(pdiags.is_empty(), "{:?}", pdiags);
        let (_hir, hdiags) = check_module(&ast);
        assert!(hdiags.is_empty(), "{:?}", hdiags);

        let mut vm = QGoVM::new(&ast, SynthMode::Width);
        vm.run_main().expect("QGoVM execution should succeed");
        assert_eq!(vm.stdout.trim(), "QGoVM ok: 1");
    }

    #[test]
    fn test_phase3_comparator_mod_adder_multiplier_and_clifford_t_exactness() {
        use qgo_mir::QuantumCmpKind;
        use qgo_opt::{
            synthesize_clifford_t, synthesize_const_comparator, synthesize_mod_adder,
            synthesize_multiplier,
        };

        // 1. Verify O(n) comparator `x > 5` on all 16 values of 4-bit register `x`
        for x_val in 0..16usize {
            let mut sim = StatevectorSim::new();
            sim.set_register_uint("x", 4, x_val);
            let flag = QubitWire::new("flag", 0);
            sim.allocate_wire(flag.clone(), false);
            let stmts = synthesize_const_comparator(&QuantumCmpKind::Gt, "x", 5, 4, &flag, 1);
            let flat = flatten_conjugates(&stmts);
            sim.execute_stmts(&flat);
            assert_eq!(sim.measure_register_uint("x", 4), x_val, "x must be restored");
            let expected_flag = if x_val > 5 { 1 } else { 0 };
            assert_eq!(
                sim.measure_wire(&flag) as usize,
                expected_flag,
                "x={} > 5 failed",
                x_val
            );
        }

        // 2. Verify modular addition (5 + 6) mod 7 = 4 on 4-bit registers
        {
            let mut sim = StatevectorSim::new();
            sim.set_register_uint("a", 4, 5);
            sim.set_register_uint("b", 4, 6);
            let stmts = synthesize_mod_adder("a", "b", 7, 4, SynthMode::Width, 1);
            let flat = flatten_conjugates(&stmts);
            sim.execute_stmts(&flat);
            assert_eq!(sim.measure_register_uint("a", 4), 5);
            assert_eq!(sim.measure_register_uint("b", 4), 4);
        }

        // 3. Verify reversible multiplier: 3 * 5 mod 16 = 15
        {
            let mut sim = StatevectorSim::new();
            sim.set_register_uint("a", 4, 3);
            sim.set_register_uint("b", 4, 5);
            sim.set_register_uint("out", 4, 0);
            let stmts = synthesize_multiplier("a", "b", "out", 4, SynthMode::Width);
            let flat = flatten_conjugates(&stmts);
            sim.execute_stmts(&flat);
            assert_eq!(sim.measure_register_uint("a", 4), 3);
            assert_eq!(sim.measure_register_uint("b", 4), 5);
            assert_eq!(sim.measure_register_uint("out", 4), 15);
        }

        // 4. Verify 7-T Clifford+T Toffoli decomposition matches exact CCX on all 8 basis states
        for bits in 0..8usize {
            let mut sim_exact = StatevectorSim::new();
            let mut sim_ct = StatevectorSim::new();
            sim_exact.set_register_uint("q", 3, bits);
            sim_ct.set_register_uint("q", 3, bits);
            let ccx = vec![MirStmt::Gate {
                kind: MirGateKind::X,
                controls: vec![QubitWire::new("q", 0), QubitWire::new("q", 1)],
                targets: vec![QubitWire::new("q", 2)],
            }];
            let ct = synthesize_clifford_t(&ccx, 1e-12);
            sim_exact.execute_stmts(&ccx);
            sim_ct.execute_stmts(&ct);
            assert_eq!(
                sim_exact.measure_register_uint("q", 3),
                sim_ct.measure_register_uint("q", 3),
                "Clifford+T CCX mismatch on input {}",
                bits
            );
        }
    }

    #[test]
    fn test_phase5_born_rule_shots_and_pauli_expectation() {
        let src = r#"package bell
func Bell(q qreg[2]) unitary {
    H(q[0])
    CX(q[0], q[1])
}
"#;
        let (ast, _) = parse_source(FileId(0), src);
        let (hir, diags) = check_module(&ast);
        assert!(diags.is_empty());
        let mir = lower_to_mir(&hir);
        let func = &mir.funcs[0];

        // 1. Born-rule shot sampling across 2,000 shots on Bell state (|00> + |11>)/sqrt(2)
        let hist = StatevectorSim::sample_shots(func, 2000, 42);
        let c00 = *hist.get("00").unwrap_or(&0);
        let c11 = *hist.get("11").unwrap_or(&0);
        assert_eq!(c00 + c11, 2000, "Bell state must only produce 00 or 11");
        assert!(c00 > 850 && c00 < 1150, "expected ~50/50 split, got c00={}", c00);

        // 2. Exact Pauli expectations on Bell state: <ZZ> = +1, <XX> = +1, <YY> = -1, <ZI> = 0
        let mut sim = StatevectorSim::new();
        sim.execute_func(func);
        let ws = [QubitWire::new("q", 0), QubitWire::new("q", 1)];
        assert!((sim.expect_pauli("ZZ", &ws) - 1.0).abs() < 1e-12);
        assert!((sim.expect_pauli("XX", &ws) - 1.0).abs() < 1e-12);
        assert!((sim.expect_pauli("YY", &ws) - (-1.0)).abs() < 1e-12);
        assert!(sim.expect_pauli("ZI", &ws).abs() < 1e-12);
    }
}
