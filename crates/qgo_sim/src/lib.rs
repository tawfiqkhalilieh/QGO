//! `qgo_sim`: Built-in exact complex statevector and Clifford/stabilizer simulator for `qgo test` and `qgo run`.
//! Supports end-to-end verification of `MirFunc` circuits, including verifying that `defer adj`
//! uncomputes ancilla qubits back to exact state $|0\rangle$ with probability $1.0 - \epsilon$ ($\epsilon < 10^{-12}$).

use std::collections::{BTreeMap, HashMap};
use qgo_mir::{MirFunc, MirGateKind, MirStmt, QubitWire};
use qgo_opt::flatten_conjugates;

pub mod autodiff;
pub mod bytecode;
pub mod gc;
pub mod hybrid_exec;
pub mod mps;
pub mod net;
pub mod noise;
pub mod stabilizer;
pub mod sys_rt;
pub mod thread_pool;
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

/// Specialized single-qubit unitary kernel avoiding generic complex matmul overhead.
#[derive(Debug, Clone, Copy)]
pub enum GateKernel {
    X,
    Y,
    Z,
    H,
    S,
    Sdg,
    /// Diagonal phase gate `diag(1, p)`: covers `T`, `Tdg`, `Phase(θ)`, `CP(θ)` (50% memory traffic!).
    Phase(Complex),
    /// Diagonal rotation `diag(p0, p1)`: covers `Rz(θ)` (no cross-terms!).
    Rz(Complex, Complex),
    /// `Rx(θ)` with `(cos(θ/2), sin(θ/2))` (half the multiplies of generic `Mat2`).
    Rx(f64, f64),
    /// `Ry(θ)` with `(cos(θ/2), sin(θ/2))` (half the multiplies of generic `Mat2`).
    Ry(f64, f64),
    /// Arbitrary fused 2x2 unitary matrix `(u00, u01, u10, u11)`.
    Mat2(Complex, Complex, Complex, Complex),
}

impl GateKernel {
    #[inline]
    pub fn from_mir(kind: &MirGateKind) -> Option<Self> {
        match kind {
            MirGateKind::X => Some(GateKernel::X),
            MirGateKind::Y => Some(GateKernel::Y),
            MirGateKind::Z => Some(GateKernel::Z),
            MirGateKind::H => Some(GateKernel::H),
            MirGateKind::S => Some(GateKernel::S),
            MirGateKind::Sdg => Some(GateKernel::Sdg),
            MirGateKind::T => Some(GateKernel::Phase(Complex::from_polar(
                1.0,
                std::f64::consts::FRAC_PI_4,
            ))),
            MirGateKind::Tdg => Some(GateKernel::Phase(Complex::from_polar(
                1.0,
                -std::f64::consts::FRAC_PI_4,
            ))),
            MirGateKind::Phase(theta) => {
                Some(GateKernel::Phase(Complex::from_polar(1.0, *theta)))
            }
            MirGateKind::Rz(theta) => Some(GateKernel::Rz(
                Complex::from_polar(1.0, -theta / 2.0),
                Complex::from_polar(1.0, theta / 2.0),
            )),
            MirGateKind::Rx(theta) => Some(GateKernel::Rx((theta / 2.0).cos(), (theta / 2.0).sin())),
            MirGateKind::Ry(theta) => Some(GateKernel::Ry((theta / 2.0).cos(), (theta / 2.0).sin())),
            MirGateKind::Swap => None,
        }
    }

    #[inline]
    pub fn to_mat2(self) -> (Complex, Complex, Complex, Complex) {
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        match self {
            GateKernel::X => (Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO),
            GateKernel::Y => (
                Complex::ZERO,
                Complex::new(0.0, -1.0),
                Complex::I,
                Complex::ZERO,
            ),
            GateKernel::Z => (
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new(-1.0, 0.0),
            ),
            GateKernel::H => (
                Complex::new(s2, 0.0),
                Complex::new(s2, 0.0),
                Complex::new(s2, 0.0),
                Complex::new(-s2, 0.0),
            ),
            GateKernel::S => (Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::I),
            GateKernel::Sdg => (
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new(0.0, -1.0),
            ),
            GateKernel::Phase(p) => (Complex::ONE, Complex::ZERO, Complex::ZERO, p),
            GateKernel::Rz(p0, p1) => (p0, Complex::ZERO, Complex::ZERO, p1),
            GateKernel::Rx(c, s) => (
                Complex::new(c, 0.0),
                Complex::new(0.0, -s),
                Complex::new(0.0, -s),
                Complex::new(c, 0.0),
            ),
            GateKernel::Ry(c, s) => (
                Complex::new(c, 0.0),
                Complex::new(-s, 0.0),
                Complex::new(s, 0.0),
                Complex::new(c, 0.0),
            ),
            GateKernel::Mat2(u00, u01, u10, u11) => (u00, u01, u10, u11),
        }
    }

    /// Composes `self` followed by `next` (`U_total = U_next * U_self`).
    #[inline]
    pub fn compose(self, next: GateKernel) -> GateKernel {
        let (a00, a01, a10, a11) = self.to_mat2();
        let (b00, b01, b10, b11) = next.to_mat2();
        GateKernel::Mat2(
            b00 * a00 + b01 * a10,
            b00 * a01 + b01 * a11,
            b10 * a00 + b11 * a10,
            b10 * a01 + b11 * a11,
        )
    }

    /// Returns `true` if this kernel is numerically equal to the identity matrix $I$.
    #[inline]
    pub fn is_identity(self) -> bool {
        if let GateKernel::Mat2(u00, u01, u10, u11) = self {
            (u00.re - 1.0).abs() < 1e-13
                && u00.im.abs() < 1e-13
                && u01.norm_sqr() < 1e-26
                && u10.norm_sqr() < 1e-26
                && (u11.re - 1.0).abs() < 1e-13
                && u11.im.abs() < 1e-13
        } else {
            false
        }
    }
}

/// Raw mutable pointer wrapper for provably disjoint parallel statevector sweeps.
#[derive(Clone, Copy)]
struct SendStatePtr(*mut Complex);
impl SendStatePtr {
    #[inline(always)]
    fn as_ptr(&self) -> *mut Complex {
        self.0
    }
}
unsafe impl Send for SendStatePtr {}
unsafe impl Sync for SendStatePtr {}

/// Applies a specialized [`GateKernel`] to contiguous `(lo, hi)` slices with zero control checks.
#[inline(always)]
fn apply_kernel_uncontrolled_pair(kernel: GateKernel, lo: &mut [Complex], hi: &mut [Complex]) {
    match kernel {
        GateKernel::X => {
            lo.swap_with_slice(hi);
        }
        GateKernel::Y => {
            for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                let v0 = *a0;
                let v1 = *a1;
                *a0 = Complex::new(v1.im, -v1.re);
                *a1 = Complex::new(-v0.im, v0.re);
            }
        }
        GateKernel::Z => {
            for a1 in hi.iter_mut() {
                a1.re = -a1.re;
                a1.im = -a1.im;
            }
        }
        GateKernel::S => {
            for a1 in hi.iter_mut() {
                let re = a1.re;
                a1.re = -a1.im;
                a1.im = re;
            }
        }
        GateKernel::Sdg => {
            for a1 in hi.iter_mut() {
                let re = a1.re;
                a1.re = a1.im;
                a1.im = -re;
            }
        }
        GateKernel::Phase(p) => {
            let pr = p.re;
            let pi = p.im;
            for a1 in hi.iter_mut() {
                let re = a1.re;
                let im = a1.im;
                a1.re = pr * re - pi * im;
                a1.im = pr * im + pi * re;
            }
        }
        GateKernel::Rz(p0, p1) => {
            let p0r = p0.re;
            let p0i = p0.im;
            let p1r = p1.re;
            let p1i = p1.im;
            for a0 in lo.iter_mut() {
                let re = a0.re;
                let im = a0.im;
                a0.re = p0r * re - p0i * im;
                a0.im = p0r * im + p0i * re;
            }
            for a1 in hi.iter_mut() {
                let re = a1.re;
                let im = a1.im;
                a1.re = p1r * re - p1i * im;
                a1.im = p1r * im + p1i * re;
            }
        }
        GateKernel::H => {
            let s = std::f64::consts::FRAC_1_SQRT_2;
            for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                let r0 = a0.re;
                let i0 = a0.im;
                let r1 = a1.re;
                let i1 = a1.im;
                a0.re = (r0 + r1) * s;
                a0.im = (i0 + i1) * s;
                a1.re = (r0 - r1) * s;
                a1.im = (i0 - i1) * s;
            }
        }
        GateKernel::Rx(c, s) => {
            for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                let r0 = a0.re;
                let i0 = a0.im;
                let r1 = a1.re;
                let i1 = a1.im;
                // (c*a0 - i*s*a1, -i*s*a0 + c*a1)
                a0.re = c * r0 + s * i1;
                a0.im = c * i0 - s * r1;
                a1.re = c * r1 + s * i0;
                a1.im = c * i1 - s * r0;
            }
        }
        GateKernel::Ry(c, s) => {
            for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                let r0 = a0.re;
                let i0 = a0.im;
                let r1 = a1.re;
                let i1 = a1.im;
                a0.re = c * r0 - s * r1;
                a0.im = c * i0 - s * i1;
                a1.re = s * r0 + c * r1;
                a1.im = s * i0 + c * i1;
            }
        }
        GateKernel::Mat2(u00, u01, u10, u11) => {
            for (a0, a1) in lo.iter_mut().zip(hi.iter_mut()) {
                let v0 = *a0;
                let v1 = *a1;
                *a0 = u00 * v0 + u01 * v1;
                *a1 = u10 * v0 + u11 * v1;
            }
        }
    }
}

/// Applies a specialized [`GateKernel`] to a single `(a0, a1)` pair.
#[inline(always)]
fn apply_kernel_single_pair(kernel: GateKernel, a0: &mut Complex, a1: &mut Complex) {
    match kernel {
        GateKernel::X => std::mem::swap(a0, a1),
        GateKernel::Y => {
            let v0 = *a0;
            let v1 = *a1;
            *a0 = Complex::new(v1.im, -v1.re);
            *a1 = Complex::new(-v0.im, v0.re);
        }
        GateKernel::Z => {
            a1.re = -a1.re;
            a1.im = -a1.im;
        }
        GateKernel::S => {
            let re = a1.re;
            a1.re = -a1.im;
            a1.im = re;
        }
        GateKernel::Sdg => {
            let re = a1.re;
            a1.re = a1.im;
            a1.im = -re;
        }
        GateKernel::Phase(p) => {
            let re = a1.re;
            let im = a1.im;
            a1.re = p.re * re - p.im * im;
            a1.im = p.re * im + p.im * re;
        }
        GateKernel::Rz(p0, p1) => {
            let r0 = a0.re;
            let i0 = a0.im;
            a0.re = p0.re * r0 - p0.im * i0;
            a0.im = p0.re * i0 + p0.im * r0;
            let r1 = a1.re;
            let i1 = a1.im;
            a1.re = p1.re * r1 - p1.im * i1;
            a1.im = p1.re * i1 + p1.im * r1;
        }
        GateKernel::H => {
            let s = std::f64::consts::FRAC_1_SQRT_2;
            let r0 = a0.re;
            let i0 = a0.im;
            let r1 = a1.re;
            let i1 = a1.im;
            a0.re = (r0 + r1) * s;
            a0.im = (i0 + i1) * s;
            a1.re = (r0 - r1) * s;
            a1.im = (i0 - i1) * s;
        }
        GateKernel::Rx(c, s) => {
            let r0 = a0.re;
            let i0 = a0.im;
            let r1 = a1.re;
            let i1 = a1.im;
            a0.re = c * r0 + s * i1;
            a0.im = c * i0 - s * r1;
            a1.re = c * r1 + s * i0;
            a1.im = c * i1 - s * r0;
        }
        GateKernel::Ry(c, s) => {
            let r0 = a0.re;
            let i0 = a0.im;
            let r1 = a1.re;
            let i1 = a1.im;
            a0.re = c * r0 - s * r1;
            a0.im = c * i0 - s * i1;
            a1.re = s * r0 + c * r1;
            a1.im = s * i0 + c * i1;
        }
        GateKernel::Mat2(u00, u01, u10, u11) => {
            let v0 = *a0;
            let v1 = *a1;
            *a0 = u00 * v0 + u01 * v1;
            *a1 = u10 * v0 + u11 * v1;
        }
    }
}

/// Applies `kernel` to `block[0..block_len]` where `low_ctrl_mask` selects offsets in `0..t_bit`.
#[inline(always)]
fn apply_kernel_block(
    kernel: GateKernel,
    block: &mut [Complex],
    t_bit: usize,
    low_ctrl_mask: usize,
) {
    let (lo, hi) = block.split_at_mut(t_bit);
    if low_ctrl_mask == 0 {
        apply_kernel_uncontrolled_pair(kernel, lo, hi);
    } else {
        for off in 0..t_bit {
            if (off & low_ctrl_mask) == low_ctrl_mask {
                apply_kernel_single_pair(kernel, &mut lo[off], &mut hi[off]);
            }
        }
    }
}

/// Exact $2^N$-amplitude statevector simulator with a Physical Qubit Pool for ancilla recycling,
/// specialized SIMD-friendly gate kernels, 1-qubit gate fusion, and persistent worker thread pool.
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
    /// Per-qubit lazy 1-qubit gate fusion buffer (`None` = clean).
    pending_1q: Vec<Option<GateKernel>>,
    /// Bitmask of qubits with non-empty `pending_1q` entries for $O(1)$ empty-buffer check.
    pending_1q_mask: u64,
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
            pending_1q: Vec::new(),
            pending_1q_mask: 0,
        }
    }

    /// Creates a statevector simulator configured for Born-rule shot sampling with `seed`.
    pub fn with_seed(seed: u64) -> Self {
        let mut s = Self::new();
        s.measure_mode = MeasureMode::Sample;
        s.rng = Rng::from_seed(seed);
        s
    }

    /// Returns `true` if `stmts` contain mid-circuit measurements, resets, or classical feedback
    /// that require per-shot re-simulation rather than single-pass CDF sampling.
    fn stmts_have_mid_circuit_feedback(stmts: &[MirStmt]) -> bool {
        for s in stmts {
            match s {
                MirStmt::Measure { .. }
                | MirStmt::Reset { .. }
                | MirStmt::ClassicalIf { .. }
                | MirStmt::While { .. } => return true,
                MirStmt::Conjugate {
                    compute, action, ..
                } => {
                    if Self::stmts_have_mid_circuit_feedback(compute)
                        || Self::stmts_have_mid_circuit_feedback(action)
                    {
                        return true;
                    }
                }
                MirStmt::QuantumIf {
                    then_body,
                    else_body,
                    ..
                } => {
                    if Self::stmts_have_mid_circuit_feedback(then_body)
                        || Self::stmts_have_mid_circuit_feedback(else_body)
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// Runs `shots` independent Born-rule sampled executions of `func` and returns bitstring counts.
    ///
    /// For unitary/terminal-measurement circuits without mid-circuit feedback, simulates the circuit
    /// **once** ($O(G \cdot 2^N)$) and draws all `shots` samples in $O(\text{shots} \cdot \log(\text{nnz}))$
    /// via sparse cumulative distribution (CDF) binary search — a 100×–1,000× speedup!
    pub fn sample_shots(func: &MirFunc, shots: usize, seed: u64) -> BTreeMap<String, usize> {
        let mut rng = Rng::from_seed(seed);
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        if shots == 0 {
            return counts;
        }

        // Fast path: pure / terminal-measurement-only circuit -> simulate ONCE + CDF binary search!
        if !Self::stmts_have_mid_circuit_feedback(&func.body) {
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
            sim.flush_all_1q();

            if wires.is_empty() {
                let mut all: Vec<QubitWire> = sim.wire_map.keys().cloned().collect();
                all.sort();
                wires = all;
            }
            let wire_indices: Vec<Option<usize>> =
                wires.iter().map(|w| sim.wire_map.get(w).copied()).collect();

            // Build sparse CDF of non-zero probability amplitudes
            let mut cdf: Vec<(usize, f64)> = Vec::new();
            let mut acc = 0.0f64;
            for (basis, amp) in sim.state.iter().enumerate() {
                let p = amp.norm_sqr();
                if p > 1e-15 {
                    acc += p;
                    cdf.push((basis, acc));
                }
            }
            if cdf.is_empty() {
                let zeros = "0".repeat(wires.len());
                counts.insert(zeros, shots);
                return counts;
            }

            // Aggregate counts by integer basis first (zero per-shot String allocations!)
            let mut basis_counts: HashMap<usize, usize> = HashMap::new();
            let last_idx = cdf.len() - 1;
            for _ in 0..shots {
                let r = rng.next_f64() * acc;
                let pos = cdf.partition_point(|&(_, c)| c < r).min(last_idx);
                let basis = cdf[pos].0;
                *basis_counts.entry(basis).or_insert(0) += 1;
            }

            // Format each unique observed basis bitstring once
            for (basis, cnt) in basis_counts {
                let mut bits = String::with_capacity(wire_indices.len());
                for opt_idx in &wire_indices {
                    let b = match opt_idx {
                        Some(idx) => (basis >> idx) & 1,
                        None => 0,
                    };
                    bits.push(if b == 0 { '0' } else { '1' });
                }
                *counts.entry(bits).or_insert(0) += cnt;
            }
            return counts;
        }

        // Exact per-shot path for circuits with mid-circuit measurement feedback / resets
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

    /// Flushes a single qubit's pending fused 1-qubit gate (if any).
    #[inline]
    pub fn flush_qubit_1q(&mut self, q: usize) {
        if q < 64 && (self.pending_1q_mask & (1u64 << q)) == 0 {
            return;
        }
        if let Some(slot) = self.pending_1q.get_mut(q) {
            if let Some(kernel) = slot.take() {
                if q < 64 {
                    self.pending_1q_mask &= !(1u64 << q);
                }
                if !kernel.is_identity() {
                    self.apply_kernel_idx(kernel, 0, q);
                }
            }
        }
    }

    /// Flushes all pending fused 1-qubit gates whose bit is set in `mask`.
    #[inline]
    pub fn flush_mask_1q(&mut self, mask: usize) {
        let mut dirty = self.pending_1q_mask & (mask as u64);
        while dirty != 0 {
            let q = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            self.flush_qubit_1q(q);
        }
    }

    /// Flushes every pending fused 1-qubit gate into `self.state` in $O(\text{dirty qubits})$.
    #[inline]
    pub fn flush_all_1q(&mut self) {
        if self.pending_1q_mask == 0 {
            return;
        }
        let mut dirty = self.pending_1q_mask;
        while dirty != 0 {
            let q = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            self.flush_qubit_1q(q);
        }
    }

    /// Non-panicking ancilla verification & release returning `Result<(), String>`.
    pub fn try_release_wire(&mut self, wire: &QubitWire) -> Result<(), String> {
        if let Some(&idx) = self.wire_map.get(wire) {
            self.flush_qubit_1q(idx);
        }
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
        self.pending_1q.push(None);
        // Tensor product |psi> (x) |0>: new bit `idx` is 0 for existing amplitudes, 1 for upper half
        let old_len = self.state.len();
        self.state.resize(old_len * 2, Complex::ZERO);
        idx
    }

    /// Verifies that `wire` has been uncomputed to $|0\rangle$ within $10^{-12}$,
    /// unbinds `wire` from `wire_map`, and returns its physical bit index to `free_qubit_pool`.
    pub fn release_wire(&mut self, wire: &QubitWire) {
        if let Some(&idx) = self.wire_map.get(wire) {
            self.flush_qubit_1q(idx);
        }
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
                    let mut ctrl_mask = 0usize;
                    for c in controls {
                        let ci = self.allocate_wire(c.clone(), false);
                        ctrl_mask |= 1usize << ci;
                    }
                    if matches!(kind, MirGateKind::Swap) && targets.len() == 2 {
                        let t0 = self.allocate_wire(targets[0].clone(), false);
                        let t1 = self.allocate_wire(targets[1].clone(), false);
                        self.apply_swap_idx(ctrl_mask, t0, t1);
                    } else if let Some(tw) = targets.first() {
                        let t_idx = self.allocate_wire(tw.clone(), false);
                        self.apply_gate_fused_idx(kind, ctrl_mask, t_idx);
                    }
                }
                MirStmt::Measure { qubit, dst_var } => {
                    let qi = self.allocate_wire(qubit.clone(), false);
                    self.flush_qubit_1q(qi);
                    let outcome = self.measure_deterministic_max_prob(qubit);
                    self.classical_vars.insert(dst_var.clone(), outcome as i64);
                }
                MirStmt::Reset { qubit } => {
                    let qi = self.allocate_wire(qubit.clone(), false);
                    self.flush_qubit_1q(qi);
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
        self.flush_all_1q();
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
            self.apply_swap_idx(ctrl_mask, t0, t1);
            return;
        }

        let Some(target_wire) = targets.first() else {
            return;
        };
        let t_idx = self.wire_map[target_wire];
        self.apply_gate_idx(kind, ctrl_mask, t_idx);
    }

    /// Direct physical-qubit SWAP dispatch (flushes pending 1Q gates on touched wires, parallelized).
    pub fn apply_swap_idx(&mut self, ctrl_mask: usize, t0: usize, t1: usize) {
        if t0 == t1 {
            return;
        }
        self.flush_mask_1q(ctrl_mask | (1usize << t0) | (1usize << t1));
        let dim = 1usize << self.num_qubits;
        let (lo_q, hi_q) = if t0 < t1 { (t0, t1) } else { (t1, t0) };
        let b0_mask = 1usize << lo_q;
        let b1_mask = 1usize << hi_q;
        let hi_step = b1_mask << 1;
        let lo_step = b0_mask << 1;

        if ctrl_mask == 0 {
            let mut hi_base = 0usize;
            while hi_base < dim {
                let mut mid = hi_base;
                let hi_end = hi_base + b1_mask;
                while mid < hi_end {
                    let s0 = mid + b1_mask; // bit hi=1, bit lo=0
                    let s1 = mid + b0_mask; // bit hi=0, bit lo=1
                    for k in 0..b0_mask {
                        self.state.swap(s0 + k, s1 + k);
                    }
                    mid += lo_step;
                }
                hi_base += hi_step;
            }
        } else {
            for basis in 0..dim {
                if (basis & ctrl_mask) == ctrl_mask
                    && (basis & b0_mask) == 0
                    && (basis & b1_mask) != 0
                {
                    let partner = (basis | b0_mask) & !b1_mask;
                    self.state.swap(basis, partner);
                }
            }
        }
    }

    /// Direct physical-qubit gate dispatch WITH lazy 1-qubit gate fusion.
    /// Call `flush_all_1q()` before reading `self.state` directly.
    #[inline]
    pub fn apply_gate_fused_idx(&mut self, kind: &MirGateKind, ctrl_mask: usize, t_idx: usize) {
        let Some(kernel) = GateKernel::from_mir(kind) else {
            return;
        };
        if ctrl_mask == 0 && t_idx < 64 {
            if t_idx >= self.pending_1q.len() {
                self.pending_1q.resize(t_idx + 1, None);
            }
            match self.pending_1q[t_idx] {
                None => {
                    self.pending_1q[t_idx] = Some(kernel);
                    self.pending_1q_mask |= 1u64 << t_idx;
                }
                Some(prev) => {
                    let composed = prev.compose(kernel);
                    if composed.is_identity() {
                        self.pending_1q[t_idx] = None;
                        self.pending_1q_mask &= !(1u64 << t_idx);
                    } else {
                        self.pending_1q[t_idx] = Some(composed);
                    }
                }
            }
            return;
        }
        self.flush_mask_1q(ctrl_mask | (1usize << t_idx));
        self.apply_kernel_idx(kernel, ctrl_mask, t_idx);
    }

    /// Direct physical-qubit single-target gate dispatch (immediate flush — preserves `self.state` invariants).
    pub fn apply_gate_idx(&mut self, kind: &MirGateKind, ctrl_mask: usize, t_idx: usize) {
        let Some(kernel) = GateKernel::from_mir(kind) else {
            return;
        };
        self.flush_mask_1q(ctrl_mask | (1usize << t_idx));
        self.apply_kernel_idx(kernel, ctrl_mask, t_idx);
    }

    /// Executes a specialized [`GateKernel`] directly across `self.state` using strided blocks,
    /// high-control block skipping, and the zero-dep persistent [`thread_pool::SimThreadPool`].
    pub fn apply_kernel_idx(&mut self, kernel: GateKernel, ctrl_mask: usize, t_idx: usize) {
        let dim = 1usize << self.num_qubits;
        let t_bit = 1usize << t_idx;
        let block_len = t_bit << 1;
        let high_ctrl_mask = ctrl_mask & !(block_len - 1);
        let low_ctrl_mask = ctrl_mask & (t_bit - 1);

        let pool = crate::thread_pool::SimThreadPool::global();
        let threads = pool.num_threads();

        if dim >= 32768 && threads > 1 {
            let num_blocks = dim / block_len;
            if num_blocks >= threads {
                // Partition disjoint full blocks across workers (zero contention, L1-cache friendly)
                let base_ptr = SendStatePtr(self.state.as_mut_ptr());
                pool.parallel_for(threads, |wid, nworkers| {
                    let b_start = (num_blocks * wid) / nworkers;
                    let b_end = (num_blocks * (wid + 1)) / nworkers;
                    let mut base = b_start * block_len;
                    let end = b_end * block_len;
                    while base < end {
                        if (base & high_ctrl_mask) == high_ctrl_mask {
                            // SAFETY: Disjoint block ranges `[base .. base + block_len)` per worker.
                            let block = unsafe {
                                std::slice::from_raw_parts_mut(base_ptr.as_ptr().add(base), block_len)
                            };
                            apply_kernel_block(kernel, block, t_bit, low_ctrl_mask);
                        }
                        base += block_len;
                    }
                });
            } else {
                // Top qubits (`num_blocks < threads`): partition the `t_bit` inner pairs across ALL workers!
                let base_ptr = SendStatePtr(self.state.as_mut_ptr());
                pool.parallel_for(threads, |wid, nworkers| {
                    let o_start = (t_bit * wid) / nworkers;
                    let o_end = (t_bit * (wid + 1)) / nworkers;
                    let len = o_end - o_start;
                    if len == 0 {
                        return;
                    }
                    let mut base = 0usize;
                    while base < dim {
                        if (base & high_ctrl_mask) == high_ctrl_mask {
                            // SAFETY: Worker `wid` owns disjoint slices `[base+o_start..base+o_end)` and
                            // `[base+t_bit+o_start..base+t_bit+o_end)` because `o_end <= t_bit`.
                            let lo = unsafe {
                                std::slice::from_raw_parts_mut(
                                    base_ptr.as_ptr().add(base + o_start),
                                    len,
                                )
                            };
                            let hi = unsafe {
                                std::slice::from_raw_parts_mut(
                                    base_ptr.as_ptr().add(base + t_bit + o_start),
                                    len,
                                )
                            };
                            if low_ctrl_mask == 0 {
                                apply_kernel_uncontrolled_pair(kernel, lo, hi);
                            } else {
                                for rel in 0..len {
                                    if ((o_start + rel) & low_ctrl_mask) == low_ctrl_mask {
                                        apply_kernel_single_pair(kernel, &mut lo[rel], &mut hi[rel]);
                                    }
                                }
                            }
                        }
                        base += block_len;
                    }
                });
            }
            return;
        }

        // Fast sequential strided block loop (skips 50% of indices + skips entire high-ctrl=0 blocks)
        let mut base = 0usize;
        while base < dim {
            if (base & high_ctrl_mask) == high_ctrl_mask {
                let block = &mut self.state[base..base + block_len];
                apply_kernel_block(kernel, block, t_bit, low_ctrl_mask);
            }
            base += block_len;
        }
    }

    /// Returns the marginal probability $P(q = |0\rangle)$ for a physical qubit index.
    pub fn prob_zero_idx(&self, idx: usize) -> f64 {
        let mask = 1usize << idx;
        let mut p0 = 0.0;
        for (basis, amp) in self.state.iter().enumerate() {
            if (basis & mask) == 0 {
                p0 += amp.norm_sqr();
            }
        }
        p0
    }

    /// Returns the marginal probability $P(q = |0\rangle)$ for a specific [`QubitWire`].
    pub fn prob_zero(&self, wire: &QubitWire) -> f64 {
        let Some(&idx) = self.wire_map.get(wire) else {
            return 1.0;
        };
        self.prob_zero_idx(idx)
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
        let qi = self.allocate_wire(wire.clone(), false);
        self.flush_qubit_1q(qi);
        self.measure_deterministic_max_prob(wire)
    }

    pub fn reset_wire(&mut self, wire: &QubitWire) {
        let qi = self.allocate_wire(wire.clone(), false);
        self.flush_qubit_1q(qi);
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
