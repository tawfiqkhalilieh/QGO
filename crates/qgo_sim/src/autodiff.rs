//! `qgo_sim::autodiff`: Variational Quantum Differentiation (Exact Parameter-Shift & Fast Adjoint)
//! and Classical Optimizers (`AdamOptimizer`) for VQE, QAOA, and Quantum Machine Learning.

use std::f64::consts::FRAC_PI_2;
use qgo_mir::{MirGateKind, QubitWire};
use crate::{Complex, StatevectorSim};

/// A single weighted Pauli string term $c_i P_i$ (e.g. `(-1.0, "ZZ")`).
#[derive(Debug, Clone)]
pub struct PauliTerm {
    pub coeff: f64,
    pub pauli: String,
}

/// Multi-term Pauli Hamiltonian $H = \sum_i c_i P_i$.
#[derive(Debug, Clone)]
pub struct Hamiltonian {
    pub terms: Vec<PauliTerm>,
}

impl Hamiltonian {
    pub fn new(terms: Vec<(f64, &str)>) -> Self {
        Self {
            terms: terms
                .into_iter()
                .map(|(coeff, p)| PauliTerm {
                    coeff,
                    pauli: p.to_string(),
                })
                .collect(),
        }
    }
}

/// Parameterized variational gate operation referencing parameter index `param_idx`.
#[derive(Debug, Clone)]
pub enum ParamOp {
    H(usize),
    X(usize),
    CX(usize, usize),
    CZ(usize, usize),
    Rx { param: usize, qubit: usize },
    Ry { param: usize, qubit: usize },
    Rz { param: usize, qubit: usize },
}

/// Parameterized variational quantum circuit ansatz $U(\vec{\theta})$.
#[derive(Debug, Clone)]
pub struct ParamCircuit {
    pub num_qubits: usize,
    pub num_params: usize,
    pub ops: Vec<ParamOp>,
}

impl ParamCircuit {
    pub fn new(num_qubits: usize, num_params: usize) -> Self {
        Self {
            num_qubits,
            num_params,
            ops: Vec::new(),
        }
    }

    pub fn push(&mut self, op: ParamOp) {
        self.ops.push(op);
    }

    fn wires(&self) -> Vec<QubitWire> {
        (0..self.num_qubits)
            .map(|i| QubitWire::new("q", i))
            .collect()
    }

    /// Evaluates $|\psi(\vec{\theta})\rangle = U(\vec{\theta})|0\dots0\rangle$.
    pub fn run_state(&self, params: &[f64]) -> StatevectorSim {
        let mut sim = StatevectorSim::new();
        let wires = self.wires();
        for w in &wires {
            sim.allocate_wire(w.clone(), false);
        }
        for op in &self.ops {
            apply_param_op(&mut sim, &wires, op, params, false);
        }
        sim
    }

    /// Computes exact expectation value $\langle \psi(\vec{\theta}) | H | \psi(\vec{\theta}) \rangle$.
    pub fn expectation(&self, ham: &Hamiltonian, params: &[f64]) -> f64 {
        let sim = self.run_state(params);
        let wires = self.wires();
        ham.terms
            .iter()
            .map(|t| t.coeff * sim.expect_pauli(&t.pauli, &wires))
            .sum()
    }

    /// Computes exact analytic gradient via the **Parameter-Shift Rule**:
    /// $\frac{\partial \langle H \rangle}{\partial \theta_k} = \frac{1}{2}\left[\langle H \rangle(\theta_k + \frac{\pi}{2}) - \langle H \rangle(\theta_k - \frac{\pi}{2})\right]$.
    pub fn parameter_shift_grad(&self, ham: &Hamiltonian, params: &[f64]) -> Vec<f64> {
        let mut grad = vec![0.0; self.num_params];
        let mut p_plus = params.to_vec();
        let mut p_minus = params.to_vec();
        for k in 0..self.num_params {
            p_plus[k] = params[k] + FRAC_PI_2;
            p_minus[k] = params[k] - FRAC_PI_2;
            let e_plus = self.expectation(ham, &p_plus);
            let e_minus = self.expectation(ham, &p_minus);
            grad[k] = 0.5 * (e_plus - e_minus);
            p_plus[k] = params[k];
            p_minus[k] = params[k];
        }
        grad
    }

    /// Computes exact analytic gradient in a single $O(G)$ reverse pass via **Adjoint Differentiation**:
    /// maintains $|\phi\rangle = U|0\rangle$ and $|\lambda\rangle = H|\phi\rangle$, uncomputing each gate
    /// in reverse and accumulating $2\,\mathrm{Re}\langle \lambda | (-i/2 P_k) | \phi \rangle$.
    pub fn adjoint_grad(&self, ham: &Hamiltonian, params: &[f64]) -> Vec<f64> {
        let mut phi = self.run_state(params);
        let wires = self.wires();
        let dim = phi.state.len();

        // Build |lambda> = H |phi>
        let mut lam = phi.clone();
        lam.state = vec![Complex::ZERO; dim];
        for term in &ham.terms {
            let mut term_sv = phi.clone();
            for (ch, w) in term.pauli.chars().zip(wires.iter()) {
                match ch {
                    'X' | 'x' => term_sv.apply_gate(&MirGateKind::X, &[], std::slice::from_ref(w)),
                    'Y' | 'y' => term_sv.apply_gate(&MirGateKind::Y, &[], std::slice::from_ref(w)),
                    'Z' | 'z' => term_sv.apply_gate(&MirGateKind::Z, &[], std::slice::from_ref(w)),
                    _ => {}
                }
            }
            for i in 0..dim {
                lam.state[i] = lam.state[i] + Complex::new(term.coeff, 0.0) * term_sv.state[i];
            }
        }

        let mut grad = vec![0.0; self.num_params];
        for op in self.ops.iter().rev() {
            // Uncompute op on |phi> first: |phi> <- U_j^dag |phi>
            apply_param_op(&mut phi, &wires, op, params, true);

            // For parameterized Pauli rotation exp(-i theta/2 P):
            // d/dtheta [U_j] |phi_prev> = (-i/2) P U_j |phi_prev>, and since P commutes with U_j,
            // <lam_curr | dU_j | phi_prev> = <lam_prev | (-i/2) P | phi_prev>
            match *op {
                ParamOp::Rx { param, qubit } => {
                    apply_param_op(&mut lam, &wires, op, params, true);
                    grad[param] += deriv_pauli_inner(&lam, &phi, &wires[qubit], &MirGateKind::X);
                }
                ParamOp::Ry { param, qubit } => {
                    apply_param_op(&mut lam, &wires, op, params, true);
                    grad[param] += deriv_pauli_inner(&lam, &phi, &wires[qubit], &MirGateKind::Y);
                }
                ParamOp::Rz { param, qubit } => {
                    apply_param_op(&mut lam, &wires, op, params, true);
                    grad[param] += deriv_pauli_inner(&lam, &phi, &wires[qubit], &MirGateKind::Z);
                }
                _ => {
                    apply_param_op(&mut lam, &wires, op, params, true);
                }
            }
        }
        grad
    }
}

fn apply_param_op(
    sim: &mut StatevectorSim,
    wires: &[QubitWire],
    op: &ParamOp,
    params: &[f64],
    inverse: bool,
) {
    let sign = if inverse { -1.0 } else { 1.0 };
    match *op {
        ParamOp::H(q) => sim.apply_gate(&MirGateKind::H, &[], std::slice::from_ref(&wires[q])),
        ParamOp::X(q) => sim.apply_gate(&MirGateKind::X, &[], std::slice::from_ref(&wires[q])),
        ParamOp::CX(c, t) => sim.apply_gate(
            &MirGateKind::X,
            std::slice::from_ref(&wires[c]),
            std::slice::from_ref(&wires[t]),
        ),
        ParamOp::CZ(c, t) => sim.apply_gate(
            &MirGateKind::Z,
            std::slice::from_ref(&wires[c]),
            std::slice::from_ref(&wires[t]),
        ),
        ParamOp::Rx { param, qubit } => sim.apply_gate(
            &MirGateKind::Rx(sign * params[param]),
            &[],
            std::slice::from_ref(&wires[qubit]),
        ),
        ParamOp::Ry { param, qubit } => sim.apply_gate(
            &MirGateKind::Ry(sign * params[param]),
            &[],
            std::slice::from_ref(&wires[qubit]),
        ),
        ParamOp::Rz { param, qubit } => sim.apply_gate(
            &MirGateKind::Rz(sign * params[param]),
            &[],
            std::slice::from_ref(&wires[qubit]),
        ),
    }
}

/// Computes $2\,\mathrm{Re}\langle \lambda | (-\frac{i}{2} P) | \phi \rangle = \mathrm{Im}\langle \lambda | P | \phi \rangle$.
fn deriv_pauli_inner(
    lam: &StatevectorSim,
    phi: &StatevectorSim,
    wire: &QubitWire,
    pauli: &MirGateKind,
) -> f64 {
    let mut p_phi = phi.clone();
    p_phi.apply_gate(pauli, &[], std::slice::from_ref(wire));
    let mut inner = Complex::ZERO;
    for (&l, &p) in lam.state.iter().zip(p_phi.state.iter()) {
        inner = inner + l.conj() * p;
    }
    // 2 * Re((-i/2) * (re + i*im)) = 2 * (im / 2) = im
    inner.im
}

/// Classical Adam optimizer for variational quantum eigensolvers (VQE / QAOA).
#[derive(Debug, Clone)]
pub struct AdamOptimizer {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub t: usize,
    pub m: Vec<f64>,
    pub v: Vec<f64>,
}

impl AdamOptimizer {
    pub fn new(num_params: usize, lr: f64) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            t: 0,
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
        }
    }

    pub fn step(&mut self, params: &mut [f64], grads: &[f64]) {
        self.t += 1;
        let b1t = 1.0 - self.beta1.powi(self.t as i32);
        let b2t = 1.0 - self.beta2.powi(self.t as i32);
        for i in 0..params.len() {
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * grads[i];
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * grads[i] * grads[i];
            let m_hat = self.m[i] / b1t;
            let v_hat = self.v[i] / b2t;
            params[i] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
        }
    }
}
