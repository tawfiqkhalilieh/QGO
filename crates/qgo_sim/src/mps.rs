//! `qgo_sim::mps`: Bond-Dimension-Truncated Matrix Product State (MPS) Tensor-Network Simulator.
//!
//! Represents an $N$-qubit quantum state as a chain of site tensors $A^{[i]}_{l, s, r}$
//! ($s \in \{0, 1\}$, left/right bond dimensions $\chi_L, \chi_R \le \chi_{\max}$), enabling
//! efficient simulation of 50–100+ qubit low-entanglement circuits (GHZ states, linear VQE ansätze,
//! 1D quantum spin chains).

use qgo_mir::MirGateKind;
use crate::{gate_matrix_2x2, Complex, Rng};

/// Single site tensor `A[left * 2 * right_dim + phys * right_dim + right]`.
#[derive(Debug, Clone)]
pub struct SiteTensor {
    pub left_dim: usize,
    pub right_dim: usize,
    pub data: Vec<Complex>,
}

impl SiteTensor {
    fn get(&self, l: usize, s: usize, r: usize) -> Complex {
        self.data[(l * 2 + s) * self.right_dim + r]
    }
    fn set(&mut self, l: usize, s: usize, r: usize, val: Complex) {
        self.data[(l * 2 + s) * self.right_dim + r] = val;
    }
}

/// Matrix Product State (MPS) tensor-network quantum simulator.
#[derive(Debug, Clone)]
pub struct MpsSim {
    pub num_qubits: usize,
    pub max_bond_dim: usize,
    pub sites: Vec<SiteTensor>,
    pub rng: Rng,
}

impl MpsSim {
    /// Initializes an `num_qubits`-qubit MPS in the product state $|00\dots 0\rangle$.
    pub fn new(num_qubits: usize, max_bond_dim: usize, seed: u64) -> Self {
        let mut sites = Vec::with_capacity(num_qubits);
        for _ in 0..num_qubits {
            let mut data = vec![Complex::ZERO; 2];
            data[0] = Complex::ONE; // |0>
            sites.push(SiteTensor {
                left_dim: 1,
                right_dim: 1,
                data,
            });
        }
        Self {
            num_qubits,
            max_bond_dim: max_bond_dim.max(1),
            sites,
            rng: Rng::from_seed(seed),
        }
    }

    /// Applies any 1-qubit unitary gate to site `q` in $O(\chi^2)$ time.
    pub fn apply_1q(&mut self, q: usize, kind: &MirGateKind) {
        let (u00, u01, u10, u11) = gate_matrix_2x2(kind);
        let site = &mut self.sites[q];
        for l in 0..site.left_dim {
            for r in 0..site.right_dim {
                let a0 = site.get(l, 0, r);
                let a1 = site.get(l, 1, r);
                site.set(l, 0, r, u00 * a0 + u01 * a1);
                site.set(l, 1, r, u10 * a0 + u11 * a1);
            }
        }
    }

    /// Applies an adjacent 2-qubit gate `CX(q, q + 1)` (or `CX(q + 1, q)`) using exact two-site
    /// contraction + modified Gram-Schmidt QR/SVD compression capped at `max_bond_dim`.
    pub fn apply_cx_adjacent(&mut self, c: usize, t: usize) {
        assert_eq!(c.abs_diff(t), 1, "MPS native CX requires adjacent sites");
        let left_site = c.min(t);
        let right_site = left_site + 1;
        let ctrl_is_left = c == left_site;

        let dl = self.sites[left_site].left_dim;
        let dm = self.sites[left_site].right_dim;
        let dr = self.sites[right_site].right_dim;

        // 1. Contract theta[l, s0, s1, r] = sum_m A[l, s0, m] * B[m, s1, r]
        let rows = dl * 2;
        let cols = 2 * dr;
        let mut theta = vec![Complex::ZERO; rows * cols];
        for l in 0..dl {
            for s0 in 0..2 {
                for s1 in 0..2 {
                    for r in 0..dr {
                        let mut sum = Complex::ZERO;
                        for m in 0..dm {
                            sum = sum
                                + self.sites[left_site].get(l, s0, m)
                                    * self.sites[right_site].get(m, s1, r);
                        }
                        // Apply CX permutation directly while populating theta!
                        let (ns0, ns1) = if ctrl_is_left {
                            (s0, s1 ^ s0)
                        } else {
                            (s0 ^ s1, s1)
                        };
                        theta[(l * 2 + ns0) * cols + (ns1 * dr + r)] = sum;
                    }
                }
            }
        }

        // 2. Factor theta (rows x cols) = Q (rows x k) * R (k x cols) via pivoted Modified Gram-Schmidt
        //    retaining non-zero linearly independent basis vectors up to `max_bond_dim`!
        let max_k = rows.min(cols).min(self.max_bond_dim);
        let mut q_cols: Vec<Vec<Complex>> = Vec::with_capacity(max_k);
        let mut r_rows: Vec<Vec<Complex>> = Vec::with_capacity(max_k);

        // Residual columns matrix (transposed for cache-friendly column norms)
        let mut rem = theta.clone();
        for _ in 0..max_k {
            // Find column with maximum norm
            let mut best_col = 0usize;
            let mut best_norm_sq = 0.0f64;
            for c_idx in 0..cols {
                let mut nsq = 0.0;
                for r_idx in 0..rows {
                    nsq += rem[r_idx * cols + c_idx].norm_sqr();
                }
                if nsq > best_norm_sq {
                    best_norm_sq = nsq;
                    best_col = c_idx;
                }
            }
            if best_norm_sq < 1e-24 {
                break;
            }
            let inv_norm = 1.0 / best_norm_sq.sqrt();
            let mut u = vec![Complex::ZERO; rows];
            for r_idx in 0..rows {
                u[r_idx] = rem[r_idx * cols + best_col] * inv_norm;
            }
            // Re-orthogonalize against previous q_cols
            for prev in &q_cols {
                let mut dot = Complex::ZERO;
                for r_idx in 0..rows {
                    dot = dot + prev[r_idx].conj() * u[r_idx];
                }
                for r_idx in 0..rows {
                    u[r_idx] = u[r_idx] - prev[r_idx] * dot;
                }
            }
            let u_norm_sq: f64 = u.iter().map(|v| v.norm_sqr()).sum();
            if u_norm_sq < 1e-24 {
                break;
            }
            let inv_u = 1.0 / u_norm_sq.sqrt();
            for v in &mut u {
                *v = *v * inv_u;
            }

            // Project row of R: r_row[c] = <u, rem[:, c]>
            let mut r_row = vec![Complex::ZERO; cols];
            for c_idx in 0..cols {
                let mut dot = Complex::ZERO;
                for r_idx in 0..rows {
                    dot = dot + u[r_idx].conj() * rem[r_idx * cols + c_idx];
                }
                r_row[c_idx] = dot;
                for r_idx in 0..rows {
                    rem[r_idx * cols + c_idx] = rem[r_idx * cols + c_idx] - u[r_idx] * dot;
                }
            }

            q_cols.push(u);
            r_rows.push(r_row);
        }

        let new_k = q_cols.len().max(1);
        let mut new_left = vec![Complex::ZERO; dl * 2 * new_k];
        for l in 0..dl {
            for s0 in 0..2 {
                let r_idx = l * 2 + s0;
                for k in 0..q_cols.len() {
                    new_left[(l * 2 + s0) * new_k + k] = q_cols[k][r_idx];
                }
            }
        }
        let mut new_right = vec![Complex::ZERO; new_k * 2 * dr];
        for k in 0..r_rows.len() {
            for s1 in 0..2 {
                for r in 0..dr {
                    new_right[(k * 2 + s1) * dr + r] = r_rows[k][s1 * dr + r];
                }
            }
        }

        self.sites[left_site] = SiteTensor {
            left_dim: dl,
            right_dim: new_k,
            data: new_left,
        };
        self.sites[right_site] = SiteTensor {
            left_dim: new_k,
            right_dim: dr,
            data: new_right,
        };
    }

    /// Evaluates the exact complex amplitude $\langle b_0 b_1 \dots b_{n-1} | \psi \rangle$
    /// for a computational basis bitstring `bits` in $O(N \chi^2)$ time!
    pub fn amplitude(&self, bits: &[u8]) -> Complex {
        let mut vec = vec![Complex::ONE]; // 1 x 1 boundary
        for (q, &b) in bits.iter().enumerate() {
            let site = &self.sites[q];
            let s = (b & 1) as usize;
            let mut next = vec![Complex::ZERO; site.right_dim];
            for (l, &vl) in vec.iter().enumerate().take(site.left_dim) {
                for (r, nr) in next.iter_mut().enumerate().take(site.right_dim) {
                    *nr = *nr + vl * site.get(l, s, r);
                }
            }
            vec = next;
        }
        vec.first().copied().unwrap_or(Complex::ZERO)
    }

    /// Returns the maximum bond dimension currently used across the MPS chain.
    pub fn max_current_bond(&self) -> usize {
        self.sites
            .iter()
            .map(|s| s.right_dim)
            .max()
            .unwrap_or(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mps_simulates_60_qubit_ghz_state_in_milliseconds() {
        // 60 qubits = 2^60 (~10^18) statevector amplitudes (impossible for dense statevector!),
        // but exact bond dimension chi = 2 in MPS!
        let n = 60;
        let mut mps = MpsSim::new(n, 16, 42);
        mps.apply_1q(0, &MirGateKind::H);
        for i in 0..(n - 1) {
            mps.apply_cx_adjacent(i, i + 1);
        }
        assert_eq!(mps.max_current_bond(), 2);

        let all_zero = vec![0u8; n];
        let all_one = vec![1u8; n];
        let mut mixed = vec![0u8; n];
        mixed[30] = 1;

        assert!((mps.amplitude(&all_zero).norm_sqr() - 0.5).abs() < 1e-12);
        assert!((mps.amplitude(&all_one).norm_sqr() - 0.5).abs() < 1e-12);
        assert!(mps.amplitude(&mixed).norm_sqr() < 1e-12);
    }
}
