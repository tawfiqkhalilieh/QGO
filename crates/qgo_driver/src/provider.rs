//! Pluggable QPU / Simulator Execution Provider abstraction (`QpuProvider`).
//!
//! Decouples compiled QGo circuits (`MirModule`) from execution backends:
//! - [`LocalSimProvider`]: exact Born-rule shot sampling (with optional SABRE device routing & noise model)
//! - [`OpenQasmExportProvider`]: exports OpenQASM 3.0 / 2.0 job payloads for hardware submission
//! - [`QirExportProvider`]: exports QIR LLVM IR payloads for Azure Quantum / Quantinuum / IonQ

use std::collections::BTreeMap;
use qgo_codegen_qasm::{emit_qasm2, emit_qasm3};
use qgo_codegen_qir::{emit_qir_llvm_with_profile, QirProfile};
use qgo_mir::{MirFunc, MirModule};
use qgo_sim::{sample_noisy_shots, NoiseModel, StatevectorSim};
use qgo_transpile::{transpile_circuit, DeviceTarget};

#[derive(Debug, Clone)]
pub struct JobSpec {
    pub entry_func: Option<String>,
    pub shots: usize,
    pub seed: u64,
    pub device: Option<DeviceTarget>,
    pub noise: Option<NoiseModel>,
}

impl Default for JobSpec {
    fn default() -> Self {
        Self {
            entry_func: None,
            shots: 1024,
            seed: 42,
            device: None,
            noise: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct JobResult {
    pub backend_name: String,
    pub entry_func: String,
    pub shots: usize,
    pub counts: BTreeMap<String, usize>,
    pub inserted_swaps: usize,
    pub exported_payload: Option<String>,
}

pub trait QpuProvider {
    fn name(&self) -> &str;
    fn submit(&self, mir: &MirModule, spec: &JobSpec) -> Result<JobResult, String>;
}

/// Local exact statevector & noisy Monte-Carlo trajectory QPU simulator provider.
pub struct LocalSimProvider;

impl QpuProvider for LocalSimProvider {
    fn name(&self) -> &str {
        "qgo-local-sim"
    }

    fn submit(&self, mir: &MirModule, spec: &JobSpec) -> Result<JobResult, String> {
        let func: &MirFunc = if let Some(ref name) = spec.entry_func {
            mir.funcs
                .iter()
                .find(|f| f.name == *name)
                .ok_or_else(|| format!("entry function `{}` not found", name))?
        } else {
            mir.funcs
                .first()
                .ok_or_else(|| "module contains no functions".to_string())?
        };

        let mut inserted_swaps = 0usize;
        let mut effective_func = func.clone();
        if let Some(ref dev) = spec.device {
            let routed = transpile_circuit(&func.body, dev)?;
            inserted_swaps = routed.inserted_swaps;
            effective_func.body = routed.stmts;
            if !routed.final_layout.is_empty() {
                effective_func.params = vec![qgo_mir::MirParam {
                    name: "phys".to_string(),
                    width: routed.final_layout.len(),
                    is_quantum: true,
                }];
            }
        }

        let counts = if let Some(noise) = spec.noise {
            sample_noisy_shots(&effective_func, noise, spec.shots, spec.seed)
        } else {
            StatevectorSim::sample_shots(&effective_func, spec.shots, spec.seed)
        };

        Ok(JobResult {
            backend_name: self.name().to_string(),
            entry_func: func.name.clone(),
            shots: spec.shots,
            counts,
            inserted_swaps,
            exported_payload: None,
        })
    }
}

/// Hardware-submission payload exporter producing OpenQASM 3.0 or 2.0.
pub struct OpenQasmExportProvider {
    pub version_2: bool,
}

impl QpuProvider for OpenQasmExportProvider {
    fn name(&self) -> &str {
        if self.version_2 {
            "qgo-openqasm2-export"
        } else {
            "qgo-openqasm3-export"
        }
    }

    fn submit(&self, mir: &MirModule, spec: &JobSpec) -> Result<JobResult, String> {
        let entry = spec
            .entry_func
            .clone()
            .or_else(|| mir.funcs.first().map(|f| f.name.clone()))
            .unwrap_or_else(|| "main".to_string());
        let payload = if self.version_2 {
            emit_qasm2(mir)
        } else {
            emit_qasm3(mir)
        };
        Ok(JobResult {
            backend_name: self.name().to_string(),
            entry_func: entry,
            shots: spec.shots,
            counts: BTreeMap::new(),
            inserted_swaps: 0,
            exported_payload: Some(payload),
        })
    }
}

/// Hardware-submission payload exporter producing QIR LLVM IR (Base or Adaptive profile).
pub struct QirExportProvider {
    pub profile: QirProfile,
}

impl QpuProvider for QirExportProvider {
    fn name(&self) -> &str {
        match self.profile {
            QirProfile::Base => "qgo-qir-base-export",
            QirProfile::Adaptive => "qgo-qir-adaptive-export",
        }
    }

    fn submit(&self, mir: &MirModule, spec: &JobSpec) -> Result<JobResult, String> {
        let entry = spec
            .entry_func
            .clone()
            .or_else(|| mir.funcs.first().map(|f| f.name.clone()))
            .unwrap_or_else(|| "main".to_string());
        let payload = emit_qir_llvm_with_profile(mir, self.profile);
        Ok(JobResult {
            backend_name: self.name().to_string(),
            entry_func: entry,
            shots: spec.shots,
            counts: BTreeMap::new(),
            inserted_swaps: 0,
            exported_payload: Some(payload),
        })
    }
}
