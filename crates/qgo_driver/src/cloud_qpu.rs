//! Live HTTPS Cloud QPU REST Providers (`IonQProvider`, `IbmQuantumProvider`, `AzureQuantumProvider`).
//!
//! Built directly on QGo's zero-dependency `qgo_sim::NetRuntime` (`std::net` + dynamic `libssl` TLS),
//! submitting compiled OpenQASM 3.0, IonQ JSON, or QIR Base Profile payloads to real or mock REST endpoints.

use std::collections::BTreeMap;
use qgo_codegen_qasm::emit_qasm3;
use qgo_codegen_qir::{emit_qir_llvm_with_profile, QirProfile};
use qgo_mir::{MirGateKind, MirModule, MirStmt};
use qgo_opt::flatten_conjugates;
use qgo_sim::NetRuntime;
use qgo_span::json_escape;
use crate::provider::{JobResult, JobSpec, QpuProvider};

/// Parses a flat JSON `"counts": {"00": 512, "11": 512}` object out of a REST response body.
fn parse_counts_from_json(body: &str) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    let Some(idx) = body.find("\"counts\"").or_else(|| body.find("\"histogram\"")) else {
        return counts;
    };
    let rest = &body[idx..];
    let Some(open) = rest.find('{') else {
        return counts;
    };
    let Some(close) = rest[open..].find('}') else {
        return counts;
    };
    let inner = &rest[open + 1..open + close];
    for pair in inner.split(',') {
        let Some((k, v)) = pair.split_once(':') else {
            continue;
        };
        let key = k.trim().trim_matches('"').to_string();
        let val_s = v.trim();
        if let Ok(n) = val_s.parse::<usize>() {
            counts.insert(key, n);
        } else if let Ok(p) = val_s.parse::<f64>() {
            counts.insert(key, (p * 1000.0).round() as usize);
        }
    }
    counts
}

/// IonQ Cloud REST API provider (`POST {base_url}/v0.3/jobs`).
pub struct IonQProvider {
    pub api_key: String,
    pub target: String,
    pub base_url: String,
    pub insecure_tls: bool,
}

impl IonQProvider {
    pub fn from_env() -> Self {
        Self {
            api_key: std::env::var("IONQ_API_KEY").unwrap_or_default(),
            target: std::env::var("IONQ_TARGET").unwrap_or_else(|_| "simulator".to_string()),
            base_url: std::env::var("IONQ_API_URL")
                .unwrap_or_else(|_| "https://api.ionq.co".to_string()),
            insecure_tls: false,
        }
    }
}

impl QpuProvider for IonQProvider {
    fn name(&self) -> &str {
        "ionq-cloud"
    }

    fn submit(&self, mir: &MirModule, spec: &JobSpec) -> Result<JobResult, String> {
        let func = spec
            .entry_func
            .as_deref()
            .and_then(|n| mir.funcs.iter().find(|f| f.name == n))
            .or_else(|| mir.funcs.first())
            .ok_or_else(|| "no entry function in module".to_string())?;

        let flat = flatten_conjugates(&func.body);
        let mut wires = Vec::new();
        for p in &func.params {
            if p.is_quantum {
                for b in 0..p.width.max(1) {
                    wires.push(qgo_mir::QubitWire::new(p.name.clone(), b));
                }
            }
        }
        let mut gates_json = Vec::new();
        for s in &flat {
            if let MirStmt::Gate {
                kind,
                controls,
                targets,
            } = s
            {
                let tidx = targets
                    .first()
                    .and_then(|t| wires.iter().position(|w| w == t))
                    .unwrap_or(0);
                let gname = match kind {
                    MirGateKind::H => "h",
                    MirGateKind::X => "x",
                    MirGateKind::Y => "y",
                    MirGateKind::Z => "z",
                    MirGateKind::S => "s",
                    MirGateKind::Sdg => "si",
                    MirGateKind::T => "t",
                    MirGateKind::Tdg => "ti",
                    MirGateKind::Rx(_) => "rx",
                    MirGateKind::Ry(_) => "ry",
                    MirGateKind::Rz(_) => "rz",
                    MirGateKind::Phase(_) => "rz",
                    MirGateKind::Swap => "swap",
                };
                if controls.is_empty() {
                    gates_json.push(format!("{{\"gate\":\"{}\",\"target\":{}}}", gname, tidx));
                } else {
                    let cidx = wires.iter().position(|w| w == &controls[0]).unwrap_or(0);
                    gates_json.push(format!(
                        "{{\"gate\":\"{}\",\"control\":{},\"target\":{}}}",
                        gname, cidx, tidx
                    ));
                }
            }
        }

        let payload = format!(
            "{{\"target\":\"{}\",\"shots\":{},\"input\":{{\"qubits\":{},\"circuit\":[{}]}}}}",
            json_escape(&self.target),
            spec.shots,
            wires.len().max(1),
            gates_json.join(",")
        );
        let url = format!("{}/v0.3/jobs", self.base_url.trim_end_matches('/'));
        let headers = format!(
            "Authorization: apiKey {}\nContent-Type: application/json\n",
            self.api_key
        );

        let mut rt = NetRuntime::new();
        let res = rt.http_request_raw("POST", &url, &headers, &payload, self.insecure_tls);
        if !res[4].is_empty() {
            return Err(format!("IonQ HTTP request failed: {}", res[4]));
        }
        let code: u16 = res[0].parse().unwrap_or(0);
        if !(200..300).contains(&code) {
            return Err(format!("IonQ API returned HTTP {}: {}", code, res[3]));
        }

        Ok(JobResult {
            backend_name: self.name().to_string(),
            entry_func: func.name.clone(),
            shots: spec.shots,
            counts: parse_counts_from_json(&res[3]),
            inserted_swaps: 0,
            exported_payload: Some(payload),
        })
    }
}

/// IBM Quantum Runtime REST API provider submitting OpenQASM 3.0 (`POST {base_url}/v1/jobs`).
pub struct IbmQuantumProvider {
    pub token: String,
    pub backend: String,
    pub base_url: String,
    pub insecure_tls: bool,
}

impl IbmQuantumProvider {
    pub fn from_env() -> Self {
        Self {
            token: std::env::var("IBM_QUANTUM_TOKEN").unwrap_or_default(),
            backend: std::env::var("IBM_QUANTUM_BACKEND")
                .unwrap_or_else(|_| "ibm_brisbane".to_string()),
            base_url: std::env::var("IBM_QUANTUM_URL")
                .unwrap_or_else(|_| "https://api.quantum-computing.ibm.com/runtime".to_string()),
            insecure_tls: false,
        }
    }
}

impl QpuProvider for IbmQuantumProvider {
    fn name(&self) -> &str {
        "ibm-quantum-runtime"
    }

    fn submit(&self, mir: &MirModule, spec: &JobSpec) -> Result<JobResult, String> {
        let entry = spec
            .entry_func
            .clone()
            .or_else(|| mir.funcs.first().map(|f| f.name.clone()))
            .unwrap_or_else(|| "main".to_string());
        let qasm = emit_qasm3(mir);
        let payload = format!(
            "{{\"program_id\":\"sampler\",\"backend\":\"{}\",\"params\":{{\"shots\":{},\"circuits\":[\"{}\"]}}}}",
            json_escape(&self.backend),
            spec.shots,
            json_escape(&qasm)
        );
        let url = format!("{}/v1/jobs", self.base_url.trim_end_matches('/'));
        let headers = format!(
            "Authorization: Bearer {}\nContent-Type: application/json\n",
            self.token
        );

        let mut rt = NetRuntime::new();
        let res = rt.http_request_raw("POST", &url, &headers, &payload, self.insecure_tls);
        if !res[4].is_empty() {
            return Err(format!("IBM Quantum HTTP request failed: {}", res[4]));
        }
        let code: u16 = res[0].parse().unwrap_or(0);
        if !(200..300).contains(&code) {
            return Err(format!("IBM Quantum API returned HTTP {}: {}", code, res[3]));
        }

        Ok(JobResult {
            backend_name: self.name().to_string(),
            entry_func: entry,
            shots: spec.shots,
            counts: parse_counts_from_json(&res[3]),
            inserted_swaps: 0,
            exported_payload: Some(qasm),
        })
    }
}

/// Azure Quantum REST API provider submitting QIR Base Profile LLVM IR (`POST {base_url}/jobs`).
pub struct AzureQuantumProvider {
    pub token: String,
    pub target: String,
    pub base_url: String,
    pub insecure_tls: bool,
}

impl AzureQuantumProvider {
    pub fn from_env() -> Self {
        Self {
            token: std::env::var("AZURE_QUANTUM_TOKEN").unwrap_or_default(),
            target: std::env::var("AZURE_QUANTUM_TARGET")
                .unwrap_or_else(|_| "quantinuum.sim.h1-1e".to_string()),
            base_url: std::env::var("AZURE_QUANTUM_URL")
                .unwrap_or_else(|_| "https://eastus.quantum.azure.com".to_string()),
            insecure_tls: false,
        }
    }
}

impl QpuProvider for AzureQuantumProvider {
    fn name(&self) -> &str {
        "azure-quantum-qir"
    }

    fn submit(&self, mir: &MirModule, spec: &JobSpec) -> Result<JobResult, String> {
        let entry = spec
            .entry_func
            .clone()
            .or_else(|| mir.funcs.first().map(|f| f.name.clone()))
            .unwrap_or_else(|| "main".to_string());
        let qir = emit_qir_llvm_with_profile(mir, QirProfile::Base);
        let payload = format!(
            "{{\"target\":\"{}\",\"inputDataFormat\":\"qir.v1\",\"shots\":{},\"inputData\":\"{}\"}}",
            json_escape(&self.target),
            spec.shots,
            json_escape(&qir)
        );
        let url = format!("{}/jobs", self.base_url.trim_end_matches('/'));
        let headers = format!(
            "Authorization: Bearer {}\nContent-Type: application/json\n",
            self.token
        );

        let mut rt = NetRuntime::new();
        let res = rt.http_request_raw("POST", &url, &headers, &payload, self.insecure_tls);
        if !res[4].is_empty() {
            return Err(format!("Azure Quantum HTTP request failed: {}", res[4]));
        }
        let code: u16 = res[0].parse().unwrap_or(0);
        if !(200..300).contains(&code) {
            return Err(format!("Azure Quantum API returned HTTP {}: {}", code, res[3]));
        }

        Ok(JobResult {
            backend_name: self.name().to_string(),
            entry_func: entry,
            shots: spec.shots,
            counts: parse_counts_from_json(&res[3]),
            inserted_swaps: 0,
            exported_payload: Some(qir),
        })
    }
}
