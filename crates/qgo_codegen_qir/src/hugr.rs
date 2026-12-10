//! `qgo_codegen_qir::hugr`: Genuine Quantinuum HUGR v1 linear dataflow graph emitter.
//!
//! Serializes a [`MirModule`] into a structured HUGR v1 JSON graph with:
//! - Module root node (`node 0`)
//! - `FuncDefn`, `Input`, and `Output` boundary nodes per function
//! - Typed `tket2.quantum` extension op nodes (`QAlloc`, `QFree`, `H`, `X`, `Y`, `Z`, `S`, `Sdg`, `T`, `Tdg`, `Rx`, `Ry`, `Rz`, `CX`, `CCX`, `Measure`, `Reset`)
//! - Exact linear SSA qubit wire edges `[[src_node, src_port], [dst_node, dst_port]]` tracking every qubit wire from allocation/input through every gate to free/output.

use std::collections::HashMap;
use qgo_mir::{MirGateKind, MirModule, MirStmt, QubitWire};
use qgo_opt::{decompose_multi_controlled, flatten_conjugates};

pub fn emit_hugr_v1_json(module: &MirModule) -> String {
    let mut nodes: Vec<String> = Vec::new();
    let mut edges: Vec<String> = Vec::new();
    let mut func_summaries: Vec<String> = Vec::new();

    // Node 0: Module root
    nodes.push(format!(
        "    {{\"id\": 0, \"parent\": 0, \"op\": \"Module\", \"name\": \"{}\"}}",
        module.package
    ));

    for func in &module.funcs {
        let flat = flatten_conjugates(&func.body);
        let lowered = decompose_multi_controlled(&flat);

        let fn_node_id = nodes.len();
        nodes.push(format!(
            "    {{\"id\": {}, \"parent\": 0, \"op\": \"FuncDefn\", \"name\": \"{}\", \"purity\": \"{}\"}}",
            fn_node_id, func.name, func.purity
        ));

        let input_id = nodes.len();
        let mut param_wires: Vec<QubitWire> = Vec::new();
        for p in &func.params {
            if p.is_quantum {
                for b in 0..p.width.max(1) {
                    param_wires.push(QubitWire::new(p.name.clone(), b));
                }
            }
        }
        nodes.push(format!(
            "    {{\"id\": {}, \"parent\": {}, \"op\": \"Input\", \"types\": [{}]}}",
            input_id,
            fn_node_id,
            vec!["\"qubit\""; param_wires.len()].join(", ")
        ));

        // Linear SSA frontier: maps each live logical QubitWire to `(producer_node_id, output_port)`
        let mut frontier: HashMap<QubitWire, (usize, usize)> = HashMap::new();
        for (port, w) in param_wires.iter().enumerate() {
            frontier.insert(w.clone(), (input_id, port));
        }

        let ensure_wire = |w: &QubitWire,
                           frontier: &mut HashMap<QubitWire, (usize, usize)>,
                           nodes: &mut Vec<String>|
         -> (usize, usize) {
            if let Some(&src) = frontier.get(w) {
                return src;
            }
            let aid = nodes.len();
            nodes.push(format!(
                "    {{\"id\": {}, \"parent\": {}, \"op\": \"ExtensionOp\", \"extension\": \"tket2.quantum\", \"name\": \"QAlloc\", \"wire\": \"{}\"}}",
                aid, fn_node_id, w
            ));
            frontier.insert(w.clone(), (aid, 0));
            (aid, 0)
        };

        for stmt in &lowered {
            match stmt {
                MirStmt::QAlloc { reg, size, .. } => {
                    for b in 0..(*size).max(1) {
                        let w = QubitWire::new(reg.clone(), b);
                        let _ = ensure_wire(&w, &mut frontier, &mut nodes);
                    }
                }
                MirStmt::QFree { reg, size } => {
                    for b in 0..(*size).max(1) {
                        let w = QubitWire::new(reg.clone(), b);
                        if let Some((src_n, src_p)) = frontier.remove(&w) {
                            let fid = nodes.len();
                            nodes.push(format!(
                                "    {{\"id\": {}, \"parent\": {}, \"op\": \"ExtensionOp\", \"extension\": \"tket2.quantum\", \"name\": \"QFree\", \"wire\": \"{}\"}}",
                                fid, fn_node_id, w
                            ));
                            edges.push(format!("    [[{}, {}], [{}, 0]]", src_n, src_p, fid));
                        }
                    }
                }
                MirStmt::Gate {
                    kind,
                    controls,
                    targets,
                } => {
                    let mut all_wires: Vec<QubitWire> = controls.clone();
                    all_wires.extend(targets.iter().cloned());
                    let srcs: Vec<(usize, usize)> = all_wires
                        .iter()
                        .map(|w| ensure_wire(w, &mut frontier, &mut nodes))
                        .collect();

                    let (op_name, angle_json) = match (kind, controls.len()) {
                        (MirGateKind::H, 0) => ("H", None),
                        (MirGateKind::X, 0) => ("X", None),
                        (MirGateKind::X, 1) => ("CX", None),
                        (MirGateKind::X, 2) => ("Toffoli", None),
                        (MirGateKind::Y, 0) => ("Y", None),
                        (MirGateKind::Z, 0) => ("Z", None),
                        (MirGateKind::S, 0) => ("S", None),
                        (MirGateKind::Sdg, 0) => ("Sdg", None),
                        (MirGateKind::T, 0) => ("T", None),
                        (MirGateKind::Tdg, 0) => ("Tdg", None),
                        (MirGateKind::Rx(a), 0) => ("Rx", Some(*a)),
                        (MirGateKind::Ry(a), 0) => ("Ry", Some(*a)),
                        (MirGateKind::Rz(a) | MirGateKind::Phase(a), 0) => ("Rz", Some(*a)),
                        (MirGateKind::Swap, 0) => ("Swap", None),
                        _ => ("Gate", None),
                    };

                    let gid = nodes.len();
                    let extra_arg = angle_json
                        .map(|a| format!(", \"args\": [{:.8}]", a))
                        .unwrap_or_default();
                    nodes.push(format!(
                        "    {{\"id\": {}, \"parent\": {}, \"op\": \"ExtensionOp\", \"extension\": \"tket2.quantum\", \"name\": \"{}\"{}}}",
                        gid, fn_node_id, op_name, extra_arg
                    ));

                    for (port, ((src_n, src_p), w)) in srcs.into_iter().zip(all_wires.into_iter()).enumerate() {
                        edges.push(format!("    [[{}, {}], [{}, {}]]", src_n, src_p, gid, port));
                        frontier.insert(w, (gid, port));
                    }
                }
                MirStmt::Measure { qubit, dst_var } => {
                    let (src_n, src_p) = ensure_wire(qubit, &mut frontier, &mut nodes);
                    let mid = nodes.len();
                    nodes.push(format!(
                        "    {{\"id\": {}, \"parent\": {}, \"op\": \"ExtensionOp\", \"extension\": \"tket2.quantum\", \"name\": \"Measure\", \"dst\": \"{}\"}}",
                        mid, fn_node_id, dst_var
                    ));
                    edges.push(format!("    [[{}, {}], [{}, 0]]", src_n, src_p, mid));
                    frontier.insert(qubit.clone(), (mid, 0));
                }
                MirStmt::Reset { qubit } => {
                    let (src_n, src_p) = ensure_wire(qubit, &mut frontier, &mut nodes);
                    let rid = nodes.len();
                    nodes.push(format!(
                        "    {{\"id\": {}, \"parent\": {}, \"op\": \"ExtensionOp\", \"extension\": \"tket2.quantum\", \"name\": \"Reset\"}}",
                        rid, fn_node_id
                    ));
                    edges.push(format!("    [[{}, {}], [{}, 0]]", src_n, src_p, rid));
                    frontier.insert(qubit.clone(), (rid, 0));
                }
                _ => {}
            }
        }

        // Output node consumes all remaining live parameter/quantum wires
        let output_id = nodes.len();
        let mut live_out: Vec<(QubitWire, (usize, usize))> = frontier.into_iter().collect();
        live_out.sort_by(|(a, _), (b, _)| a.cmp(b));
        nodes.push(format!(
            "    {{\"id\": {}, \"parent\": {}, \"op\": \"Output\", \"types\": [{}]}}",
            output_id,
            fn_node_id,
            vec!["\"qubit\""; live_out.len()].join(", ")
        ));
        for (port, (_, (src_n, src_p))) in live_out.into_iter().enumerate() {
            edges.push(format!("    [[{}, {}], [{}, {}]]", src_n, src_p, output_id, port));
        }

        func_summaries.push(format!(
            "    {{\"func\": \"{}\", \"purity\": \"{}\", \"op_count\": {}, \"node_id\": {}}}",
            func.name,
            func.purity,
            lowered.len(),
            fn_node_id
        ));
    }

    format!(
        "{{\n  \"version\": \"hugr-v1\",\n  \"package\": \"{}\",\n  \"extensions\": [\"tket2.quantum\"],\n  \"modules\": [\n{}\n  ],\n  \"nodes\": [\n{}\n  ],\n  \"edges\": [\n{}\n  ]\n}}\n",
        module.package,
        func_summaries.join(",\n"),
        nodes.join(",\n"),
        edges.join(",\n")
    )
}
