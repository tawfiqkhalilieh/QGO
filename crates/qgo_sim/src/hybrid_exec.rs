//! Direct SSA CFG interpreter for [`qgo_mir::hybrid::HybridModule`].
//!
//! Executes unified hybrid quantum-classical CFG basic blocks directly against
//! [`StatevectorSim`], preserving dynamic runtime SSA rotation angles (`Rx(theta)`),
//! mid-circuit measurement feedback loops, and function calls without circuit unrolling.

use std::collections::HashMap;
use qgo_mir::hybrid::{
    BlockId, HybridFunc, HybridGateOp, HybridInst, HybridModule, Terminator, ValueId,
};
use qgo_mir::{MirGateKind, QubitWire};
use qgo_syntax::{BinOp, UnOp};
use crate::StatevectorSim;

#[derive(Debug, Clone)]
pub enum HybridVal {
    Unit,
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Qubit(QubitWire),
    QReg(Vec<QubitWire>),
}

impl HybridVal {
    pub fn as_int(&self) -> i64 {
        match self {
            HybridVal::Int(i) => *i,
            HybridVal::Float(f) => *f as i64,
            HybridVal::Bool(b) => if *b { 1 } else { 0 },
            _ => 0,
        }
    }

    pub fn as_float(&self) -> f64 {
        match self {
            HybridVal::Float(f) => *f,
            HybridVal::Int(i) => *i as f64,
            _ => 0.0,
        }
    }

    pub fn as_bool(&self) -> bool {
        match self {
            HybridVal::Bool(b) => *b,
            HybridVal::Int(i) => *i != 0,
            HybridVal::Float(f) => *f != 0.0,
            _ => false,
        }
    }
}

/// Executes a [`HybridModule`] entry function on a [`StatevectorSim`].
pub struct HybridExecutor<'a> {
    pub module: &'a HybridModule,
    pub sim: StatevectorSim,
    pub funcs: HashMap<String, &'a HybridFunc>,
    next_alloc_id: u32,
}

impl<'a> HybridExecutor<'a> {
    pub fn new(module: &'a HybridModule, seed: u64) -> Self {
        let mut funcs = HashMap::new();
        for f in &module.funcs {
            funcs.insert(f.name.clone(), f);
        }
        Self {
            module,
            sim: StatevectorSim::with_seed(seed),
            funcs,
            next_alloc_id: 0,
        }
    }

    pub fn run_entry(&mut self, name: &str, args: Vec<HybridVal>) -> Result<HybridVal, String> {
        let f = *self
            .funcs
            .get(name)
            .ok_or_else(|| format!("hybrid entry function `{}` not found", name))?;
        self.exec_func(f, args, 0)
    }

    fn exec_func(
        &mut self,
        f: &HybridFunc,
        args: Vec<HybridVal>,
        depth: usize,
    ) -> Result<HybridVal, String> {
        if depth > 64 {
            return Err("hybrid recursion depth exceeded 64".to_string());
        }
        let mut regs: HashMap<ValueId, HybridVal> = HashMap::new();
        for ((_, val_id, _), arg) in f.params.iter().zip(args.into_iter()) {
            regs.insert(*val_id, arg);
        }

        let mut curr = BlockId(0);
        let mut steps = 0usize;
        loop {
            steps += 1;
            if steps > 100_000 {
                return Err("hybrid execution step budget exceeded".to_string());
            }
            let bb = &f.blocks[curr.0 as usize];
            for inst in &bb.insts {
                self.exec_inst(inst, &mut regs, depth)?;
            }
            match &bb.term {
                Terminator::Branch(next) => curr = *next,
                Terminator::CondBranch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let c = regs.get(cond).map(|v| v.as_bool()).unwrap_or(false);
                    curr = if c { *then_bb } else { *else_bb };
                }
                Terminator::Return(opt) => {
                    return Ok(opt
                        .and_then(|v| regs.get(&v).cloned())
                        .unwrap_or(HybridVal::Unit));
                }
            }
        }
    }

    fn exec_inst(
        &mut self,
        inst: &HybridInst,
        regs: &mut HashMap<ValueId, HybridVal>,
        depth: usize,
    ) -> Result<(), String> {
        match inst {
            HybridInst::ConstInt { dst, val } => {
                regs.insert(*dst, HybridVal::Int(*val));
            }
            HybridInst::ConstFloat { dst, val } => {
                regs.insert(*dst, HybridVal::Float(*val));
            }
            HybridInst::ConstBool { dst, val } => {
                regs.insert(*dst, HybridVal::Bool(*val));
            }
            HybridInst::ConstStr { dst, val } => {
                regs.insert(*dst, HybridVal::Str(val.clone()));
            }
            HybridInst::Copy { dst, src } => {
                if let Some(v) = regs.get(src).cloned() {
                    regs.insert(*dst, v);
                }
            }
            HybridInst::BinOp { dst, op, lhs, rhs } => {
                let l = regs.get(lhs).cloned().unwrap_or(HybridVal::Int(0));
                let r = regs.get(rhs).cloned().unwrap_or(HybridVal::Int(0));
                let out = eval_binop(*op, &l, &r);
                regs.insert(*dst, out);
            }
            HybridInst::UnOp { dst, op, src } => {
                let v = regs.get(src).cloned().unwrap_or(HybridVal::Int(0));
                let out = match op {
                    UnOp::Neg => match v {
                        HybridVal::Float(f) => HybridVal::Float(-f),
                        _ => HybridVal::Int(-v.as_int()),
                    },
                    UnOp::Not => HybridVal::Bool(!v.as_bool()),
                    UnOp::BitNot => HybridVal::Int(!v.as_int()),
                };
                regs.insert(*dst, out);
            }
            HybridInst::QAlloc {
                dst,
                width,
                is_ancilla,
            } => {
                let id = self.next_alloc_id;
                self.next_alloc_id += 1;
                let prefix = if *is_ancilla {
                    format!("__hyb_anc_{}", id)
                } else {
                    format!("__hyb_q_{}", id)
                };
                if *width <= 1 {
                    let w = QubitWire::new(prefix, 0);
                    self.sim.allocate_wire(w.clone(), *is_ancilla);
                    regs.insert(*dst, HybridVal::Qubit(w));
                } else {
                    let mut wires = Vec::with_capacity(*width);
                    for i in 0..*width {
                        let w = QubitWire::new(prefix.clone(), i);
                        self.sim.allocate_wire(w.clone(), *is_ancilla);
                        wires.push(w);
                    }
                    regs.insert(*dst, HybridVal::QReg(wires));
                }
            }
            HybridInst::QFree { .. } => {}
            HybridInst::QIndex { dst, reg, index } => {
                let idx = regs.get(index).map(|v| v.as_int().max(0) as usize).unwrap_or(0);
                if let Some(HybridVal::QReg(ws)) = regs.get(reg) {
                    if let Some(w) = ws.get(idx) {
                        regs.insert(*dst, HybridVal::Qubit(w.clone()));
                    }
                } else if let Some(HybridVal::Qubit(w)) = regs.get(reg) {
                    regs.insert(*dst, HybridVal::Qubit(w.clone()));
                }
            }
            HybridInst::QSlice {
                dst,
                reg,
                start,
                end,
            } => {
                if let Some(HybridVal::QReg(ws)) = regs.get(reg) {
                    let s = start
                        .and_then(|v| regs.get(&v))
                        .map(|v| v.as_int().max(0) as usize)
                        .unwrap_or(0);
                    let e = end
                        .and_then(|v| regs.get(&v))
                        .map(|v| v.as_int().max(0) as usize)
                        .unwrap_or(ws.len())
                        .min(ws.len());
                    regs.insert(*dst, HybridVal::QReg(ws[s.min(e)..e].to_vec()));
                }
            }
            HybridInst::QGate {
                op,
                controls,
                targets,
            } => {
                let kind = match op {
                    HybridGateOp::X => MirGateKind::X,
                    HybridGateOp::Y => MirGateKind::Y,
                    HybridGateOp::Z => MirGateKind::Z,
                    HybridGateOp::H => MirGateKind::H,
                    HybridGateOp::S => MirGateKind::S,
                    HybridGateOp::Sdg => MirGateKind::Sdg,
                    HybridGateOp::T => MirGateKind::T,
                    HybridGateOp::Tdg => MirGateKind::Tdg,
                    HybridGateOp::Swap => MirGateKind::Swap,
                    HybridGateOp::Rx(v) => {
                        MirGateKind::Rx(regs.get(v).map(|x| x.as_float()).unwrap_or(0.0))
                    }
                    HybridGateOp::Ry(v) => {
                        MirGateKind::Ry(regs.get(v).map(|x| x.as_float()).unwrap_or(0.0))
                    }
                    HybridGateOp::Rz(v) => {
                        MirGateKind::Rz(regs.get(v).map(|x| x.as_float()).unwrap_or(0.0))
                    }
                    HybridGateOp::Phase(v) => {
                        MirGateKind::Phase(regs.get(v).map(|x| x.as_float()).unwrap_or(0.0))
                    }
                };
                let mut ctrl_wires = Vec::new();
                for c in controls {
                    match regs.get(c) {
                        Some(HybridVal::Qubit(w)) => ctrl_wires.push(w.clone()),
                        Some(HybridVal::QReg(ws)) => ctrl_wires.extend(ws.iter().cloned()),
                        _ => {}
                    }
                }
                let mut tgt_lists: Vec<Vec<QubitWire>> = Vec::new();
                for t in targets {
                    match regs.get(t) {
                        Some(HybridVal::Qubit(w)) => tgt_lists.push(vec![w.clone()]),
                        Some(HybridVal::QReg(ws)) => tgt_lists.push(ws.clone()),
                        _ => {}
                    }
                }
                if tgt_lists.len() == 1 {
                    for w in &tgt_lists[0] {
                        self.sim.apply_gate(&kind, &ctrl_wires, std::slice::from_ref(w));
                    }
                } else if tgt_lists.len() == 2 && kind == MirGateKind::Swap {
                    for (a, b) in tgt_lists[0].iter().zip(tgt_lists[1].iter()) {
                        self.sim
                            .apply_gate(&MirGateKind::Swap, &ctrl_wires, &[a.clone(), b.clone()]);
                    }
                }
            }
            HybridInst::QMeasure { dst, qubit } => {
                match regs.get(qubit).cloned() {
                    Some(HybridVal::Qubit(w)) => {
                        let b = self.sim.measure_wire(&w);
                        regs.insert(*dst, HybridVal::Int(b as i64));
                    }
                    Some(HybridVal::QReg(ws)) => {
                        let mut acc = 0i64;
                        for (i, w) in ws.iter().enumerate() {
                            let b = self.sim.measure_wire(w);
                            if b != 0 {
                                acc |= 1i64 << i;
                            }
                        }
                        regs.insert(*dst, HybridVal::Int(acc));
                    }
                    _ => {
                        regs.insert(*dst, HybridVal::Int(0));
                    }
                }
            }
            HybridInst::QReset { qubit } => {
                let ws: Vec<QubitWire> = match regs.get(qubit).cloned() {
                    Some(HybridVal::Qubit(w)) => vec![w],
                    Some(HybridVal::QReg(ws)) => ws,
                    _ => vec![],
                };
                for w in ws {
                    if self.sim.measure_wire(&w) == 1 {
                        self.sim.apply_gate(&MirGateKind::X, &[], &[w]);
                    }
                }
            }
            HybridInst::Call { dst, callee, args } => {
                let eval_args: Vec<HybridVal> = args
                    .iter()
                    .map(|a| regs.get(a).cloned().unwrap_or(HybridVal::Unit))
                    .collect();
                let res = if let Some(target_fn) = self.funcs.get(callee).copied() {
                    self.exec_func(target_fn, eval_args, depth + 1)?
                } else {
                    match callee.as_str() {
                        "sin" => HybridVal::Float(
                            eval_args.first().map(|v| v.as_float().sin()).unwrap_or(0.0),
                        ),
                        "cos" => HybridVal::Float(
                            eval_args.first().map(|v| v.as_float().cos()).unwrap_or(0.0),
                        ),
                        "sqrt" => HybridVal::Float(
                            eval_args
                                .first()
                                .map(|v| v.as_float().sqrt())
                                .unwrap_or(0.0),
                        ),
                        "float64" => HybridVal::Float(
                            eval_args.first().map(|v| v.as_float()).unwrap_or(0.0),
                        ),
                        "int" => {
                            HybridVal::Int(eval_args.first().map(|v| v.as_int()).unwrap_or(0))
                        }
                        _ => HybridVal::Unit,
                    }
                };
                if let Some(d) = dst {
                    regs.insert(*d, res);
                }
            }
        }
        Ok(())
    }
}

fn eval_binop(op: BinOp, l: &HybridVal, r: &HybridVal) -> HybridVal {
    let is_float = matches!(l, HybridVal::Float(_)) || matches!(r, HybridVal::Float(_));
    match op {
        BinOp::Add => {
            if is_float {
                HybridVal::Float(l.as_float() + r.as_float())
            } else {
                HybridVal::Int(l.as_int().wrapping_add(r.as_int()))
            }
        }
        BinOp::Sub => {
            if is_float {
                HybridVal::Float(l.as_float() - r.as_float())
            } else {
                HybridVal::Int(l.as_int().wrapping_sub(r.as_int()))
            }
        }
        BinOp::Mul => {
            if is_float {
                HybridVal::Float(l.as_float() * r.as_float())
            } else {
                HybridVal::Int(l.as_int().wrapping_mul(r.as_int()))
            }
        }
        BinOp::Div => {
            if is_float {
                HybridVal::Float(l.as_float() / r.as_float())
            } else {
                let d = r.as_int();
                HybridVal::Int(if d == 0 { 0 } else { l.as_int() / d })
            }
        }
        BinOp::Rem => {
            let d = r.as_int();
            HybridVal::Int(if d == 0 { 0 } else { l.as_int() % d })
        }
        BinOp::Eq => {
            if is_float {
                HybridVal::Bool((l.as_float() - r.as_float()).abs() < 1e-12)
            } else {
                HybridVal::Bool(l.as_int() == r.as_int())
            }
        }
        BinOp::NotEq => {
            if is_float {
                HybridVal::Bool((l.as_float() - r.as_float()).abs() >= 1e-12)
            } else {
                HybridVal::Bool(l.as_int() != r.as_int())
            }
        }
        BinOp::Lt => HybridVal::Bool(if is_float {
            l.as_float() < r.as_float()
        } else {
            l.as_int() < r.as_int()
        }),
        BinOp::LtEq => HybridVal::Bool(if is_float {
            l.as_float() <= r.as_float()
        } else {
            l.as_int() <= r.as_int()
        }),
        BinOp::Gt => HybridVal::Bool(if is_float {
            l.as_float() > r.as_float()
        } else {
            l.as_int() > r.as_int()
        }),
        BinOp::GtEq => HybridVal::Bool(if is_float {
            l.as_float() >= r.as_float()
        } else {
            l.as_int() >= r.as_int()
        }),
        BinOp::And => HybridVal::Bool(l.as_bool() && r.as_bool()),
        BinOp::Or => HybridVal::Bool(l.as_bool() || r.as_bool()),
        BinOp::BitAnd => HybridVal::Int(l.as_int() & r.as_int()),
        BinOp::BitOr => HybridVal::Int(l.as_int() | r.as_int()),
        BinOp::BitXor => HybridVal::Int(l.as_int() ^ r.as_int()),
        BinOp::Shl => HybridVal::Int(l.as_int().wrapping_shl(r.as_int() as u32)),
        BinOp::Shr => HybridVal::Int(l.as_int().wrapping_shr(r.as_int() as u32)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hybrid_ssa_executor_dynamic_angle_and_measurement_feedback() {
        let src = r#"
package main

func PrepareDynamicAngle(theta float64) int {
    q := qalloc()
    Ry(theta * 2.0, q)
    return measure(q)
}
"#;
        let (ast, pdiags) = qgo_syntax::parse_source(qgo_span::FileId(0), src);
        assert!(pdiags.is_empty(), "{:?}", pdiags);
        let (hir, hdiags) = qgo_hir::check_module(&ast);
        assert!(hdiags.is_empty(), "{:?}", hdiags);
        let hmod = qgo_mir::hybrid::lower_to_hybrid_mir(&hir);

        let mut exec = HybridExecutor::new(&hmod, 42);
        // theta = pi/2 => Ry(pi) rotates |0> -> |1>, so measurement MUST be 1.
        let res = exec
            .run_entry("PrepareDynamicAngle", vec![HybridVal::Float(std::f64::consts::FRAC_PI_2)])
            .expect("hybrid exec");
        assert_eq!(res.as_int(), 1);
    }
}
