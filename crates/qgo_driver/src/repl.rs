//! Interactive QGo Quantum-Classical REPL (`qgo repl`).
//!
//! Maintains a persistent `QGoVM` classical environment and live `StatevectorSim` across lines,
//! with meta-commands `:state`, `:bloch <q>`, `:load <file.qg>`, `:reset`, `:help`, and `:quit`.

use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Write};
use qgo_opt::SynthMode;
use qgo_sim::{QGoVM, VmVal};
use qgo_span::FileId;
use qgo_syntax::{parse_source, Stmt, TopLevelDecl};

pub struct ReplSession {
    pub vm: QGoVM,
    pub vars: HashMap<String, VmVal>,
    pub should_exit: bool,
}

impl ReplSession {
    pub fn new() -> Self {
        let (empty_ast, _) = parse_source(FileId(0), "package repl\n");
        Self {
            vm: QGoVM::new(&empty_ast, SynthMode::Width),
            vars: HashMap::new(),
            should_exit: false,
        }
    }

    pub fn eval_line(&mut self, raw: &str) -> String {
        let line = raw.trim();
        if line.is_empty() {
            return String::new();
        }

        if line == ":quit" || line == ":q" || line == "exit" {
            self.should_exit = true;
            return "Goodbye.".to_string();
        }
        if line == ":help" || line == ":h" {
            return concat!(
                "QGo Interactive Quantum-Classical REPL\n",
                "Commands:\n",
                "  :state         Show live nonzero statevector amplitudes & probabilities\n",
                "  :bloch <var>   Show Bloch vector (x, y, z) & purity Tr(rho^2) of qubit <var>\n",
                "  :load <file>   Load functions/structs from a .qg file into this session\n",
                "  :reset         Reset all classical variables and quantum memory\n",
                "  :quit          Exit the REPL\n",
                "Examples:\n",
                "  a := qalloc()\n",
                "  b := qalloc()\n",
                "  H(a)\n",
                "  CX(a, b)\n",
                "  :state\n",
                "  :bloch a"
            )
            .to_string();
        }
        if line == ":reset" {
            let (empty_ast, _) = parse_source(FileId(0), "package repl\n");
            self.vm = QGoVM::new(&empty_ast, SynthMode::Width);
            self.vars.clear();
            return "Session reset.".to_string();
        }
        if line == ":state" {
            return self.format_state();
        }
        if let Some(target) = line.strip_prefix(":bloch ") {
            return self.format_bloch(target.trim());
        }
        if let Some(path) = line.strip_prefix(":load ") {
            return self.load_file(path.trim());
        }

        // Top-level declaration (`func ...` / `type ...` / `const ...`)
        if line.starts_with("func ") || line.starts_with("type ") || line.starts_with("const ") {
            let wrapped = format!("package repl\n{}\n", line);
            let (ast, diags) = parse_source(FileId(0), &wrapped);
            if !diags.is_empty() {
                return diags
                    .iter()
                    .map(|d| format!("error[{}]: {}", d.code, d.message))
                    .collect::<Vec<_>>()
                    .join("\n");
            }
            for item in ast.items {
                if let TopLevelDecl::Func(f) = item {
                    let name = f.name.clone();
                    self.vm.funcs.insert(name.clone(), std::sync::Arc::new(f));
                    return format!("defined func `{}`", name);
                }
            }
            return "ok".to_string();
        }

        // Parse as statement inside a synthetic block
        let wrapped = format!("package repl\nfunc __repl_step() {{\n{}\n}}\n", line);
        let (ast, diags) = parse_source(FileId(0), &wrapped);
        if !diags.is_empty() {
            return diags
                .iter()
                .map(|d| format!("error[{}]: {}", d.code, d.message))
                .collect::<Vec<_>>()
                .join("\n");
        }

        let Some(TopLevelDecl::Func(f)) = ast.items.into_iter().next() else {
            return String::new();
        };

        self.vm.stdout.clear();
        let mut last_expr_val: Option<VmVal> = None;
        for stmt in &f.body.stmts {
            if let Stmt::Expr { expr, .. } = stmt {
                match self.vm.eval_expr(expr, &mut self.vars) {
                    Ok(v) => last_expr_val = Some(v),
                    Err(e) => return format!("runtime error: {}", e),
                }
            } else if let Err(e) = self.vm.exec_stmt(stmt, &mut self.vars) {
                return format!("runtime error: {}", e);
            }
        }
        self.vm.sim.flush_all_1q();

        let mut out = String::new();
        if !self.vm.stdout.is_empty() {
            out.push_str(self.vm.stdout.trim_end());
        }
        if let Some(v) = last_expr_val {
            if !matches!(v, VmVal::Void) {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&format!("=> {}", v.as_str()));
            }
        }
        out
    }

    fn load_file(&mut self, path: &str) -> String {
        let Ok(src) = fs::read_to_string(path) else {
            return format!("error: could not read `{}`", path);
        };
        let (ast, diags) = parse_source(FileId(0), &src);
        if !diags.is_empty() {
            return diags
                .iter()
                .map(|d| format!("error[{}]: {}", d.code, d.message))
                .collect::<Vec<_>>()
                .join("\n");
        }
        let mut count = 0usize;
        for item in ast.items {
            if let TopLevelDecl::Func(f) = item {
                self.vm.funcs.insert(f.name.clone(), std::sync::Arc::new(f));
                count += 1;
            }
        }
        format!("loaded {} function(s) from `{}`", count, path)
    }

    fn format_state(&self) -> String {
        let n = self.vm.sim.num_qubits;
        if n == 0 {
            return "Quantum memory: 0 qubits allocated (|>)".to_string();
        }
        let mut lines = vec![format!("Quantum memory ({} qubit(s)):", n)];
        for (basis, amp) in self.vm.sim.state.iter().enumerate() {
            let p = amp.norm_sqr();
            if p > 1e-9 {
                let mut bits = String::with_capacity(n);
                for q in (0..n).rev() {
                    bits.push(if ((basis >> q) & 1) != 0 { '1' } else { '0' });
                }
                lines.push(format!(
                    "  |{}\u{27E9} : ({:+.4}{:+.4}i)  P={:.4}",
                    bits, amp.re, amp.im, p
                ));
            }
        }
        lines.join("\n")
    }

    fn format_bloch(&self, var: &str) -> String {
        let Some(v) = self.vars.get(var) else {
            return format!("error: variable `{}` not found", var);
        };
        let wires = v.wires();
        if wires.is_empty() {
            return format!("error: `{}` is not a quantum register/qubit", var);
        }
        let mut out = Vec::new();
        for w in wires {
            let (bx, by, bz, purity) = self.vm.sim.qubit_bloch_and_purity(&w);
            let p1 = 1.0 - self.vm.sim.prob_zero(&w);
            let ent = if purity < 0.999 {
                "ENTANGLED"
            } else {
                "separable"
            };
            out.push(format!(
                "{} : P(|1>)={:.4}  Bloch=({:+.3}, {:+.3}, {:+.3})  Tr(rho^2)={:.4} ({})",
                w, p1, bx, by, bz, purity, ent
            ));
        }
        out.join("\n")
    }

    /// Runs an interactive stdio REPL loop.
    pub fn run_stdio(&mut self) -> io::Result<()> {
        println!("QGo {} Interactive REPL — type :help for commands, :quit to exit.", env!("CARGO_PKG_VERSION"));
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        let mut reader = io::BufReader::new(stdin.lock());
        let mut buf = String::new();
        loop {
            print!("qgo> ");
            stdout.flush()?;
            buf.clear();
            let n = reader.read_line(&mut buf)?;
            if n == 0 {
                println!();
                break;
            }
            let out = self.eval_line(&buf);
            if !out.is_empty() {
                println!("{}", out);
            }
            if self.should_exit {
                break;
            }
        }
        Ok(())
    }
}

impl Default for ReplSession {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_repl_interactive_bell_state_and_bloch_inspection() {
        let mut repl = ReplSession::new();
        assert_eq!(repl.eval_line("x := 20 + 22"), "");
        assert_eq!(repl.eval_line("x"), "=> 42");
        assert_eq!(repl.eval_line("a := qalloc()"), "");
        assert_eq!(repl.eval_line("b := qalloc()"), "");
        assert_eq!(repl.eval_line("H(a)"), "");
        assert_eq!(repl.eval_line("CX(a, b)"), "");

        let st = repl.eval_line(":state");
        assert!(st.contains("|00\u{27E9}") && st.contains("|11\u{27E9}"), "{}", st);
        assert!(st.contains("P=0.5000"), "{}", st);

        let bloch = repl.eval_line(":bloch a");
        assert!(bloch.contains("ENTANGLED") && bloch.contains("Tr(rho^2)=0.5000"), "{}", bloch);

        assert_eq!(repl.eval_line(":reset"), "Session reset.");
        assert!(repl.eval_line(":state").contains("0 qubits"));
    }
}
