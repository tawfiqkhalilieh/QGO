//! `qgo_lsp`: Full JSON-RPC 2.0 Language Server Protocol engine for QGo.
//!
//! Supports `Content-Length` stdio framing (`run_stdio`) as well as direct in-process
//! request handling (`LspServer::handle_message`) for testing and editor embedding:
//! - Real-time `textDocument/publishDiagnostics` (syntax, type, purity, linearity, ancilla leaks)
//! - `textDocument/hover` with inferred signatures, purity tier, AND live static quantum resource counts
//! - `textDocument/definition` (jump to function/struct/const/type declaration)
//! - `textDocument/completion` (built-in gates, keywords, and local declarations)
//! - `textDocument/codeAction` (quick-fix inserting `defer adj` for `E0401` ancilla leaks)
//! - `textDocument/documentSymbol` and `textDocument/formatting` (`qgo fmt`)

use std::collections::HashMap;
use std::io::{self, BufRead, Read, Write};
use qgo_hir::check_module;
use qgo_mir::lower_to_mir;
use qgo_opt::{estimate_func_resources, optimize_module, SynthMode};
use qgo_span::{json_escape, SourceMap, Span};
use qgo_syntax::{format_source, parse_source, SourceFile, TopLevelDecl};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspDiagnostic {
    pub code: String,
    pub message: String,
    pub line: usize,
    pub column: usize,
    pub end_line: usize,
    pub end_column: usize,
    pub suggestion: Option<String>,
}

/// Validates a QGo document and returns structured LSP diagnostics with 1-based line/column positions.
pub fn analyze_document(uri: &str, text: &str) -> Vec<LspDiagnostic> {
    let mut sm = SourceMap::new();
    let fid = sm.add_file(uri, text);
    let (ast, mut diags) = parse_source(fid, text);
    let (_, hir_diags) = check_module(&ast);
    diags.extend(hir_diags);

    let file = sm.get_file(fid).expect("file exists");
    diags
        .into_iter()
        .map(|d| {
            let (line, column, end_line, end_column) = d
                .primary_span()
                .map(|s| {
                    let (sl, sc) = file.line_col(s.start);
                    let (el, ec) = file.line_col(s.end.max(s.start + 1));
                    (sl, sc, el, ec)
                })
                .unwrap_or((1, 1, 1, 2));
            let suggestion = d.suggestions.first().map(|s| s.replacement.clone());
            LspDiagnostic {
                code: d.code,
                message: d.message,
                line,
                column,
                end_line,
                end_column,
                suggestion,
            }
        })
        .collect()
}

/// Formats an LSP `textDocument/publishDiagnostics` JSON-RPC 2.0 notification payload.
pub fn publish_diagnostics_json(uri: &str, text: &str) -> String {
    let diags = analyze_document(uri, text);
    let items: Vec<String> = diags
        .iter()
        .map(|d| {
            let sl = d.line.saturating_sub(1);
            let sc = d.column.saturating_sub(1);
            let el = d.end_line.saturating_sub(1);
            let ec = d.end_column.saturating_sub(1).max(sc + 1);
            format!(
                "{{\"range\":{{\"start\":{{\"line\":{},\"character\":{}}},\"end\":{{\"line\":{},\"character\":{}}}}},\"severity\":1,\"code\":\"{}\",\"source\":\"qgo-lsp\",\"message\":\"{}\"}}",
                sl,
                sc,
                el,
                ec,
                json_escape(&d.code),
                json_escape(&d.message)
            )
        })
        .collect();
    format!(
        "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":\"{}\",\"diagnostics\":[{}]}}}}",
        json_escape(uri),
        items.join(",")
    )
}

/// Minimal zero-dependency JSON value representation for JSON-RPC 2.0 LSP messages.
#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(m) => m.get(key),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            JsonVal::Num(n) => Some(*n as u64),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
    fn raw_id_json(&self) -> String {
        match self {
            JsonVal::Num(n) => format!("{}", *n as i64),
            JsonVal::Str(s) => format!("\"{}\"", json_escape(s)),
            _ => "null".to_string(),
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
    fn parse_val(&mut self) -> Option<JsonVal> {
        self.skip_ws();
        match self.peek()? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Some(JsonVal::Bool(true))
                } else {
                    None
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Some(JsonVal::Bool(false))
                } else {
                    None
                }
            }
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Some(JsonVal::Null)
                } else {
                    None
                }
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => None,
        }
    }
    fn parse_str(&mut self) -> Option<String> {
        if self.peek()? != b'"' {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Some(out);
            }
            if b == b'\\' && self.pos < self.bytes.len() {
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' if self.pos + 4 <= self.bytes.len() => {
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).ok()?;
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(c) = char::from_u32(cp) {
                                out.push(c);
                            }
                        }
                        self.pos += 4;
                    }
                    other => out.push(other as char),
                }
            } else {
                // Handle UTF-8 bytes cleanly
                let start = self.pos - 1;
                let rest = std::str::from_utf8(&self.bytes[start..]).ok()?;
                let ch = rest.chars().next()?;
                out.push(ch);
                self.pos = start + ch.len_utf8();
            }
        }
        None
    }
    fn parse_num(&mut self) -> Option<JsonVal> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        s.parse::<f64>().ok().map(JsonVal::Num)
    }
    fn parse_arr(&mut self) -> Option<JsonVal> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Some(JsonVal::Arr(items));
            }
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Some(JsonVal::Arr(items));
                }
                _ => return None,
            }
        }
    }
    fn parse_obj(&mut self) -> Option<JsonVal> {
        self.pos += 1; // '{'
        let mut map = HashMap::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Some(JsonVal::Obj(map));
            }
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return None;
            }
            self.pos += 1;
            let val = self.parse_val()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Some(JsonVal::Obj(map));
                }
                _ => return None,
            }
        }
    }
}

/// Stateful JSON-RPC 2.0 Language Server for QGo.
pub struct LspServer {
    pub documents: HashMap<String, String>,
    pub shutdown_requested: bool,
    pub exited: bool,
}

impl LspServer {
    pub fn new() -> Self {
        Self {
            documents: HashMap::new(),
            shutdown_requested: false,
            exited: false,
        }
    }

    /// Runs the standard `Content-Length`-framed LSP loop over stdio until `exit` or EOF.
    pub fn run_stdio(&mut self) -> io::Result<()> {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut reader = io::BufReader::new(stdin.lock());
        let mut writer = stdout.lock();

        loop {
            let mut content_length: Option<usize> = None;
            let mut line = String::new();
            loop {
                line.clear();
                let n = reader.read_line(&mut line)?;
                if n == 0 {
                    return Ok(());
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    break;
                }
                if let Some(rest) = trimmed
                    .strip_prefix("Content-Length:")
                    .or_else(|| trimmed.strip_prefix("content-length:"))
                {
                    content_length = rest.trim().parse::<usize>().ok();
                }
            }
            let Some(len) = content_length else {
                continue;
            };
            let mut body = vec![0u8; len];
            reader.read_exact(&mut body)?;
            let body_str = String::from_utf8_lossy(&body);
            for resp in self.handle_message(&body_str) {
                write!(writer, "Content-Length: {}\r\n\r\n{}", resp.len(), resp)?;
                writer.flush()?;
            }
            if self.exited {
                return Ok(());
            }
        }
    }

    /// Processes a single JSON-RPC 2.0 message and returns all outgoing JSON-RPC payloads.
    pub fn handle_message(&mut self, raw_json: &str) -> Vec<String> {
        let Some(msg) = JsonParser::new(raw_json).parse_val() else {
            return vec![];
        };
        let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let id = msg.get("id");
        let params = msg.get("params");

        match method {
            "initialize" => {
                let id_str = id.map(|v| v.raw_id_json()).unwrap_or_else(|| "null".into());
                let result = concat!(
                    "{",
                    "\"capabilities\":{",
                    "\"textDocumentSync\":1,",
                    "\"hoverProvider\":true,",
                    "\"definitionProvider\":true,",
                    "\"completionProvider\":{\"triggerCharacters\":[\".\",\"[\"]},",
                    "\"codeActionProvider\":true,",
                    "\"documentSymbolProvider\":true,",
                    "\"documentFormattingProvider\":true",
                    "},",
                    "\"serverInfo\":{\"name\":\"qgo-lsp\",\"version\":\"1.0.0\"}",
                    "}"
                );
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}",
                    id_str, result
                )]
            }
            "initialized" => vec![],
            "shutdown" => {
                self.shutdown_requested = true;
                let id_str = id.map(|v| v.raw_id_json()).unwrap_or_else(|| "null".into());
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":null}}",
                    id_str
                )]
            }
            "exit" => {
                self.exited = true;
                vec![]
            }
            "textDocument/didOpen" => {
                if let Some(td) = params.and_then(|p| p.get("textDocument")) {
                    if let (Some(uri), Some(text)) = (
                        td.get("uri").and_then(|v| v.as_str()),
                        td.get("text").and_then(|v| v.as_str()),
                    ) {
                        self.documents.insert(uri.to_string(), text.to_string());
                        return vec![publish_diagnostics_json(uri, text)];
                    }
                }
                vec![]
            }
            "textDocument/didChange" => {
                if let Some(uri) = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|td| td.get("uri"))
                    .and_then(|v| v.as_str())
                {
                    if let Some(changes) = params
                        .and_then(|p| p.get("contentChanges"))
                        .and_then(|c| c.as_arr())
                    {
                        if let Some(text) = changes
                            .last()
                            .and_then(|c| c.get("text"))
                            .and_then(|v| v.as_str())
                        {
                            self.documents.insert(uri.to_string(), text.to_string());
                            return vec![publish_diagnostics_json(uri, text)];
                        }
                    }
                }
                vec![]
            }
            "textDocument/didClose" => {
                if let Some(uri) = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|td| td.get("uri"))
                    .and_then(|v| v.as_str())
                {
                    self.documents.remove(uri);
                    return vec![format!(
                        "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":\"{}\",\"diagnostics\":[]}}}}",
                        json_escape(uri)
                    )];
                }
                vec![]
            }
            "textDocument/hover" => {
                let id_str = id.map(|v| v.raw_id_json()).unwrap_or_else(|| "null".into());
                let res = self
                    .handle_hover(params)
                    .unwrap_or_else(|| "null".to_string());
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}",
                    id_str, res
                )]
            }
            "textDocument/definition" => {
                let id_str = id.map(|v| v.raw_id_json()).unwrap_or_else(|| "null".into());
                let res = self
                    .handle_definition(params)
                    .unwrap_or_else(|| "null".to_string());
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}",
                    id_str, res
                )]
            }
            "textDocument/completion" => {
                let id_str = id.map(|v| v.raw_id_json()).unwrap_or_else(|| "null".into());
                let res = self.handle_completion(params);
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}",
                    id_str, res
                )]
            }
            "textDocument/codeAction" => {
                let id_str = id.map(|v| v.raw_id_json()).unwrap_or_else(|| "null".into());
                let res = self.handle_code_action(params);
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}",
                    id_str, res
                )]
            }
            "textDocument/documentSymbol" => {
                let id_str = id.map(|v| v.raw_id_json()).unwrap_or_else(|| "null".into());
                let res = self.handle_document_symbol(params);
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}",
                    id_str, res
                )]
            }
            "textDocument/formatting" => {
                let id_str = id.map(|v| v.raw_id_json()).unwrap_or_else(|| "null".into());
                let res = self.handle_formatting(params);
                vec![format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{}}}",
                    id_str, res
                )]
            }
            _ => {
                if let Some(req_id) = id {
                    vec![format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":null}}",
                        req_id.raw_id_json()
                    )]
                } else {
                    vec![]
                }
            }
        }
    }

    fn extract_uri_pos<'a>(&self, params: Option<&'a JsonVal>) -> Option<(&'a str, usize, usize)> {
        let p = params?;
        let uri = p.get("textDocument")?.get("uri")?.as_str()?;
        let pos = p.get("position")?;
        let line = pos.get("line")?.as_u64()? as usize;
        let ch = pos.get("character")?.as_u64()? as usize;
        Some((uri, line, ch))
    }

    fn handle_hover(&self, params: Option<&JsonVal>) -> Option<String> {
        let (uri, line, ch) = self.extract_uri_pos(params)?;
        let text = self.documents.get(uri)?;
        let word = word_at_position(text, line, ch)?;

        let mut sm = SourceMap::new();
        let fid = sm.add_file(uri, text);
        let (ast, _) = parse_source(fid, text);
        let (hir, hdiags) = check_module(&ast);

        // Check declared functions (with live static quantum resource estimate!)
        for item in &ast.items {
            match item {
                TopLevelDecl::Func(f) if f.name == word => {
                    let params_str: Vec<String> = f
                        .params
                        .iter()
                        .map(|p| format!("{} {}", p.name, p.ty))
                        .collect();
                    let ret_str = f
                        .ret_ty
                        .as_ref()
                        .map(|r| format!(" {}", r))
                        .unwrap_or_default();
                    let mut md = format!(
                        "```qgo\nfunc {}({}) {}{}\n```\nPurity tier: `{}`",
                        f.name,
                        params_str.join(", "),
                        f.purity,
                        ret_str,
                        f.purity
                    );
                    if hdiags.is_empty() {
                        let mut mir = lower_to_mir(&hir);
                        optimize_module(&mut mir, SynthMode::Width);
                        if let Some(mf) = mir.funcs.iter().find(|mf| mf.name == f.name) {
                            let rep = estimate_func_resources(mf);
                            md.push_str(&format!(
                                "\n\n**Static Quantum Resources:**\n- Logical Qubits: `{}`\n- Peak Ancillas: `{}` (Recycled: `{}`)\n- 1Q/2Q/CCX Gates: `{}` / `{}` / `{}`\n- Est. T-Count: `{}` | Depth: `{}`",
                                rep.logical_qubits,
                                rep.ancilla_qubits,
                                rep.recycled_ancillas,
                                rep.single_qubit_gates,
                                rep.two_qubit_gates,
                                rep.toffoli_gates,
                                rep.t_count,
                                rep.circuit_depth
                            ));
                        }
                    }
                    return Some(format!(
                        "{{\"contents\":{{\"kind\":\"markdown\",\"value\":\"{}\"}}}}",
                        json_escape(&md)
                    ));
                }
                TopLevelDecl::Struct(s) if s.name == word => {
                    let fields: Vec<String> = s
                        .fields
                        .iter()
                        .map(|f| format!("    {} {}", f.name, f.ty))
                        .collect();
                    let md = format!("```qgo\ntype {} struct {{\n{}\n}}\n```", s.name, fields.join("\n"));
                    return Some(format!(
                        "{{\"contents\":{{\"kind\":\"markdown\",\"value\":\"{}\"}}}}",
                        json_escape(&md)
                    ));
                }
                TopLevelDecl::Const(c) if c.name == word => {
                    let md = format!("```qgo\nconst {}\n```", c.name);
                    return Some(format!(
                        "{{\"contents\":{{\"kind\":\"markdown\",\"value\":\"{}\"}}}}",
                        json_escape(&md)
                    ));
                }
                TopLevelDecl::TypeAlias(t) if t.name == word => {
                    let md = format!("```qgo\ntype {} = {}\n```", t.name, t.target);
                    return Some(format!(
                        "{{\"contents\":{{\"kind\":\"markdown\",\"value\":\"{}\"}}}}",
                        json_escape(&md)
                    ));
                }
                _ => {}
            }
        }

        // Built-in quantum gate / keyword docs
        let doc = match word.as_str() {
            "H" => Some("`H(q qubit) unitary` — Hadamard gate mapping |0> -> (|0>+|1>)/sqrt(2)."),
            "X" => Some("`X(q qubit) qfree` — Pauli-X (bit-flip / NOT) gate."),
            "Y" => Some("`Y(q qubit) unitary` — Pauli-Y gate."),
            "Z" => Some("`Z(q qubit) unitary` — Pauli-Z (phase-flip) gate."),
            "CX" => Some("`CX(ctrl qubit, tgt qubit) qfree` — Controlled-NOT gate (requires disjoint wires)."),
            "CZ" => Some("`CZ(ctrl qubit, tgt qubit) unitary` — Controlled-Z gate."),
            "CCX" => Some("`CCX(c1 qubit, c2 qubit, tgt qubit) qfree` — Toffoli (doubly-controlled NOT) gate."),
            "SWAP" => Some("`SWAP(a qubit, b qubit) qfree` — Swaps quantum states of two wires."),
            "Rx" => Some("`Rx(theta float64, q qubit) unitary` — X-axis Pauli rotation exp(-i*theta/2*X)."),
            "Ry" => Some("`Ry(theta float64, q qubit) unitary` — Y-axis Pauli rotation exp(-i*theta/2*Y)."),
            "Rz" => Some("`Rz(theta float64, q qubit) unitary` — Z-axis Pauli rotation exp(-i*theta/2*Z)."),
            "Phase" => Some("`Phase(theta float64, q qubit) unitary` — Phase gate diag(1, exp(i*theta))."),
            "qalloc" => Some("`qalloc() -> qubit` / `qalloc[N]() -> qreg[N]` — Allocates clean |0> ancilla qubit(s). Must be uncomputed via `defer adj` in `unitary`/`qfree` functions (E0401)."),
            "measure" => Some("`measure(q) -> int` — Computational-basis projective measurement (allowed in `hybrid` functions only, E0301)."),
            _ => None,
        }?;
        Some(format!(
            "{{\"contents\":{{\"kind\":\"markdown\",\"value\":\"{}\"}}}}",
            json_escape(doc)
        ))
    }

    fn handle_definition(&self, params: Option<&JsonVal>) -> Option<String> {
        let (uri, line, ch) = self.extract_uri_pos(params)?;
        let text = self.documents.get(uri)?;
        let word = word_at_position(text, line, ch)?;

        let mut sm = SourceMap::new();
        let fid = sm.add_file(uri, text);
        let (ast, _) = parse_source(fid, text);
        let file = sm.get_file(fid)?;

        for item in &ast.items {
            let (name, span) = match item {
                TopLevelDecl::Func(f) => (&f.name, f.span),
                TopLevelDecl::Struct(s) => (&s.name, s.span),
                TopLevelDecl::Const(c) => (&c.name, c.span),
                TopLevelDecl::TypeAlias(t) => (&t.name, t.span),
                TopLevelDecl::Interface(i) => (&i.name, i.span),
            };
            if name == &word {
                let (sl, sc) = file.line_col(span.start);
                let l0 = sl.saturating_sub(1);
                let c0 = sc.saturating_sub(1);
                return Some(format!(
                    "{{\"uri\":\"{}\",\"range\":{{\"start\":{{\"line\":{},\"character\":{}}},\"end\":{{\"line\":{},\"character\":{}}}}}}}",
                    json_escape(uri),
                    l0,
                    c0,
                    l0,
                    c0 + name.len()
                ));
            }
        }
        None
    }

    fn handle_completion(&self, params: Option<&JsonVal>) -> String {
        let mut items: Vec<String> = Vec::new();
        let builtins = [
            ("H", 3, "Hadamard gate"),
            ("X", 3, "Pauli-X gate"),
            ("Y", 3, "Pauli-Y gate"),
            ("Z", 3, "Pauli-Z gate"),
            ("S", 3, "Phase S gate"),
            ("Sdg", 3, "Inverse S gate"),
            ("T", 3, "Pi/8 T gate"),
            ("Tdg", 3, "Inverse T gate"),
            ("CX", 3, "Controlled-NOT gate"),
            ("CZ", 3, "Controlled-Z gate"),
            ("CCX", 3, "Toffoli gate"),
            ("SWAP", 3, "Swap gate"),
            ("Rx", 3, "X-rotation gate"),
            ("Ry", 3, "Y-rotation gate"),
            ("Rz", 3, "Z-rotation gate"),
            ("Phase", 3, "Phase shift gate"),
            ("qalloc", 3, "Allocate clean |0> qubit or qreg[N]"),
            ("measure", 3, "Measure qubit/qreg in Z-basis"),
            ("reset", 3, "Reset qubit to |0>"),
            ("defer adj", 14, "Structured uncomputation conjugation"),
            ("unitary", 14, "Pure reversible quantum function modifier"),
            ("qfree", 14, "Classical-reversible permutation modifier"),
            ("ctrl", 14, "Controlled quantum modifier"),
            ("adj", 14, "Adjoint (dagger) quantum modifier"),
        ];
        for (label, kind, detail) in builtins {
            items.push(format!(
                "{{\"label\":\"{}\",\"kind\":{},\"detail\":\"{}\"}}",
                json_escape(label),
                kind,
                json_escape(detail)
            ));
        }

        if let Some(uri) = params
            .and_then(|p| p.get("textDocument"))
            .and_then(|td| td.get("uri"))
            .and_then(|v| v.as_str())
        {
            if let Some(text) = self.documents.get(uri) {
                let mut sm = SourceMap::new();
                let fid = sm.add_file(uri, text);
                let (ast, _) = parse_source(fid, text);
                for item in &ast.items {
                    let (label, kind, detail) = match item {
                        TopLevelDecl::Func(f) => (f.name.as_str(), 3, format!("func ({})", f.purity)),
                        TopLevelDecl::Struct(s) => (s.name.as_str(), 22, "struct".to_string()),
                        TopLevelDecl::Const(c) => (c.name.as_str(), 21, "const".to_string()),
                        TopLevelDecl::TypeAlias(t) => (t.name.as_str(), 7, format!("type = {}", t.target)),
                        TopLevelDecl::Interface(i) => (i.name.as_str(), 8, "interface".to_string()),
                    };
                    items.push(format!(
                        "{{\"label\":\"{}\",\"kind\":{},\"detail\":\"{}\"}}",
                        json_escape(label),
                        kind,
                        json_escape(&detail)
                    ));
                }
            }
        }
        format!("[{}]", items.join(","))
    }

    fn handle_code_action(&self, params: Option<&JsonVal>) -> String {
        let Some(uri) = params
            .and_then(|p| p.get("textDocument"))
            .and_then(|td| td.get("uri"))
            .and_then(|v| v.as_str())
        else {
            return "[]".to_string();
        };
        let Some(text) = self.documents.get(uri) else {
            return "[]".to_string();
        };

        let diags = analyze_document(uri, text);
        let mut actions = Vec::new();
        for d in diags {
            if d.code == "E0401" {
                let insert_line = d.line; // line immediately after `q := qalloc()` (0-based = 1-based line)
                let new_text = d
                    .suggestion
                    .unwrap_or_else(|| "    defer adj Uncompute(anc)\n".to_string());
                actions.push(format!(
                    "{{\"title\":\"Insert `defer adj` uncomputation for leaked ancilla (E0401)\",\"kind\":\"quickfix\",\"edit\":{{\"changes\":{{\"{}\":[{{\"range\":{{\"start\":{{\"line\":{},\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}},\"newText\":\"{}\"}}]}}}}}}",
                    json_escape(uri),
                    insert_line,
                    insert_line,
                    json_escape(&new_text)
                ));
            }
        }
        format!("[{}]", actions.join(","))
    }

    fn handle_document_symbol(&self, params: Option<&JsonVal>) -> String {
        let Some(uri) = params
            .and_then(|p| p.get("textDocument"))
            .and_then(|td| td.get("uri"))
            .and_then(|v| v.as_str())
        else {
            return "[]".to_string();
        };
        let Some(text) = self.documents.get(uri) else {
            return "[]".to_string();
        };
        let mut sm = SourceMap::new();
        let fid = sm.add_file(uri, text);
        let (ast, _) = parse_source(fid, text);
        let Some(file) = sm.get_file(fid) else {
            return "[]".to_string();
        };
        let symbols = collect_document_symbols(&ast, |span| {
            let (sl, sc) = file.line_col(span.start);
            let (el, ec) = file.line_col(span.end.max(span.start + 1));
            (
                sl.saturating_sub(1),
                sc.saturating_sub(1),
                el.saturating_sub(1),
                ec.saturating_sub(1),
            )
        });
        format!("[{}]", symbols.join(","))
    }

    fn handle_formatting(&self, params: Option<&JsonVal>) -> String {
        let Some(uri) = params
            .and_then(|p| p.get("textDocument"))
            .and_then(|td| td.get("uri"))
            .and_then(|v| v.as_str())
        else {
            return "[]".to_string();
        };
        let Some(text) = self.documents.get(uri) else {
            return "[]".to_string();
        };
        let mut sm = SourceMap::new();
        let fid = sm.add_file(uri, text);
        let (ast, diags) = parse_source(fid, text);
        if !diags.is_empty() {
            return "[]".to_string();
        }
        let formatted = format_source(&ast);
        let line_count = text.lines().count();
        format!(
            "[{{\"range\":{{\"start\":{{\"line\":0,\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}},\"newText\":\"{}\"}}]",
            line_count + 1,
            json_escape(&formatted)
        )
    }
}

impl Default for LspServer {
    fn default() -> Self {
        Self::new()
    }
}

fn collect_document_symbols<F>(ast: &SourceFile, mut span_to_range: F) -> Vec<String>
where
    F: FnMut(Span) -> (usize, usize, usize, usize),
{
    let mut out = Vec::new();
    for item in &ast.items {
        let (name, kind, span) = match item {
            TopLevelDecl::Func(f) => (&f.name, 12, f.span),
            TopLevelDecl::Struct(s) => (&s.name, 23, s.span),
            TopLevelDecl::Const(c) => (&c.name, 14, c.span),
            TopLevelDecl::TypeAlias(t) => (&t.name, 5, t.span),
            TopLevelDecl::Interface(i) => (&i.name, 11, i.span),
        };
        let (sl, sc, el, ec) = span_to_range(span);
        out.push(format!(
            "{{\"name\":\"{}\",\"kind\":{},\"range\":{{\"start\":{{\"line\":{},\"character\":{}}},\"end\":{{\"line\":{},\"character\":{}}}}},\"selectionRange\":{{\"start\":{{\"line\":{},\"character\":{}}},\"end\":{{\"line\":{},\"character\":{}}}}}}}",
            json_escape(name),
            kind,
            sl, sc, el, ec,
            sl, sc, sl, sc + name.len()
        ));
    }
    out
}

fn word_at_position(text: &str, line: usize, character: usize) -> Option<String> {
    let target_line = text.lines().nth(line)?;
    let chars: Vec<char> = target_line.chars().collect();
    if chars.is_empty() {
        return None;
    }
    let idx = character.min(chars.len().saturating_sub(1));
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let mut pos = idx;
    if !is_ident(chars[pos]) {
        if pos > 0 && is_ident(chars[pos - 1]) {
            pos -= 1;
        } else {
            return None;
        }
    }
    let mut start = pos;
    while start > 0 && is_ident(chars[start - 1]) {
        start -= 1;
    }
    let mut end = pos + 1;
    while end < chars.len() && is_ident(chars[end]) {
        end += 1;
    }
    Some(chars[start..end].iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lsp_reports_ancilla_leak_diagnostic() {
        let src = "package main\nfunc Leak() unitary {\n    q := qalloc()\n    H(q)\n}\n";
        let diags = analyze_document("file:///test.qg", src);
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].code, "E0401");
        assert_eq!(diags[0].line, 3);
    }

    #[test]
    fn test_lsp_full_jsonrpc_lifecycle_hover_resources_def_codeaction_fmt() {
        let mut srv = LspServer::new();

        // 1. Initialize
        let init_resp = srv.handle_message(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        );
        assert_eq!(init_resp.len(), 1);
        assert!(init_resp[0].contains("\"hoverProvider\":true"));
        assert!(init_resp[0].contains("\"codeActionProvider\":true"));

        // 2. didOpen a valid quantum circuit -> 0 diagnostics
        let valid_src = "package demo\nfunc Bell(a qubit, b qubit) unitary {\n    H(a)\n    CX(a, b)\n}\n";
        let open_msg = format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{{\"textDocument\":{{\"uri\":\"file:///bell.qg\",\"languageId\":\"qgo\",\"version\":1,\"text\":\"{}\"}}}}}}",
            json_escape(valid_src)
        );
        let pub_resp = srv.handle_message(&open_msg);
        assert_eq!(pub_resp.len(), 1);
        assert!(pub_resp[0].contains("\"diagnostics\":[]"));

        // 3. Hover on `Bell` -> returns purity tier AND live static quantum resources!
        let hover_resp = srv.handle_message(
            r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///bell.qg"},"position":{"line":1,"character":6}}}"#,
        );
        assert_eq!(hover_resp.len(), 1);
        assert!(hover_resp[0].contains("unitary"), "{}", hover_resp[0]);
        assert!(hover_resp[0].contains("Logical Qubits: `2`"), "{}", hover_resp[0]);

        // 4. Document symbols + Go-to-definition + Completion + Formatting
        let sym_resp = srv.handle_message(
            r#"{"jsonrpc":"2.0","id":3,"method":"textDocument/documentSymbol","params":{"textDocument":{"uri":"file:///bell.qg"}}}"#,
        );
        assert!(sym_resp[0].contains("\"name\":\"Bell\""));

        let def_resp = srv.handle_message(
            r#"{"jsonrpc":"2.0","id":4,"method":"textDocument/definition","params":{"textDocument":{"uri":"file:///bell.qg"},"position":{"line":1,"character":6}}}"#,
        );
        assert!(def_resp[0].contains("\"uri\":\"file:///bell.qg\""));

        let comp_resp = srv.handle_message(
            r#"{"jsonrpc":"2.0","id":5,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///bell.qg"},"position":{"line":2,"character":4}}}"#,
        );
        assert!(comp_resp[0].contains("\"label\":\"Bell\""));
        assert!(comp_resp[0].contains("\"label\":\"qalloc\""));

        let fmt_resp = srv.handle_message(
            r#"{"jsonrpc":"2.0","id":6,"method":"textDocument/formatting","params":{"textDocument":{"uri":"file:///bell.qg"}}}"#,
        );
        assert!(fmt_resp[0].contains("package demo"));

        // 5. didChange to leaky ancilla -> E0401 diagnostic + Quick-Fix code action!
        let leak_src = "package demo\nfunc Leak() unitary {\n    a := qalloc()\n    H(a)\n}\n";
        let chg_msg = format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didChange\",\"params\":{{\"textDocument\":{{\"uri\":\"file:///bell.qg\",\"version\":2}},\"contentChanges\":[{{\"text\":\"{}\"}}]}}}}" ,
            json_escape(leak_src)
        );
        let chg_resp = srv.handle_message(&chg_msg);
        assert!(chg_resp[0].contains("E0401"));

        let ca_resp = srv.handle_message(
            r#"{"jsonrpc":"2.0","id":7,"method":"textDocument/codeAction","params":{"textDocument":{"uri":"file:///bell.qg"}}}"#,
        );
        assert!(ca_resp[0].contains("defer adj"), "{}", ca_resp[0]);

        // 6. Shutdown & exit
        let sd = srv.handle_message(r#"{"jsonrpc":"2.0","id":8,"method":"shutdown"}"#);
        assert!(sd[0].contains("\"result\":null"));
        assert!(srv.shutdown_requested);
        srv.handle_message(r#"{"jsonrpc":"2.0","method":"exit"}"#);
        assert!(srv.exited);
    }
}
