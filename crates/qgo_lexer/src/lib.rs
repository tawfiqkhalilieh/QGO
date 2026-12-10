//! `qgo_lexer`: Tokenizer, comment trivia capture, and Pass 1 Go Automatic Semicolon Insertion (ASI) filter.

use qgo_span::{Diagnostic, FileId, Span};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriviaKind {
    LineComment,
    BlockComment,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trivia {
    pub kind: TriviaKind,
    pub text: String,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    // Keywords
    Package,
    Import,
    Func,
    Type,
    Struct,
    Interface,
    Map,
    Const,
    Var,
    Return,
    If,
    Else,
    For,
    Range,
    Switch,
    Case,
    Default,
    Break,
    Continue,
    Defer,
    Go,
    Chan,
    Select,
    Adj,
    Ctrl,
    Unitary,
    QFree,
    QAlloc,
    Measure,
    True,
    False,
    Nil,

    // Built-in type keywords
    Bool,
    Int,
    Int32,
    Int64,
    Uint,
    Uint64,
    Byte,
    Rune,
    Float32,
    Float64,
    Complex128,
    StringTy,
    Qubit,
    QReg,
    QInt,
    QFixed,

    // Identifiers and literals
    Ident(String),
    IntLit(i64),
    FloatLit(String),
    StringLit(String),

    // Operators & punctuation
    ColonEq,    // :=
    Arrow,      // ->
    LArrow,     // <-
    Ellipsis,   // ...
    PlusEq,     // +=
    MinusEq,    // -=
    StarEq,     // *=
    SlashEq,    // /=
    PercentEq,  // %=
    CaretEq,    // ^=
    AmpEq,      // &=
    PipeEq,     // |=
    ShlEq,      // <<=
    ShrEq,      // >>=
    PlusPlus,   // ++
    MinusMinus, // --
    Shl,        // <<
    Shr,        // >>
    EqEq,       // ==
    NotEq,      // !=
    Lt,         // <
    LtEq,       // <=
    Gt,         // >
    GtEq,       // >=
    AndAnd,     // &&
    OrOr,       // ||
    Plus,       // +
    Minus,      // -
    Star,       // *
    Slash,      // /
    Percent,    // %
    Caret,      // ^
    Amp,        // &
    Pipe,       // |
    Bang,       // !
    Tilde,      // ~
    Eq,         // =
    LParen,     // (
    RParen,     // )
    LBracket,   // [
    RBracket,   // ]
    LBrace,     // {
    RBrace,     // }
    Comma,      // ,
    Semi,       // ; (explicit or virtual ASI)
    Colon,      // :
    Dot,        // .
    Eof,
}

impl TokenKind {
    /// Go ASI rule: returns `true` if this token at the end of a line triggers
    /// automatic insertion of a virtual `;` token.
    pub fn triggers_asi(&self) -> bool {
        matches!(
            self,
            TokenKind::Ident(_)
                | TokenKind::IntLit(_)
                | TokenKind::FloatLit(_)
                | TokenKind::StringLit(_)
                | TokenKind::True
                | TokenKind::False
                | TokenKind::Nil
                | TokenKind::Break
                | TokenKind::Continue
                | TokenKind::Return
                | TokenKind::Unitary
                | TokenKind::QFree
                | TokenKind::Bool
                | TokenKind::Int
                | TokenKind::Int32
                | TokenKind::Int64
                | TokenKind::Uint
                | TokenKind::Uint64
                | TokenKind::Byte
                | TokenKind::Rune
                | TokenKind::Float32
                | TokenKind::Float64
                | TokenKind::Complex128
                | TokenKind::StringTy
                | TokenKind::Qubit
                | TokenKind::PlusPlus
                | TokenKind::MinusMinus
                | TokenKind::RParen
                | TokenKind::RBracket
                | TokenKind::RBrace
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
    pub is_virtual_semi: bool,
}

impl Token {
    pub fn new(kind: TokenKind, span: Span) -> Self {
        Self {
            kind,
            span,
            is_virtual_semi: false,
        }
    }

    pub fn virtual_semi(span: Span) -> Self {
        Self {
            kind: TokenKind::Semi,
            span,
            is_virtual_semi: true,
        }
    }
}

/// Tokenizes a QGo source file and applies Pass 1 (Go Automatic Semicolon Insertion).
pub fn lex(file: FileId, src: &str) -> (Vec<Token>, Vec<Diagnostic>) {
    let (tokens, _trivia, diags) = lex_with_trivia(file, src);
    (tokens, diags)
}

fn parse_hex_escape(src: &str, i: &mut usize, digits: usize) -> Option<char> {
    if *i + digits > src.len() {
        return None;
    }
    let slice = &src[*i..*i + digits];
    if !slice.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let code = u32::from_str_radix(slice, 16).ok()?;
    *i += digits;
    char::from_u32(code)
}

/// Tokenizes a QGo source file, capturing all comment trivia for lossless formatting,
/// and applies Pass 1 (Go Automatic Semicolon Insertion).
pub fn lex_with_trivia(file: FileId, src: &str) -> (Vec<Token>, Vec<Trivia>, Vec<Diagnostic>) {
    let mut tokens: Vec<Token> = Vec::new();
    let mut trivia: Vec<Trivia> = Vec::new();
    let mut diags: Vec<Diagnostic> = Vec::new();
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    let maybe_insert_asi = |tokens: &mut Vec<Token>, pos: u32| {
        if let Some(last) = tokens.last() {
            if last.kind.triggers_asi() {
                tokens.push(Token::virtual_semi(Span::new(file, pos, pos)));
            }
        }
    };

    while i < len {
        let b = bytes[i];
        match b {
            b' ' | b'\t' | b'\r' => {
                i += 1;
            }
            b'\n' => {
                maybe_insert_asi(&mut tokens, i as u32);
                i += 1;
            }
            b'/' if i + 1 < len && bytes[i + 1] == b'/' => {
                let start = i;
                i += 2;
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
                trivia.push(Trivia {
                    kind: TriviaKind::LineComment,
                    text: src[start..i].to_owned(),
                    span: Span::new(file, start as u32, i as u32),
                });
            }
            b'/' if i + 1 < len && bytes[i + 1] == b'*' => {
                let start = i;
                i += 2;
                let mut saw_newline = false;
                let mut closed = false;
                while i + 1 < len {
                    if bytes[i] == b'\n' {
                        saw_newline = true;
                    }
                    if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        i += 2;
                        closed = true;
                        break;
                    }
                    i += 1;
                }
                if !closed {
                    i = len;
                    diags.push(Diagnostic::error(
                        "E0101",
                        "unterminated block comment",
                        Span::new(file, start as u32, i as u32),
                    ));
                }
                trivia.push(Trivia {
                    kind: TriviaKind::BlockComment,
                    text: src[start..i].to_owned(),
                    span: Span::new(file, start as u32, i as u32),
                });
                if saw_newline {
                    maybe_insert_asi(&mut tokens, i as u32);
                }
            }
            b'"' => {
                let start = i;
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < len {
                    let ch = bytes[i];
                    if ch == b'"' {
                        i += 1;
                        closed = true;
                        break;
                    } else if ch == b'\\' && i + 1 < len {
                        let esc_start = i;
                        i += 1;
                        let esc_b = bytes[i];
                        i += 1;
                        match esc_b {
                            b'n' => s.push('\n'),
                            b't' => s.push('\t'),
                            b'r' => s.push('\r'),
                            b'0' => s.push('\0'),
                            b'a' => s.push('\x07'),
                            b'b' => s.push('\x08'),
                            b'f' => s.push('\x0C'),
                            b'v' => s.push('\x0B'),
                            b'"' => s.push('"'),
                            b'\\' => s.push('\\'),
                            b'x' => {
                                if let Some(c) = parse_hex_escape(src, &mut i, 2) {
                                    s.push(c);
                                } else {
                                    diags.push(Diagnostic::error(
                                        "E0106",
                                        "invalid hex escape sequence in string literal",
                                        Span::new(file, esc_start as u32, i as u32),
                                    ));
                                }
                            }
                            b'u' => {
                                if let Some(c) = parse_hex_escape(src, &mut i, 4) {
                                    s.push(c);
                                } else {
                                    diags.push(Diagnostic::error(
                                        "E0106",
                                        "invalid unicode escape sequence `\\uXXXX`",
                                        Span::new(file, esc_start as u32, i as u32),
                                    ));
                                }
                            }
                            b'U' => {
                                if let Some(c) = parse_hex_escape(src, &mut i, 8) {
                                    s.push(c);
                                } else {
                                    diags.push(Diagnostic::error(
                                        "E0106",
                                        "invalid unicode escape sequence `\\UXXXXXXXX`",
                                        Span::new(file, esc_start as u32, i as u32),
                                    ));
                                }
                            }
                            other => s.push(other as char),
                        }
                    } else if ch == b'\n' {
                        break;
                    } else {
                        let ch_str = &src[i..];
                        if let Some(c) = ch_str.chars().next() {
                            s.push(c);
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                }
                if !closed {
                    diags.push(Diagnostic::error(
                        "E0102",
                        "unterminated string literal",
                        Span::new(file, start as u32, i as u32),
                    ));
                }
                tokens.push(Token::new(
                    TokenKind::StringLit(s),
                    Span::new(file, start as u32, i as u32),
                ));
            }
            b'`' => {
                let start = i;
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < len {
                    if bytes[i] == b'`' {
                        i += 1;
                        closed = true;
                        break;
                    }
                    let ch_str = &src[i..];
                    if let Some(c) = ch_str.chars().next() {
                        if c != '\r' {
                            s.push(c);
                        }
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                if !closed {
                    diags.push(Diagnostic::error(
                        "E0102",
                        "unterminated raw string literal",
                        Span::new(file, start as u32, i as u32),
                    ));
                }
                tokens.push(Token::new(
                    TokenKind::StringLit(s),
                    Span::new(file, start as u32, i as u32),
                ));
            }
            b'\'' => {
                let start = i;
                i += 1;
                let val = if i < len && bytes[i] == b'\\' && i + 1 < len {
                    i += 1;
                    let esc_b = bytes[i];
                    i += 1;
                    match esc_b {
                        b'n' => b'\n' as i64,
                        b't' => b'\t' as i64,
                        b'r' => b'\r' as i64,
                        b'0' => 0i64,
                        b'\'' => b'\'' as i64,
                        b'\\' => b'\\' as i64,
                        b'x' => parse_hex_escape(src, &mut i, 2).map(|c| c as i64).unwrap_or(0),
                        b'u' => parse_hex_escape(src, &mut i, 4).map(|c| c as i64).unwrap_or(0),
                        other => other as i64,
                    }
                } else if i < len {
                    let ch = src[i..].chars().next().unwrap_or('\0');
                    i += ch.len_utf8();
                    ch as i64
                } else {
                    0
                };
                if i < len && bytes[i] == b'\'' {
                    i += 1;
                } else {
                    diags.push(Diagnostic::error(
                        "E0103",
                        "unterminated character literal",
                        Span::new(file, start as u32, i as u32),
                    ));
                }
                tokens.push(Token::new(
                    TokenKind::IntLit(val),
                    Span::new(file, start as u32, i as u32),
                ));
            }
            b'0'..=b'9' => {
                let start = i;
                if b == b'0' && i + 1 < len && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                    i += 2;
                    while i < len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                        i += 1;
                    }
                    let raw: String = src[start + 2..i].chars().filter(|&c| c != '_').collect();
                    let span = Span::new(file, start as u32, i as u32);
                    let val = match i64::from_str_radix(&raw, 16) {
                        Ok(v) => v,
                        Err(_) => {
                            diags.push(Diagnostic::error(
                                "E0104",
                                format!("invalid or overflowing hexadecimal integer literal `{}`", &src[start..i]),
                                span,
                            ));
                            0
                        }
                    };
                    tokens.push(Token::new(TokenKind::IntLit(val), span));
                } else if b == b'0' && i + 1 < len && (bytes[i + 1] == b'b' || bytes[i + 1] == b'B') {
                    i += 2;
                    while i < len && (bytes[i] == b'0' || bytes[i] == b'1' || bytes[i] == b'_') {
                        i += 1;
                    }
                    let raw: String = src[start + 2..i].chars().filter(|&c| c != '_').collect();
                    let span = Span::new(file, start as u32, i as u32);
                    let val = match i64::from_str_radix(&raw, 2) {
                        Ok(v) => v,
                        Err(_) => {
                            diags.push(Diagnostic::error(
                                "E0104",
                                format!("invalid or overflowing binary integer literal `{}`", &src[start..i]),
                                span,
                            ));
                            0
                        }
                    };
                    tokens.push(Token::new(TokenKind::IntLit(val), span));
                } else if b == b'0' && i + 1 < len && (bytes[i + 1] == b'o' || bytes[i + 1] == b'O') {
                    i += 2;
                    while i < len && ((b'0'..=b'7').contains(&bytes[i]) || bytes[i] == b'_') {
                        i += 1;
                    }
                    let raw: String = src[start + 2..i].chars().filter(|&c| c != '_').collect();
                    let span = Span::new(file, start as u32, i as u32);
                    let val = match i64::from_str_radix(&raw, 8) {
                        Ok(v) => v,
                        Err(_) => {
                            diags.push(Diagnostic::error(
                                "E0104",
                                format!("invalid or overflowing octal integer literal `{}`", &src[start..i]),
                                span,
                            ));
                            0
                        }
                    };
                    tokens.push(Token::new(TokenKind::IntLit(val), span));
                } else {
                    let mut is_float = false;
                    while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                    if i < len && bytes[i] == b'.' && (i + 1 == len || bytes[i + 1] != b'.') {
                        is_float = true;
                        i += 1;
                        while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                            i += 1;
                        }
                    }
                    if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                        is_float = true;
                        i += 1;
                        if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                            i += 1;
                        }
                        let exp_start = i;
                        while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                            i += 1;
                        }
                        if i == exp_start {
                            diags.push(Diagnostic::error(
                                "E0105",
                                format!("float literal `{}` is missing exponent digits", &src[start..i]),
                                Span::new(file, start as u32, i as u32),
                            ));
                        }
                    }
                    let raw: String = src[start..i].chars().filter(|&c| c != '_').collect();
                    let span = Span::new(file, start as u32, i as u32);
                    if is_float {
                        if raw.parse::<f64>().is_err() {
                            diags.push(Diagnostic::error(
                                "E0105",
                                format!("invalid floating-point literal `{}`", &src[start..i]),
                                span,
                            ));
                        }
                        tokens.push(Token::new(TokenKind::FloatLit(raw), span));
                    } else {
                        let val = match raw.parse::<i64>() {
                            Ok(v) => v,
                            Err(_) => {
                                diags.push(Diagnostic::error(
                                    "E0104",
                                    format!("integer literal `{}` overflows 64-bit signed integer", &src[start..i]),
                                    span,
                                ));
                                0
                            }
                        };
                        tokens.push(Token::new(TokenKind::IntLit(val), span));
                    }
                }
            }
            _ if src[i..].chars().next().map(|c| c.is_alphabetic() || c == '_').unwrap_or(false) => {
                let start = i;
                while i < len {
                    let Some(c) = src[i..].chars().next() else { break };
                    if c.is_alphanumeric() || c == '_' {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
                let word = &src[start..i];
                let kind = match word {
                    "package" => TokenKind::Package,
                    "import" => TokenKind::Import,
                    "func" => TokenKind::Func,
                    "type" => TokenKind::Type,
                    "struct" => TokenKind::Struct,
                    "interface" => TokenKind::Interface,
                    "map" => TokenKind::Map,
                    "const" => TokenKind::Const,
                    "var" => TokenKind::Var,
                    "return" => TokenKind::Return,
                    "if" => TokenKind::If,
                    "else" => TokenKind::Else,
                    "for" => TokenKind::For,
                    "range" => TokenKind::Range,
                    "switch" => TokenKind::Switch,
                    "case" => TokenKind::Case,
                    "default" => TokenKind::Default,
                    "break" => TokenKind::Break,
                    "continue" => TokenKind::Continue,
                    "defer" => TokenKind::Defer,
                    "go" => TokenKind::Go,
                    "chan" => TokenKind::Chan,
                    "select" => TokenKind::Select,
                    "adj" => TokenKind::Adj,
                    "ctrl" => TokenKind::Ctrl,
                    "unitary" => TokenKind::Unitary,
                    "qfree" => TokenKind::QFree,
                    "qalloc" => TokenKind::QAlloc,
                    "measure" => TokenKind::Measure,
                    "true" => TokenKind::True,
                    "false" => TokenKind::False,
                    "nil" => TokenKind::Nil,
                    "bool" => TokenKind::Bool,
                    "int" => TokenKind::Int,
                    "int32" => TokenKind::Int32,
                    "int64" => TokenKind::Int64,
                    "uint" => TokenKind::Uint,
                    "uint64" => TokenKind::Uint64,
                    "byte" => TokenKind::Byte,
                    "rune" => TokenKind::Rune,
                    "float32" => TokenKind::Float32,
                    "float64" => TokenKind::Float64,
                    "complex128" => TokenKind::Complex128,
                    "string" => TokenKind::StringTy,
                    "qubit" => TokenKind::Qubit,
                    "qreg" => TokenKind::QReg,
                    "qint" => TokenKind::QInt,
                    "qfixed" => TokenKind::QFixed,
                    _ => TokenKind::Ident(word.to_owned()),
                };
                tokens.push(Token::new(kind, Span::new(file, start as u32, i as u32)));
            }
            _ => {
                let start = i;
                let three = if i + 2 < len {
                    Some((bytes[i], bytes[i + 1], bytes[i + 2]))
                } else {
                    None
                };
                let two = if i + 1 < len {
                    Some((bytes[i], bytes[i + 1]))
                } else {
                    None
                };
                let (kind_opt, step) = match three {
                    Some((b'.', b'.', b'.')) => (Some(TokenKind::Ellipsis), 3),
                    Some((b'<', b'<', b'=')) => (Some(TokenKind::ShlEq), 3),
                    Some((b'>', b'>', b'=')) => (Some(TokenKind::ShrEq), 3),
                    _ => match two {
                        Some((b':', b'=')) => (Some(TokenKind::ColonEq), 2),
                        Some((b'-', b'>')) => (Some(TokenKind::Arrow), 2),
                        Some((b'<', b'-')) => (Some(TokenKind::LArrow), 2),
                        Some((b'+', b'=')) => (Some(TokenKind::PlusEq), 2),
                        Some((b'-', b'=')) => (Some(TokenKind::MinusEq), 2),
                        Some((b'*', b'=')) => (Some(TokenKind::StarEq), 2),
                        Some((b'/', b'=')) => (Some(TokenKind::SlashEq), 2),
                        Some((b'%', b'=')) => (Some(TokenKind::PercentEq), 2),
                        Some((b'^', b'=')) => (Some(TokenKind::CaretEq), 2),
                        Some((b'&', b'=')) => (Some(TokenKind::AmpEq), 2),
                        Some((b'|', b'=')) => (Some(TokenKind::PipeEq), 2),
                        Some((b'+', b'+')) => (Some(TokenKind::PlusPlus), 2),
                        Some((b'-', b'-')) => (Some(TokenKind::MinusMinus), 2),
                        Some((b'<', b'<')) => (Some(TokenKind::Shl), 2),
                        Some((b'>', b'>')) => (Some(TokenKind::Shr), 2),
                        Some((b'=', b'=')) => (Some(TokenKind::EqEq), 2),
                        Some((b'!', b'=')) => (Some(TokenKind::NotEq), 2),
                        Some((b'<', b'=')) => (Some(TokenKind::LtEq), 2),
                        Some((b'>', b'=')) => (Some(TokenKind::GtEq), 2),
                        Some((b'&', b'&')) => (Some(TokenKind::AndAnd), 2),
                        Some((b'|', b'|')) => (Some(TokenKind::OrOr), 2),
                        _ => {
                            let single = match b {
                                b'<' => Some(TokenKind::Lt),
                                b'>' => Some(TokenKind::Gt),
                                b'+' => Some(TokenKind::Plus),
                                b'-' => Some(TokenKind::Minus),
                                b'*' => Some(TokenKind::Star),
                                b'/' => Some(TokenKind::Slash),
                                b'%' => Some(TokenKind::Percent),
                                b'^' => Some(TokenKind::Caret),
                                b'&' => Some(TokenKind::Amp),
                                b'|' => Some(TokenKind::Pipe),
                                b'!' => Some(TokenKind::Bang),
                                b'~' => Some(TokenKind::Tilde),
                                b'=' => Some(TokenKind::Eq),
                                b'(' => Some(TokenKind::LParen),
                                b')' => Some(TokenKind::RParen),
                                b'[' => Some(TokenKind::LBracket),
                                b']' => Some(TokenKind::RBracket),
                                b'{' => Some(TokenKind::LBrace),
                                b'}' => Some(TokenKind::RBrace),
                                b',' => Some(TokenKind::Comma),
                                b';' => Some(TokenKind::Semi),
                                b':' => Some(TokenKind::Colon),
                                b'.' => Some(TokenKind::Dot),
                                _ => None,
                            };
                            (single, 1)
                        }
                    },
                };
                if let Some(kind) = kind_opt {
                    i += step;
                    tokens.push(Token::new(kind, Span::new(file, start as u32, i as u32)));
                } else {
                    let ch = src[i..].chars().next().unwrap_or('?');
                    i += ch.len_utf8();
                    diags.push(Diagnostic::error(
                        "E0100",
                        format!("unexpected character `{}`", ch),
                        Span::new(file, start as u32, i as u32),
                    ));
                }
            }
        }
    }

    maybe_insert_asi(&mut tokens, len as u32);
    tokens.push(Token::new(
        TokenKind::Eof,
        Span::new(file, len as u32, len as u32),
    ));

    (tokens, trivia, diags)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_go_asi_insertion() {
        let src = r#"package main
import "std/qft"

func Oracle(x qint[4], target qubit) qfree {
    var count int
    flag := qalloc()
    defer adj Compute(x) -> flag
    return
}
"#;
        let (tokens, diags) = lex(FileId(0), src);
        assert!(diags.is_empty(), "unexpected lexer errors: {:?}", diags);

        let virtual_semis = tokens.iter().filter(|t| t.is_virtual_semi).count();
        // package main; import "std/qft"; var count int; flag := qalloc(); defer adj ... -> flag; return; };
        assert_eq!(virtual_semis, 7);
    }

    #[test]
    fn test_no_asi_after_operators_or_open_delims() {
        let src = "func Add(\n a int,\n b int,\n) -> int {\n return a +\n b\n}";
        let (tokens, diags) = lex(FileId(0), src);
        assert!(diags.is_empty());
        let semis: Vec<_> = tokens
            .iter()
            .filter(|t| t.kind == TokenKind::Semi)
            .collect();
        assert_eq!(semis.len(), 2);
    }

    #[test]
    fn test_octal_overflow_trivia_and_escapes() {
        let src = "// header comment\n/* block */\nvar a = 0o755\nvar s = \"\\x41\\u03C0\"\nvar big = 99999999999999999999999\n";
        let (tokens, trivia, diags) = lex_with_trivia(FileId(0), src);
        assert_eq!(trivia.len(), 2);
        assert_eq!(trivia[0].kind, TriviaKind::LineComment);
        assert_eq!(trivia[1].kind, TriviaKind::BlockComment);
        assert!(tokens.iter().any(|t| t.kind == TokenKind::IntLit(0o755)));
        assert!(tokens.iter().any(|t| t.kind == TokenKind::StringLit("Aπ".to_owned())));
        assert!(diags.iter().any(|d| d.code == "E0104"));
    }
}
