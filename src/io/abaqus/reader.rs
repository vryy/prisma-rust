//! Splits a deck into keyword blocks: comments, continuation lines,
//! `*INCLUDE`, parameters and data-line fields.

use crate::error::{Error, Result};
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// Position in the input, for error messages.
#[derive(Clone, Debug)]
pub(super) struct Loc {
    file: Rc<str>,
    line: usize,
}

impl Loc {
    pub fn err<T>(&self, msg: impl std::fmt::Display) -> Result<T> {
        Err(Error::Input(format!("{}:{}: {msg}", self.file, self.line)))
    }
}

pub(super) struct Line {
    pub text: String,
    pub loc: Loc,
}

impl Line {
    /// Comma-separated fields, trimmed, without trailing empty ones but at
    /// least one. More than `max` is an error.
    pub fn fields(&self, max: usize) -> Result<Vec<&str>> {
        let mut f = split(&self.text);
        while f.len() > 1 && f.last().is_some_and(|s| s.is_empty()) {
            f.pop();
        }
        if f.len() > max {
            return self.loc.err(format!(
                "expected at most {max} values, found {}: '{}'",
                f.len(),
                self.text
            ));
        }
        Ok(f)
    }
    /// Field `i` as a number; `default` if it is blank or missing.
    pub fn real(&self, f: &[&str], i: usize, default: f64) -> Result<f64> {
        match f.get(i) {
            None | Some(&"") => Ok(default),
            Some(s) => real(s).map_or_else(|| self.loc.err(format!("bad number '{s}'")), Ok),
        }
    }
    pub fn label(&self, s: &str) -> Result<u32> {
        match s.parse() {
            Ok(n) if n > 0 => Ok(n),
            _ => self
                .loc
                .err(format!("expected a positive integer, found '{s}'")),
        }
    }
}

/// Finite number, also with a Fortran `D` exponent.
fn real(s: &str) -> Option<f64> {
    let v: f64 = match s.contains(['d', 'D']) {
        true => s.replace(['d', 'D'], "e").parse().ok()?,
        false => s.parse().ok()?,
    };
    v.is_finite().then_some(v)
}

/// Split at commas outside double quotes.
fn split(s: &str) -> Vec<&str> {
    let mut quoted = false;
    s.split(|c| {
        quoted ^= c == '"';
        c == ',' && !quoted
    })
    .map(str::trim)
    .collect()
}

/// Names are case-insensitive unless quoted.
pub(super) fn name(s: &str) -> String {
    match s.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        Some(q) => q.to_string(),
        None => s.to_ascii_uppercase(),
    }
}

/// One keyword line with its data lines.
pub(super) struct Block {
    pub keyword: String,
    params: Vec<(String, Option<String>)>,
    pub data: Vec<Line>,
    pub loc: Loc,
}

impl Block {
    fn new(line: Line) -> Result<Self> {
        let mut parts = split(&line.text).into_iter();
        // keyword and parameter names: upper case, single blanks
        let norm = |s: &str| {
            let words: Vec<&str> = s.split_whitespace().collect();
            words.join(" ").to_ascii_uppercase()
        };
        let keyword = norm(parts.next().unwrap_or("").trim_start_matches('*'));
        let mut params: Vec<(String, Option<String>)> = Vec::new();
        for p in parts.filter(|p| !p.is_empty()) {
            let (k, v) = match p.split_once('=') {
                Some((k, v)) => (norm(k), Some(v.trim().to_string())),
                None => (norm(p), None),
            };
            if params.iter().any(|(q, _)| *q == k) {
                return line
                    .loc
                    .err(format!("*{keyword}: parameter {k} given twice"));
            }
            params.push((k, v));
        }
        Ok(Self {
            keyword,
            params,
            data: Vec::new(),
            loc: line.loc,
        })
    }
    /// Reject parameters other than these.
    pub fn allow(&self, known: &[&str]) -> Result<()> {
        match self
            .params
            .iter()
            .find(|(k, _)| !known.contains(&k.as_str()))
        {
            Some((k, _)) => self.err(format!("parameter {k} is not supported")),
            None => Ok(()),
        }
    }
    pub fn has(&self, key: &str) -> bool {
        self.params.iter().any(|(k, _)| k == key)
    }
    /// Value of a parameter as written, `None` if the parameter is absent.
    pub fn raw(&self, key: &str) -> Result<Option<&str>> {
        match self.params.iter().find(|(k, _)| k == key) {
            None => Ok(None),
            Some((_, Some(v))) if !v.is_empty() => Ok(Some(v)),
            Some(_) => self.err(format!("parameter {key} needs a value")),
        }
    }
    /// Value of a parameter as a [`name`].
    pub fn get(&self, key: &str) -> Result<Option<String>> {
        Ok(self.raw(key)?.map(name))
    }
    pub fn require(&self, key: &str) -> Result<String> {
        match self.get(key)? {
            Some(v) => Ok(v),
            None => self.err(format!("parameter {key} is required")),
        }
    }
    pub fn no_data(&self) -> Result<()> {
        match self.data.first() {
            Some(l) => l.loc.err(format!("*{} takes no data lines", self.keyword)),
            None => Ok(()),
        }
    }
    /// The single data line of an option that has exactly one.
    pub fn one_line(&self) -> Result<&Line> {
        match self.data.as_slice() {
            [l] => Ok(l),
            [] => self.err("data line is missing"),
            [_, l, ..] => l.loc.err(format!(
                "*{}: only one data line is supported",
                self.keyword
            )),
        }
    }
    pub fn err<T>(&self, msg: impl std::fmt::Display) -> Result<T> {
        self.loc.err(format!("*{}: {msg}", self.keyword))
    }
}

struct Source {
    name: Rc<str>,
    text: String,
    pos: usize,
    line: usize,
}

/// Iterates over the keyword blocks of a deck and its includes.
pub(super) struct Reader {
    stack: Vec<Source>,
    /// Folder that `*INCLUDE` paths are relative to.
    dir: Option<PathBuf>,
    next_keyword: Option<Line>,
}

const MAX_INCLUDE_DEPTH: usize = 16;

impl Reader {
    pub fn from_text(text: &str) -> Self {
        let mut r = Self {
            stack: Vec::new(),
            dir: None,
            next_keyword: None,
        };
        r.push("<input>", text.to_string());
        r
    }
    pub fn from_file(path: &Path) -> Result<Self> {
        let mut r = Self::from_text("");
        r.stack.clear();
        r.dir = Some(path.parent().unwrap_or(Path::new("")).to_path_buf());
        r.open(path).map_err(Error::Input)?;
        Ok(r)
    }
    fn push(&mut self, name: &str, text: String) {
        self.stack.push(Source {
            name: name.into(),
            text,
            pos: 0,
            line: 0,
        });
    }
    fn open(&mut self, path: &Path) -> std::result::Result<(), String> {
        let name = path.display().to_string();
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read {name}: {e}"))?;
        // headings and comments are often in a legacy 8-bit encoding
        self.push(&name, String::from_utf8_lossy(&bytes).into_owned());
        Ok(())
    }

    /// Next line of the current file that is not blank or a comment.
    fn next_physical(&mut self) -> Option<Line> {
        while let Some(s) = self.stack.last_mut() {
            while s.pos < s.text.len() {
                let rest = &s.text[s.pos..];
                let len = rest.find('\n').map_or(rest.len(), |i| i + 1);
                let text = rest[..len].trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
                s.pos += len;
                s.line += 1;
                if !text.is_empty() && !text.starts_with("**") {
                    return Some(Line {
                        text: text.to_string(),
                        loc: Loc {
                            file: s.name.clone(),
                            line: s.line,
                        },
                    });
                }
            }
            self.stack.pop();
        }
        None
    }

    /// Next logical line: keyword lines are joined with their continuation
    /// lines, and `*INCLUDE` is replaced by the file, wherever it occurs.
    fn next_line(&mut self) -> Result<Option<Line>> {
        while let Some(mut line) = self.next_physical() {
            if !line.text.starts_with('*') {
                return Ok(Some(line));
            }
            while line.text.ends_with(',') {
                match self.next_physical() {
                    Some(l) if !l.text.starts_with('*') => line.text += &l.text,
                    _ => return line.loc.err("keyword line ends with a comma"),
                }
            }
            let is_include = split(&line.text)[0].eq_ignore_ascii_case("*include");
            if !is_include {
                return Ok(Some(line));
            }
            let b = Block::new(line)?;
            b.allow(&["INPUT"])?;
            let file = b.raw("INPUT")?.map(|f| f.trim_matches('"'));
            match (file, &self.dir) {
                (None, _) => return b.err("parameter INPUT is required"),
                (_, None) => return b.err("only possible when the deck is read from a file"),
                _ if self.stack.len() >= MAX_INCLUDE_DEPTH => {
                    return b.err("files are nested too deeply");
                }
                (Some(f), Some(d)) => {
                    let path = d.join(f);
                    self.open(&path).or_else(|e| b.err(e))?;
                }
            }
        }
        Ok(None)
    }

    pub fn next_block(&mut self) -> Result<Option<Block>> {
        let first = match self.next_keyword.take() {
            Some(l) => l,
            None => match self.next_line()? {
                Some(l) => l,
                None => return Ok(None),
            },
        };
        if !first.text.starts_with('*') {
            return first.loc.err("data line before the first keyword");
        }
        let mut block = Block::new(first)?;
        while let Some(l) = self.next_line()? {
            if l.text.starts_with('*') {
                self.next_keyword = Some(l);
                break;
            }
            block.data.push(l);
        }
        Ok(Some(block))
    }
}
