//! UMAT on an NVIDIA GPU, compiled with `nvfortran` through OpenACC.
//!
//! Everything that can be known is checked before the analysis, see [`Nvidia::new`]. What
//! fails is a reason to stay on the CPU and not an error.

use super::library::{ABA_PARAM, Call, Folder, UTILITIES, load, pad_name};
use std::collections::BTreeSet;
use std::ffi::{OsString, c_char, c_int};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// `prisma_umat_batch` in `fortran/acc/batch.f90`.
type BatchFn = unsafe extern "C" fn(
    n: c_int,
    ndi: c_int,
    nshr: c_int,
    ntens: c_int,
    nstatv: c_int,
    nprops: c_int,
    nv: c_int,
    np: c_int,
    stress: *mut f64,
    statev: *mut f64,
    ddsdde: *mut f64,
    energy: *mut f64,
    stran: *const f64,
    dstran: *const f64,
    time: *const f64,
    dtime: f64,
    name: *const c_char,
    props: *const f64,
    coords: *const f64,
    rot: *const f64,
    celent: *const f64,
    noel: *const c_int,
    npt: *const c_int,
    jstep: *const c_int,
    kinc: c_int,
    pnewdt: *mut f64,
) -> c_int;

const STOP: &str = include_str!("fortran/acc/stop.f90");
const BATCH: &str = include_str!("fortran/acc/batch.f90");
const PROBE: &str = include_str!("fortran/acc/probe.f90");
/// How long the test of the GPU may take.
const PROBE_TIME: Duration = Duration::from_secs(60);

/// A UMAT that runs on the GPU for many points at once.
pub(super) struct Nvidia {
    batch: BatchFn,
    // closed before its file is deleted
    _library: libloading::Library,
    _folder: Folder,
}

type Checked<T> = std::result::Result<T, String>;

impl Nvidia {
    /// Checks, in this order, that there is an `nvfortran`, that a small program made with it
    /// computes on a GPU, that the subroutine keeps nothing between calls and writes no output,
    /// and that it compiles for the GPU. The error is the reason why it cannot be used.
    pub fn new(source: &Path, fixed: bool) -> Checked<Self> {
        if !cfg!(target_os = "linux") {
            return Err("nvfortran is only supported on Linux".into());
        }
        let compiler = find_compiler()?;
        let folder = Folder::new().map_err(|e| e.to_string())?;
        probe(&compiler, &folder)?;
        let text =
            std::fs::read(source).map_err(|e| format!("cannot read {}: {e}", source.display()))?;
        let text = String::from_utf8_lossy(&text);
        let parent = source.parent().unwrap_or(Path::new("."));
        check_source(&text, fixed, parent, 0)?;

        let write = |name: &str, text: &str| folder.write(name, text).map_err(|e| e.to_string());
        write("ABA_PARAM.INC", ABA_PARAM)?;
        write("aba_param.inc", ABA_PARAM)?;
        // all in one file, since code for the GPU in a shared library is not linked
        let input = if fixed { "umat_gpu.f" } else { "umat_gpu.f90" };
        write(input, &combine(&text, fixed))?;
        let form: &[&str] = match fixed {
            true => &["-Mfixed", "-Mextend"],
            false => &["-Mfree"],
        };
        let mut include = OsString::from("-I");
        include.push(parent);
        let output = (Command::new(&compiler).current_dir(&folder.0))
            .args(["-O2", "-fPIC", "-shared", "-acc=gpu", "-gpu=nordc"])
            .args(["-Mrecursive", "-Mpreprocess"])
            .args(form)
            .arg("-I.")
            .arg(include)
            .args(["-o", "umat_gpu.so", input])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("cannot run {}: {e}", compiler.display()))?;
        if !output.status.success() {
            return Err(format!(
                "nvfortran cannot compile it for the GPU:\n{}",
                first_lines(&[&output.stdout, &output.stderr], 12)
            ));
        }
        let in_file = |e: libloading::Error| format!("cannot load it for the GPU: {e}");
        // SAFETY: the same code as for the CPU, which the caller trusts.
        let library = unsafe { load(&folder.0.join("umat_gpu.so")) }.map_err(in_file)?;
        // SAFETY: the function is that of `batch.f90`.
        let batch = *unsafe { library.get::<BatchFn>(b"prisma_umat_batch\0") }.map_err(in_file)?;
        Ok(Self {
            batch,
            _library: library,
            _folder: folder,
        })
    }

    /// Call the subroutine for points of the same material and time. Returns for each whether
    /// it accepts the increment, or `None` if it wants to end the program; the calls then
    /// have to be made on the CPU.
    pub fn call(&self, calls: &mut [&mut Call]) -> Option<Vec<bool>> {
        let Some(first) = calls.first() else {
            return Some(Vec::new());
        };
        let n = calls.len();
        let (nshr, ntens) = (first.nshr, 3 + first.nshr);
        let (nstatv, nprops) = (first.statev.len(), first.props.len());
        let (nv, np) = (nstatv.max(1), nprops.max(1));
        let (time, dtime, increment) = (first.time, first.dtime, first.increment);
        let name = pad_name(first.name);
        let jstep = [first.step as c_int, 1, first.finite as c_int, 0];
        let mut props = first.props.to_vec();
        props.resize(np, 0.0);

        fn gather<'a>(calls: &[&mut Call<'a>], f: impl Fn(&Call<'a>, &mut Vec<f64>)) -> Vec<f64> {
            let mut v = Vec::new();
            calls.iter().for_each(|c| f(c, &mut v));
            v
        }
        let mut stress = gather(calls, |c, v| v.extend(c.stress));
        let mut statev = gather(calls, |c, v| {
            v.extend(&c.statev);
            v.resize(v.len() + nv - nstatv, 0.0);
        });
        let mut energy = gather(calls, |c, v| v.extend(c.energies));
        let stran = gather(calls, |c, v| v.extend(c.strain));
        let dstran = gather(calls, |c, v| v.extend(c.dstrain));
        let coords = gather(calls, |c, v| v.extend(c.coords));
        let rot = gather(calls, |c, v| {
            v.extend(c.deformation.as_flattened().as_flattened())
        });
        let celent = gather(calls, |c, v| v.push(c.length));
        let noel: Vec<c_int> = calls.iter().map(|c| c.element as c_int).collect();
        let npt: Vec<c_int> = calls.iter().map(|c| c.point as c_int).collect();
        let mut ddsdde = vec![0.0; n * ntens * ntens];
        let mut pnewdt = vec![1.0; n];
        // SAFETY: the arrays have the lengths that `batch.f90` declares and outlive the call.
        let stopped = unsafe {
            (self.batch)(
                n as c_int,
                3,
                nshr as c_int,
                ntens as c_int,
                nstatv as c_int,
                nprops as c_int,
                nv as c_int,
                np as c_int,
                stress.as_mut_ptr(),
                statev.as_mut_ptr(),
                ddsdde.as_mut_ptr(),
                energy.as_mut_ptr(),
                stran.as_ptr(),
                dstran.as_ptr(),
                time.as_ptr(),
                dtime,
                name.as_ptr().cast(),
                props.as_ptr(),
                coords.as_ptr(),
                rot.as_ptr(),
                celent.as_ptr(),
                noel.as_ptr(),
                npt.as_ptr(),
                jstep.as_ptr(),
                increment as c_int,
                pnewdt.as_mut_ptr(),
            )
        };
        if stopped != 0 {
            return None;
        }
        for (i, c) in calls.iter_mut().enumerate() {
            c.stress.copy_from_slice(&stress[6 * i..][..6]);
            c.statev.copy_from_slice(&statev[nv * i..][..nstatv]);
            c.energies.copy_from_slice(&energy[3 * i..][..3]);
            let t = ntens * ntens;
            c.ddsdde[..t].copy_from_slice(&ddsdde[t * i..][..t]);
        }
        Some(pnewdt.iter().map(|&p| p >= 1.0).collect())
    }
}

/// `nvfortran`, or the one in the environment variable `NVFORTRAN`.
fn find_compiler() -> Checked<PathBuf> {
    let name = std::env::var_os("NVFORTRAN").filter(|s| !s.is_empty());
    let mut name = PathBuf::from(name.unwrap_or_else(|| "nvfortran".into()));
    // it is run in another folder; a bare name is searched for in PATH
    if name.components().count() > 1 {
        name = (name.canonicalize()).map_err(|_| format!("{} was not found", name.display()))?;
    }
    match Command::new(&name).arg("--version").output() {
        Err(_) => Err(format!("{} was not found", name.display())),
        Ok(o) if String::from_utf8_lossy(&o.stdout).contains("nvfortran") => Ok(name),
        Ok(_) => Err(format!("{} is not nvfortran", name.display())),
    }
}

/// A program of its own tests the GPU, as an error of the NVIDIA runtime ends the process.
fn probe(compiler: &Path, folder: &Folder) -> Checked<()> {
    folder
        .write("probe.f90", PROBE)
        .map_err(|e| e.to_string())?;
    let output = (Command::new(compiler).current_dir(&folder.0))
        .args(["-acc=gpu", "-Mpreprocess", "-o", "probe", "probe.f90"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run {}: {e}", compiler.display()))?;
    if !output.status.success() {
        return Err(format!(
            "nvfortran cannot compile a test program:\n{}",
            first_lines(&[&output.stdout, &output.stderr], 6)
        ));
    }
    let run = || -> std::io::Result<Option<std::process::Output>> {
        let mut child = Command::new(folder.0.join("probe"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let start = Instant::now();
        while child.try_wait()?.is_none() {
            if start.elapsed() > PROBE_TIME {
                child.kill()?;
                child.wait()?;
                return Ok(None);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        child.wait_with_output().map(Some)
    };
    match run() {
        Err(e) => Err(format!("cannot run the test of the GPU: {e}")),
        Ok(None) => Err("the test of the GPU does not end".into()),
        Ok(Some(o)) if o.status.success() && o.stdout.starts_with(b"ok") => Ok(()),
        Ok(Some(o)) => Err(format!(
            "the test of the GPU failed: {}",
            first_lines(&[&o.stdout, &o.stderr], 3)
        )),
    }
}

fn first_lines(texts: &[&[u8]], n: usize) -> String {
    let text: Vec<_> = texts.iter().map(|t| String::from_utf8_lossy(t)).collect();
    let lines = text.iter().flat_map(|t| t.lines());
    let lines: Vec<&str> = lines.filter(|l| !l.trim().is_empty()).take(n).collect();
    lines.join("\n")
}

/// A statement in lower case without label, strings and comment, and the lines that it takes.
struct Statement {
    text: String,
    lines: std::ops::Range<usize>,
}

/// Join continuation lines. Good enough to find subprograms and declarations; what it gets
/// wrong the compiler or the comparison with the CPU finds.
fn statements(text: &str, fixed: bool) -> Vec<Statement> {
    let mut all: Vec<Statement> = Vec::new();
    let mut open = false; // free form: the last line ended with &
    for (i, line) in text.lines().enumerate() {
        let comment = match fixed {
            true => line.starts_with(['c', 'C', '*', '!', 'd', 'D', '#']),
            false => line.trim_start().starts_with(['!', '#']),
        };
        if comment || line.trim().is_empty() {
            continue;
        }
        let code = without_strings(line);
        let column_6 = code.chars().nth(5);
        let label = code.chars().take(5);
        let continues = match fixed {
            true => {
                !line.starts_with('\t')
                    && label.clone().all(|c| c == ' ')
                    && column_6.is_some_and(|c| c != ' ' && c != '0')
            }
            false => open,
        };
        let code: String = match fixed && !line.starts_with('\t') {
            true => code.chars().skip(6).collect(),
            false => code,
        };
        let mut code = code.trim();
        open = !fixed && code.ends_with('&');
        if !fixed {
            code = code.trim_matches('&').trim();
        }
        let code = code.to_ascii_lowercase();
        match all.last_mut().filter(|_| continues) {
            Some(last) => {
                last.text += " ";
                last.text += &code;
                last.lines.end = i + 1;
            }
            None => {
                let code = code.trim_start_matches(|c: char| c.is_ascii_digit());
                // several statements on a line
                for part in code.split(';') {
                    all.push(Statement {
                        text: part.trim().to_string(),
                        lines: i..i + 1,
                    });
                }
            }
        }
    }
    all
}

/// The line up to a comment, with strings emptied.
fn without_strings(line: &str) -> String {
    let (mut out, mut quote) = (String::new(), None);
    for c in line.chars() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                    out.push(c);
                }
            }
            None if c == '!' => break,
            None => {
                if c == '\'' || c == '"' {
                    quote = Some(c);
                }
                out.push(c);
            }
        }
    }
    out
}

fn words(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
}

/// Name of the subprogram that a statement begins.
fn subprogram(statement: &str) -> Option<&str> {
    const BEFORE: [&str; 15] = [
        "recursive",
        "pure",
        "elemental",
        "impure",
        "module",
        "real",
        "integer",
        "double",
        "precision",
        "logical",
        "complex",
        "character",
        "kind",
        "len",
        "attributes",
    ];
    let mut words = words(statement);
    loop {
        let w = words.next()?;
        if w == "subroutine" || w == "function" {
            return words.next();
        }
        if !BEFORE.contains(&w) && !w.starts_with(|c: char| c.is_ascii_digit()) {
            return None;
        }
    }
}

/// Reject what cannot work for many points at the same time.
fn check_source(text: &str, fixed: bool, folder: &Path, depth: usize) -> Checked<()> {
    for s in statements(text, fixed) {
        let t = s.text.as_str();
        let first = words(t).next().unwrap_or("");
        let assigned = t.contains('=') && !t.contains("::");
        let keeps = match first {
            "common" | "save" | "data" => !assigned && !t.starts_with(&format!("{first}(")),
            _ => match t.split_once("::") {
                // a declaration with a value keeps the variable
                Some((kind, names)) => {
                    let parameter = words(kind).any(|w| w == "parameter");
                    let value = names.replace("=>", "").contains('=');
                    words(kind).any(|w| w == "save") || (value && !parameter)
                }
                None => false,
            },
        };
        let line = s.lines.start + 1;
        if keeps {
            return Err(format!(
                "it keeps variables between calls (line {line}: {t}); use PARAMETER for constants"
            ));
        }
        // also after IF (...)
        let action = match (first, t.rfind(')')) {
            ("if", Some(_)) => after_parenthesis(t),
            _ => t,
        };
        let word = words(action).next().unwrap_or("");
        let output = ["write", "read", "open", "close", "print"].contains(&word);
        let rest = action.get(word.len()..).unwrap_or("").trim_start();
        let call = match word {
            "print" => rest.starts_with(['*', '\'', '"']),
            "read" => rest.starts_with(['(', '*']) && !closes_with_assignment(rest),
            _ => rest.starts_with('(') && !closes_with_assignment(rest),
        };
        if output && call {
            return Err(format!("it reads or writes files (line {line}: {t})"));
        }
    }
    // the same for included files, if they are next to it
    if depth < 8 {
        for line in text.lines() {
            let l = line.trim().trim_start_matches('#').trim_start();
            let is_include = l
                .get(..7)
                .is_some_and(|w| w.eq_ignore_ascii_case("include"));
            let name = l.get(7..).unwrap_or("").trim();
            let name = name.trim_matches(['\'', '"']);
            if is_include
                && !name.eq_ignore_ascii_case("ABA_PARAM.INC")
                && let Ok(text) = std::fs::read(folder.join(name))
            {
                let text = String::from_utf8_lossy(&text);
                check_source(&text, fixed, folder, depth + 1)
                    .map_err(|e| format!("{name}: {e}"))?;
            }
        }
    }
    Ok(())
}

/// What follows the parenthesis that closes the first one.
fn after_parenthesis(s: &str) -> &str {
    let mut depth = 0;
    for (i, c) in s.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return s[i + 1..].trim_start();
                }
            }
            _ => {}
        }
    }
    ""
}
/// `(...) =`: an array of that name.
fn closes_with_assignment(s: &str) -> bool {
    after_parenthesis(s).starts_with('=')
}

/// The source for the GPU: the user's file with a directive in every subprogram, the utility
/// routines that it needs and does not have, and the loop over the points.
fn combine(text: &str, fixed: bool) -> String {
    let mut all = own(STOP, fixed);
    let user = statements(text, fixed);
    let defined: BTreeSet<&str> = user.iter().filter_map(|s| subprogram(&s.text)).collect();
    let used: BTreeSet<&str> = user.iter().flat_map(|s| words(&s.text)).collect();
    all += &with_directives(text, fixed);
    let mut needed: BTreeSet<&str> = used.difference(&defined).copied().collect();
    // what the routines call themselves
    for (name, calls) in [
        ("sprinc", "sprind"),
        ("sprind", "tensor"),
        ("rotsig", "tensor"),
    ] {
        if needed.contains(name) && !defined.contains(calls) {
            needed.insert(calls);
        }
    }
    let acc = [
        ("xit", include_str!("fortran/acc/xit.f90")),
        ("stdb_abqerr", include_str!("fortran/acc/stdb_abqerr.f90")),
    ];
    let on_device = ["sinv", "tensor", "sprind", "sprinc", "rotsig"];
    let others = UTILITIES.iter().filter(|(n, _)| on_device.contains(n));
    for (name, text) in others.chain(&acc) {
        if needed.contains(name) {
            all += &own(&with_directives(text, false), fixed);
        }
    }
    all + &own(BATCH, fixed)
}

/// `!$acc routine seq` after the head of every subprogram and its `USE` statements.
fn with_directives(text: &str, fixed: bool) -> String {
    let statements = statements(text, fixed);
    let mut after = BTreeSet::new();
    for (i, s) in statements.iter().enumerate() {
        if subprogram(&s.text).is_some() {
            let uses = (statements[i + 1..].iter())
                .take_while(|s| ["use", "import"].contains(&words(&s.text).next().unwrap_or("")));
            after.insert(uses.last().unwrap_or(s).lines.end);
        }
    }
    let mut out = String::new();
    for (i, line) in text.lines().enumerate() {
        out += line;
        out.push('\n');
        if after.contains(&(i + 1)) {
            out += "!$acc routine seq\n";
        }
    }
    out
}

/// Free form of this crate's own files, in fixed form if asked for. Directives continue with
/// `!$acc&`, which both forms have.
fn own(text: &str, fixed: bool) -> String {
    if !fixed {
        return format!("{text}\n");
    }
    let (mut out, mut continues) = (String::new(), false);
    for line in text.lines() {
        let directive = line.starts_with("!$acc");
        if line.trim_start().starts_with('!') && !directive {
            continue;
        }
        let body = line.trim_end();
        let more = body.ends_with('&');
        let body = body.strip_suffix('&').unwrap_or(body);
        out += match (directive, continues) {
            (true, _) => "",
            (false, true) => "     &",
            (false, false) => "      ",
        };
        out += body;
        out.push('\n');
        continues = more;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_subprograms() {
        for (s, name) in [
            ("subroutine umat(stress,", Some("umat")),
            ("recursive subroutine a", Some("a")),
            ("real*8 function f(x)", Some("f")),
            ("real(kind=8) function f(x)", Some("f")),
            ("double precision function f(x)", Some("f")),
            ("end subroutine umat", None),
            ("end function", None),
            ("x = function_value", None),
            ("call subroutine_a", None),
            ("end", None),
        ] {
            assert_eq!(subprogram(s), name, "{s}");
        }
    }

    #[test]
    fn puts_directives_after_the_head() {
        let fixed =
            "C     x\n      SUBROUTINE UMAT(A,\n     1 B)\nC     y\n      INCLUDE 'X'\n      END\n";
        let out = with_directives(fixed, true);
        assert!(
            out.contains("     1 B)\n!$acc routine seq\nC     y\n"),
            "{out}"
        );
        let free = "subroutine umat(a, & ! first\n  b)\n  use m\n  implicit none\nend\n\
                    real(8) function g(x)\nend function g\n";
        let out = with_directives(free, false);
        assert!(
            out.contains("  use m\n!$acc routine seq\n  implicit"),
            "{out}"
        );
        assert!(
            out.contains("g(x)\n!$acc routine seq\nend function"),
            "{out}"
        );
        assert_eq!(out.matches("!$acc").count(), 2);
    }

    #[test]
    fn rejects_what_cannot_run_in_parallel() {
        let check = |s: &str, fixed| check_source(s, fixed, Path::new("."), 0);
        for (line, part) in [
            ("      COMMON /A/ B", "keeps"),
            ("      SAVE", "keeps"),
            ("      SAVE X", "keeps"),
            ("      DATA IR/1,2/", "keeps"),
            ("      REAL*8, SAVE :: X", "keeps"),
            ("      INTEGER :: N = 0", "keeps"),
            ("      WRITE(6,*) X", "files"),
            ("   10 WRITE(6,*) X", "files"),
            ("      IF (A(1).GT.0) WRITE(7,*) 'x'", "files"),
            ("      PRINT *, X", "files"),
            ("      OPEN(UNIT=10)", "files"),
        ] {
            let e = check(line, true).expect_err(line);
            assert!(e.contains(part), "{line}: {e}");
        }
        for line in [
            "C     COMMON /A/ B",
            "      DATA(1) = 2",
            "      SAVE = 3",
            "      SAVED = 3",
            "      WRITE(1) = 2",
            "      INTEGER, PARAMETER :: N = 3",
            "      REAL*8 X(3)",
            "      X = 1 ! WRITE(6,*)",
            "      CALL STDB_ABQERR(1,'DATA A/1/',I,R,C)",
        ] {
            assert_eq!(check(line, true), Ok(()), "{line}");
        }
    }
}
