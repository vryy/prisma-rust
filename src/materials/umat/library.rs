//! Compiles and loads a user subroutine UMAT.

use super::UserMaterial;
use super::nvidia::Nvidia;
use crate::error::{Error, Result};
use rayon::prelude::*;
use std::ffi::{OsString, c_char, c_int};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// `SUBROUTINE UMAT(STRESS, STATEV, ...)`. Fortran passes everything by reference, and the
/// length of `CMNAME` by value at the end.
type UmatFn = unsafe extern "C" fn(
    stress: *mut f64,
    statev: *mut f64,
    ddsdde: *mut f64,
    sse: *mut f64,
    spd: *mut f64,
    scd: *mut f64,
    rpl: *mut f64,
    ddsddt: *mut f64,
    drplde: *mut f64,
    drpldt: *mut f64,
    stran: *mut f64,
    dstran: *mut f64,
    time: *mut f64,
    dtime: *mut f64,
    temp: *mut f64,
    dtemp: *mut f64,
    predef: *mut f64,
    dpred: *mut f64,
    cmname: *mut c_char,
    ndi: *mut c_int,
    nshr: *mut c_int,
    ntens: *mut c_int,
    nstatv: *mut c_int,
    props: *mut f64,
    nprops: *mut c_int,
    coords: *mut f64,
    drot: *mut f64,
    pnewdt: *mut f64,
    celent: *mut f64,
    dfgrd0: *mut f64,
    dfgrd1: *mut f64,
    noel: *mut c_int,
    npt: *mut c_int,
    layer: *mut c_int,
    kspt: *mut c_int,
    jstep: *mut c_int,
    kinc: *mut c_int,
    cmname_len: usize,
);

/// Length of `CMNAME`.
const NAME: usize = 80;
/// The name of a material as Fortran wants it.
pub(super) fn pad_name(s: &str) -> [u8; NAME] {
    let mut name = [b' '; NAME];
    name.iter_mut().zip(s.bytes()).for_each(|(n, b)| *n = b);
    name
}

pub(super) const ABA_PARAM: &str = include_str!("fortran/ABA_PARAM.INC");
/// Utility routines that Abaqus has. They go to an archive, so that the linker takes only
/// those that the user's file calls and does not define itself.
pub(super) const UTILITIES: [(&str, &str); 9] = [
    ("sinv", include_str!("fortran/sinv.f90")),
    ("tensor", include_str!("fortran/tensor.f90")),
    ("sprind", include_str!("fortran/sprind.f90")),
    ("sprinc", include_str!("fortran/sprinc.f90")),
    ("rotsig", include_str!("fortran/rotsig.f90")),
    ("xit", include_str!("fortran/xit.f90")),
    ("stdb_abqerr", include_str!("fortran/stdb_abqerr.f90")),
    ("getjobname", include_str!("fortran/getjobname.f90")),
    ("getoutdir", include_str!("fortran/getoutdir.f90")),
];

/// What one call passes to the subroutine and gets back. Components are in Abaqus' order.
#[derive(Clone)]
pub(super) struct Call<'a> {
    pub stress: [f64; 6],
    pub statev: Vec<f64>,
    /// `ddsdde[i + ntens * j] = d stress_i / d strain_j`, as Fortran stores it.
    pub ddsdde: [f64; 36],
    /// Elastic strain energy, plastic and creep dissipation.
    pub energies: [f64; 3],
    pub strain: [f64; 6],
    pub dstrain: [f64; 6],
    /// Step and total time at the start of the increment.
    pub time: [f64; 2],
    pub dtime: f64,
    pub name: &'a str,
    pub nshr: usize,
    pub props: &'a [f64],
    pub coords: [f64; 3],
    pub length: f64,
    pub element: usize,
    pub point: usize,
    pub step: usize,
    pub increment: usize,
    /// Finite strain.
    pub finite: bool,
    /// `DROT`, `DFGRD0` and `DFGRD1`, `[column][row]`.
    pub deformation: [[[f64; 3]; 3]; 3],
}

/// Points of each call on the GPU that are compared with the CPU, and how much they may differ.
const COMPARED: usize = 8;
const TOLERANCE: f64 = 1e-6;

impl Call<'_> {
    /// What differs from the same call on the CPU, if anything does.
    fn difference(&self, cpu: &Self) -> Option<String> {
        let energies = |c: &Self| c.energies.to_vec();
        [
            ("STRESS", self.stress.to_vec(), cpu.stress.to_vec()),
            ("DDSDDE", self.ddsdde.to_vec(), cpu.ddsdde.to_vec()),
            ("STATEV", self.statev.clone(), cpu.statev.clone()),
            ("SSE, SPD, SCD", energies(self), energies(cpu)),
        ]
        .into_iter()
        .find_map(|(name, a, b)| {
            let finite = b.iter().filter(|b| b.is_finite());
            let size = finite.fold(0.0, |m: f64, b| m.max(b.abs()));
            // without plastic flow a stress can be nothing but round-off
            let floor = match name {
                "STRESS" => cpu.ddsdde.iter().fold(0.0, |m: f64, d| m.max(d.abs())) * 1e-9,
                _ => 1e-12,
            };
            let close = |a: f64, b: f64| match b.is_finite() {
                true => (a - b).abs() <= TOLERANCE * size + floor,
                false => !a.is_finite(),
            };
            let i = a.iter().zip(&b).position(|(&a, &b)| !close(a, b))?;
            let (e, p) = (self.element, self.point);
            Some(format!(
                "{name}({}) = {:e} instead of {:e} in element {e}, point {p}",
                i + 1,
                a[i],
                b[i]
            ))
        })
    }
}

/// A user subroutine UMAT, loaded into the program.
///
/// Calls are made one at a time, unless [`parallel`](Self::parallel) is set, because many UMATs
/// keep data in `COMMON` blocks or in local arrays that the compiler makes static.
pub struct UserLibrary {
    path: PathBuf,
    umat: UmatFn,
    lock: Mutex<()>,
    /// Of the source; `None` for a compiled library.
    fixed_form: Option<bool>,
    parallel: bool,
    refused: AtomicUsize,
    /// The same subroutine on the GPU, until it gives other results.
    nvidia: Mutex<Option<Nvidia>>,
    on_nvidia: AtomicUsize,
    nvidia_batches: AtomicUsize,
    nvidia_nanoseconds: AtomicU64,
    nvidia_failed: OnceLock<String>,
    // dropped in this order: a library must be closed before its file is deleted
    _library: libloading::Library,
    _folder: Option<Folder>,
}

impl std::fmt::Debug for UserLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UserLibrary({})", self.path.display())
    }
}

fn err<T>(m: impl std::fmt::Display) -> Result<T> {
    Err(Error::Input(format!("user subroutine: {m}")))
}

/// A temporary folder, deleted at the end.
pub(super) struct Folder {
    pub path: PathBuf,
    /// Do not delete it.
    pub keep: bool,
}

impl Folder {
    pub fn new() -> Result<Self> {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |t| t.as_nanos());
        let (id, n) = (std::process::id(), COUNT.fetch_add(1, Relaxed));
        let path = std::env::temp_dir().join(format!("prisma-umat-{id}-{time:x}-{n}"));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700); // code is loaded from it
        match builder.create(&path) {
            Ok(()) => Ok(Self { path, keep: false }),
            Err(e) => err(format!("cannot create {}: {e}", path.display())),
        }
    }
    pub fn write(&self, name: &str, text: &str) -> Result<()> {
        let path = self.path.join(name);
        std::fs::write(&path, text)
            .or_else(|e| err(format!("cannot write {}: {e}", path.display())))
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

/// Run a compiler or `ar`; what it prints becomes the error.
fn run(command: &mut Command, what: &str) -> Result<()> {
    let program = command.get_program().to_string_lossy().into_owned();
    match command.output() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => err(format!(
            "'{program}' was not found. Install gfortran, name another compiler in the \
             environment variable FC, or give a compiled library (.so, .dylib, .dll)"
        )),
        Err(e) => err(format!("cannot run '{program}': {e}")),
        Ok(o) if !o.status.success() => err(format!(
            "'{program}' cannot {what}:\n{}{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr).trim_end()
        )),
        Ok(_) => Ok(()),
    }
}

/// `gfortran`, or the compiler in the environment variable `FC`.
pub(super) fn compiler() -> OsString {
    let fc = std::env::var_os("FC").filter(|s| !s.is_empty());
    fc.unwrap_or_else(|| "gfortran".into())
}

/// Compile a Fortran file into a shared library in `folder`.
fn compile(source: &Path, fixed_form: bool, folder: &Folder) -> Result<PathBuf> {
    let fc = compiler();
    let dir = &folder.path;
    // the name depends on the writer of the UMAT, and file names can be case-sensitive
    folder.write("ABA_PARAM.INC", ABA_PARAM)?;
    folder.write("aba_param.inc", ABA_PARAM)?;
    let mut objects = Vec::new();
    for (name, text) in UTILITIES {
        folder.write(&format!("{name}.f90"), text)?;
        objects.push(format!("{name}.o"));
    }
    let common: [OsString; 4] = [
        "-O2".into(),
        "-fPIC".into(),
        "-frecursive".into(),
        "-std=legacy".into(),
    ];
    run(
        Command::new(&fc)
            .current_dir(dir)
            .args(&common)
            .arg("-c")
            .args(UTILITIES.map(|(name, _)| format!("{name}.f90"))),
        "compile the utility routines",
    )?;
    let archive = "libprisma_umat.a";
    run(
        Command::new("ar")
            .current_dir(dir)
            .args(["rcs", archive])
            .args(&objects),
        "collect the utility routines",
    )?;
    let library = dir.join(format!("umat.{}", std::env::consts::DLL_EXTENSION));
    let mut include = OsString::from("-I");
    include.push(dir);
    // module files of the source go to the folder, not to the current one
    let mut modules = OsString::from("-J");
    modules.push(dir);
    let form: &[&str] = match fixed_form {
        // like Abaqus, which compiles with -extend_source
        true => &["-ffixed-form", "-ffixed-line-length-132"],
        false => &["-ffree-form", "-ffree-line-length-none"],
    };
    run(
        Command::new(&fc)
            .args(&common)
            .args(["-shared", "-cpp"])
            .args(form)
            .args([include, modules])
            .arg("-o")
            .arg(&library)
            .arg(source)
            .arg(dir.join(archive))
            // a missing routine is an error now, not when it is called
            .args(cfg!(target_os = "linux").then_some("-Wl,-z,defs")),
        &format!("compile {}", source.display()),
    )?;
    Ok(library)
}

/// # Safety
/// As for [`libloading::Library::new`].
pub(super) unsafe fn load(
    file: &Path,
) -> std::result::Result<libloading::Library, libloading::Error> {
    #[cfg(unix)]
    {
        use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
        // a missing routine is an error now, not when it is called
        unsafe { Library::open(Some(file), RTLD_NOW | RTLD_LOCAL) }.map(Into::into)
    }
    #[cfg(not(unix))]
    unsafe {
        libloading::Library::new(file)
    }
}

impl UserLibrary {
    /// Load a UMAT. A Fortran file is compiled first, with `gfortran` or the compiler in the
    /// environment variable `FC`, which must take the same options: `.f`, `.for` and `.ftn`
    /// in fixed form with lines of up to 132 characters, `.f90`, `.f95`, `.f03` and `.f08` in
    /// free form. Anything that ends in `.so`, `.dylib` or `.dll` is loaded as it is.
    ///
    /// The subroutine runs inside this program and can do all that the program can, so load
    /// only files that you trust.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        // a bare name would be searched for in the folders of the system
        let full = match path.canonicalize() {
            Ok(p) if p.is_file() => p,
            Ok(p) => return err(format!("{} is not a file", p.display())),
            Err(e) => return err(format!("cannot read {}: {e}", path.display())),
        };
        let extension = (path.extension().unwrap_or_default())
            .to_string_lossy()
            .to_ascii_lowercase();
        let (file, folder, fixed_form) = match extension.as_str() {
            "so" | "dylib" | "dll" => (full, None, None),
            "f" | "for" | "ftn" | "f90" | "f95" | "f03" | "f08" => {
                let fixed = matches!(extension.as_str(), "f" | "for" | "ftn");
                let folder = Folder::new()?;
                (compile(&full, fixed, &folder)?, Some(folder), Some(fixed))
            }
            _ => {
                return err(format!(
                    "{}: unknown ending, use a Fortran file (.f, .for, .f90) or a compiled \
                     library (.so, .dylib, .dll)",
                    path.display()
                ));
            }
        };
        let in_file = |e: libloading::Error| {
            Error::Input(format!("user subroutine: {}: {e}", path.display()))
        };
        // SAFETY: loading runs the initialisation of the library, which the caller trusts.
        let library = unsafe { load(&file) }.map_err(in_file)?;
        // gfortran and ifx on Linux and macOS, ifx on Windows
        let names: [&[u8]; 3] = [b"umat_\0", b"UMAT\0", b"umat\0"];
        // SAFETY: a symbol of this name is taken to be the documented interface.
        let umat =
            (names.iter()).find_map(|n| unsafe { library.get::<UmatFn>(n) }.ok().map(|s| *s));
        let Some(umat) = umat else {
            return err(format!("{} has no SUBROUTINE UMAT", path.display()));
        };
        Ok(Self {
            path: path.to_path_buf(),
            umat,
            lock: Mutex::new(()),
            fixed_form,
            parallel: false,
            refused: AtomicUsize::new(0),
            nvidia: Mutex::new(None),
            on_nvidia: AtomicUsize::new(0),
            nvidia_batches: AtomicUsize::new(0),
            nvidia_nanoseconds: AtomicU64::new(0),
            nvidia_failed: OnceLock::new(),
            _library: library,
            _folder: folder,
        })
    }
    /// Allow calls from several threads at the same time. The subroutine must not have `SAVE`
    /// variables, or variables in `COMMON` that change. Local arrays are safe if this crate
    /// has compiled the file.
    pub fn parallel(mut self) -> Self {
        self.parallel = true;
        self
    }
    pub fn is_parallel(&self) -> bool {
        self.parallel
    }
    /// Run the subroutine on an NVIDIA GPU, for an assembly on the GPU, if all of this holds:
    ///
    /// * there is an `nvfortran`, or the environment variable `NVFORTRAN` names one,
    /// * a small test program made with it computes on a GPU,
    /// * the subroutine was given as Fortran. It has no `COMMON`, `SAVE` or `DATA`, and no input
    ///   or output, since the points are evaluated at the same time,
    /// * it compiles for the GPU,
    /// * it runs there with the constants of these materials, in a process of its own.
    ///
    /// `dim` is that of the model. `verbose` prints every step and what the compiler says, and
    /// keeps the files that were made.
    ///
    /// Otherwise the error is the reason, and the subroutine stays on the CPU. Also later a few
    /// points of every call are compared with the CPU, which takes over if they differ, see
    /// [`nvidia_failure`](Self::nvidia_failure). The GPU is the first one, or that in the
    /// variable `ACC_DEVICE_NUM` of OpenACC.
    pub fn use_nvidia(
        &self,
        dim: usize,
        materials: &[(&str, &UserMaterial)],
        verbose: bool,
    ) -> std::result::Result<(), String> {
        let fixed = match self.fixed_form {
            Some(fixed) => fixed,
            None => return Err("a compiled library has no source for the GPU".into()),
        };
        let source = self.path.canonicalize().map_err(|e| e.to_string())?;
        *self.nvidia() = Some(Nvidia::new(&source, fixed, dim, materials, verbose)?);
        Ok(())
    }
    fn nvidia(&self) -> std::sync::MutexGuard<'_, Option<Nvidia>> {
        self.nvidia.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Whether calls for many points run on the NVIDIA GPU.
    pub fn is_on_nvidia(&self) -> bool {
        self.nvidia().is_some()
    }
    /// Calls that ran there.
    pub fn nvidia_calls(&self) -> usize {
        self.on_nvidia.load(Relaxed)
    }
    /// Seconds spent in them, with the transfer, and how often they were started.
    pub fn nvidia_time(&self) -> (f64, usize) {
        let nanoseconds = self.nvidia_nanoseconds.load(Relaxed);
        (nanoseconds as f64 * 1e-9, self.nvidia_batches.load(Relaxed))
    }
    /// Why the CPU has taken over during the analysis.
    pub fn nvidia_failure(&self) -> Option<&str> {
        self.nvidia_failed.get().map(String::as_str)
    }

    /// Call the subroutine for many points of a material, on the NVIDIA GPU if it is used.
    /// Returns for each what [`call`](Self::call) does.
    pub(super) fn call_all(&self, calls: &mut [&mut Call]) -> Vec<bool> {
        if calls.is_empty() {
            return Vec::new();
        }
        let mut nvidia = self.nvidia();
        if let Some(gpu) = nvidia.as_ref() {
            let n = calls.len();
            let count = n.min(COMPARED);
            let mut compared: Vec<(usize, Call)> = (0..count)
                .map(|i| i * n / count)
                .map(|i| (i, calls[i].clone()))
                .collect();
            let start: Vec<Call> = calls.iter().map(|c| (**c).clone()).collect();
            let clock = std::time::Instant::now();
            let result = gpu.call(calls);
            let nanoseconds = clock.elapsed().as_nanos() as u64;
            self.nvidia_nanoseconds.fetch_add(nanoseconds, Relaxed);
            self.nvidia_batches.fetch_add(1, Relaxed);
            if let Some(accepted) = result {
                let refused = self.refused();
                let different = compared.iter_mut().find_map(|(i, c)| {
                    let same = self.call(c) == accepted[*i];
                    match same {
                        true => calls[*i].difference(c),
                        false => Some("PNEWDT".to_string()),
                    }
                });
                self.refused.store(refused, Relaxed); // counted below
                match different {
                    None => {
                        let refused = accepted.iter().filter(|a| !**a).count();
                        self.refused.fetch_add(refused, Relaxed);
                        self.on_nvidia.fetch_add(n, Relaxed);
                        return accepted;
                    }
                    Some(d) => {
                        let m = format!("the GPU gives other results than the CPU: {d}");
                        let _ = self.nvidia_failed.set(m);
                        *nvidia = None;
                    }
                }
            }
            // also if it wants to end the program: here it prints why
            calls.iter_mut().zip(start).for_each(|(c, s)| **c = s);
        }
        drop(nvidia);
        match self.parallel {
            true => calls.par_iter_mut().map(|c| self.call(c)).collect(),
            false => calls.iter_mut().map(|c| self.call(c)).collect(),
        }
    }

    /// The file given to [`open`](Self::open).
    pub fn path(&self) -> &Path {
        &self.path
    }
    /// How often the UMAT has asked for a smaller increment, with `PNEWDT < 1`.
    pub fn refused(&self) -> usize {
        self.refused.load(Relaxed)
    }

    /// Call the subroutine. `false` if it asks for a smaller increment.
    pub(super) fn call(&self, c: &mut Call) -> bool {
        let mut name = pad_name(c.name);
        let (mut ndi, mut nshr) = (3, c.nshr as c_int);
        let mut ntens = ndi + nshr;
        // Never of length zero. All are mutable, since a Fortran routine may write to any of
        // its arguments.
        let mut none = [0.0; 1];
        let (mut nstatv, mut nprops) = (c.statev.len() as c_int, c.props.len() as c_int);
        let statev = match c.statev.is_empty() {
            true => &mut none[..],
            false => &mut c.statev[..],
        };
        let mut props = c.props.to_vec();
        props.resize(props.len().max(1), 0.0);
        let [mut drot, mut dfgrd0, mut dfgrd1] = c.deformation;
        let [mut sse, mut spd, mut scd] = c.energies;
        let (mut rpl, mut drpldt, mut pnewdt) = (0.0, 0.0, 1.0);
        let (mut ddsddt, mut drplde) = ([0.0; 6], [0.0; 6]);
        let (mut temp, mut dtemp, mut predef, mut dpred) = (0.0, 0.0, [0.0; 1], [0.0; 1]);
        let (mut noel, mut npt) = (c.element as c_int, c.point as c_int);
        let (mut layer, mut kspt, mut kinc) = (1, 1, c.increment as c_int);
        // number, static, NLGEOM, no perturbation
        let mut jstep = [c.step as c_int, 1, c.finite as c_int, 0];
        let guard = (!self.parallel).then(|| self.lock.lock().unwrap_or_else(|e| e.into_inner()));
        // SAFETY: the arguments are those of the interface of UMAT, with the lengths it gives
        // for `ntens`, `nstatv` and `nprops`, and live until it returns.
        unsafe {
            (self.umat)(
                c.stress.as_mut_ptr(),
                statev.as_mut_ptr(),
                c.ddsdde.as_mut_ptr(),
                &mut sse,
                &mut spd,
                &mut scd,
                &mut rpl,
                ddsddt.as_mut_ptr(),
                drplde.as_mut_ptr(),
                &mut drpldt,
                c.strain.as_mut_ptr(),
                c.dstrain.as_mut_ptr(),
                c.time.as_mut_ptr(),
                &mut c.dtime,
                &mut temp,
                &mut dtemp,
                predef.as_mut_ptr(),
                dpred.as_mut_ptr(),
                name.as_mut_ptr().cast(),
                &mut ndi,
                &mut nshr,
                &mut ntens,
                &mut nstatv,
                props.as_mut_ptr(),
                &mut nprops,
                c.coords.as_mut_ptr(),
                drot.as_flattened_mut().as_mut_ptr(),
                &mut pnewdt,
                &mut c.length,
                dfgrd0.as_flattened_mut().as_mut_ptr(),
                dfgrd1.as_flattened_mut().as_mut_ptr(),
                &mut noel,
                &mut npt,
                &mut layer,
                &mut kspt,
                jstep.as_mut_ptr(),
                &mut kinc,
                NAME,
            );
        }
        drop(guard);
        c.energies = [sse, spd, scd];
        if pnewdt < 1.0 {
            self.refused.fetch_add(1, Relaxed);
        }
        pnewdt >= 1.0
    }
}
