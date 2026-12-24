//! `--shape` option of the cantilever examples.

use prisma::elements::{Hex8, Hex8Plugin, Shape, Solid, SolidPlugin};
use prisma::*;

/// Element chosen on the command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Element {
    /// `None` is [`Hex8`], which has its own implementation.
    pub shape: Option<Shape>,
    pub reduced: bool,
}

impl Element {
    /// The value of `--shape`, `hex8` if it is not given.
    pub fn from_args() -> Result<Self> {
        let mut args = std::env::args().skip_while(|a| a != "--shape");
        if args.next().is_none() {
            return Ok(Self {
                shape: None,
                reduced: false,
            });
        }
        let value = args.next().unwrap_or_default().to_lowercase();
        (Self::all().into_iter())
            .find(|e| e.name() == value)
            .ok_or_else(|| {
                let names = Self::all().map(|e| e.name()).join(", ");
                Error::Input(format!("--shape needs one of {names}; got '{value}'"))
            })
    }
    fn all() -> [Self; 14] {
        use Shape::*;
        [
            (None, false),
            (None, true),
            (Some(H20), false),
            (Some(H20), true),
            (Some(H27), false),
            (Some(H27), true),
            (Some(T4), false),
            (Some(T10), false),
            (Some(T10), true),
            (Some(Q4), false),
            (Some(Q8), false),
            (Some(Q8), true),
            (Some(Q9), false),
            (Some(Q9), true),
        ]
        .map(|(shape, reduced)| Self { shape, reduced })
    }
    /// `h20`, `h20r`, ...: the start of the kernel name.
    pub fn name(self) -> String {
        let r = if self.reduced { "r" } else { "" };
        format!("{}{r}", self.shape.map_or("hex8", |s| s.name()))
    }
    pub fn dim(self) -> usize {
        self.shape.map_or(3, |s| s.dim())
    }
    pub fn num_nodes(self) -> usize {
        self.shape.map_or(8, |s| s.num_nodes())
    }

    /// Cells along the length, width and height from the command line, or
    /// `default`, halved for quadratic elements so that the nodes are as dense.
    pub fn cells(self, default: [usize; 3]) -> [usize; 3] {
        let args: Vec<usize> = (std::env::args().skip(1))
            .filter_map(|a| a.parse().ok())
            .collect();
        let quadratic = self.shape.is_some_and(|s| s.num_nodes() > 4);
        match args[..] {
            [nx, ny, nz] => [nx, ny, nz],
            _ if quadratic => default.map(|n| n / 2),
            _ => default,
        }
    }
    /// Beam along x of the given length, width and height; the last coordinate
    /// is the height. In 2-D the width is the thickness, not part of the mesh.
    pub fn mesh(self, n: [usize; 3], [l, b, h]: [f64; 3]) -> (Vec<f64>, Vec<u32>) {
        match self.shape {
            None => mesh_gen::box_hex8(n[0], n[1], n[2], l, b, h),
            Some(s) if s.dim() == 2 => mesh_gen::box_mesh(s, [n[0], n[2], 0], [l, h, 0.0]),
            Some(s) => mesh_gen::box_mesh(s, n, [l, b, h]),
        }
    }
    /// Young's modulus that bends the beam: a 2-D model is in plane strain.
    pub fn beam_modulus(self, young: f64, poisson: f64) -> f64 {
        match self.dim() {
            2 => young / (1.0 - poisson * poisson),
            _ => young,
        }
    }

    /// Add the element's plugin, made by the function for its kind; returns the
    /// kernel name.
    pub fn add_to(
        self,
        plugins: &mut PluginManager,
        hex8: impl FnOnce() -> Result<Hex8>,
        solid: impl FnOnce(Shape) -> Result<Solid>,
    ) -> Result<String> {
        fn add(plugins: &mut PluginManager, p: impl Plugin + 'static) -> Result<String> {
            let name = p.name().to_string();
            plugins.add(p)?;
            Ok(name)
        }
        match (self.shape, self.reduced) {
            (None, false) => add(plugins, Hex8Plugin::from(hex8()?)),
            (None, true) => add(plugins, Hex8Plugin::from(hex8()?.reduced())),
            (Some(s), false) => add(plugins, SolidPlugin::from(solid(s)?)),
            (Some(s), true) => add(plugins, SolidPlugin::from(solid(s)?.reduced()?)),
        }
    }
}
