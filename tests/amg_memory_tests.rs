//! Host memory of the AMG setup, measured on the heap. The only test of this file, because
//! the allocator counts for the whole process.
use prisma::amg::matrix_free::{Batch, FinestLevel};
use prisma::amg::{Amg, AmgOptions};
use prisma::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;
static HELD: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        PEAK.fetch_max(HELD.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        HELD.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn setup_needs_less_memory_than_the_matrix() {
    let (coords, conn) = mesh_gen::box_hex8(60, 15, 15, 4.0, 1.0, 1.0);
    let mut data = GlobalData::new(3, 3, coords).unwrap();
    data.add_block("beam", 8, &conn, &["h8_elastic"]).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(elements::ElasticityPlugin).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(210e9);
    data.field_mut("poisson_ratio").unwrap().fill(0.3);
    let (mut k, mut rhs) = cpu::assemble(&mut data, &plugins).unwrap();
    let bc: Vec<(usize, f64)> = (0..data.num_nodes())
        .filter(|&n| data.coords().get(n, 0) < 1e-12)
        .flat_map(|n| (0..3).map(move |c| (3 * n + c, 0.0)))
        .collect();
    solver::apply_dirichlet(&mut k, &mut rhs, &bc);

    let kernel = plugins.kernel(&data.blocks[0].kernels[0]).unwrap();
    // the scratch arrays grow with the number of threads
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build();
    pool.unwrap().install(|| {
        let before = HELD.load(Relaxed);
        PEAK.store(before, Relaxed);
        let amg = Amg::for_model(&k, &data, &AmgOptions::default()).unwrap();
        let kept = HELD.load(Relaxed) - before;
        let peak = PEAK.load(Relaxed) - before;
        let matrix = k.memory_bytes();
        eprintln!("K {matrix} B, hierarchy {kept} B, peak of the setup {peak} B");
        assert!(kept < matrix * 6 / 10);
        assert!(peak < matrix);
        let reported = amg.memory_bytes();
        assert!(kept.abs_diff(reported) < kept / 50, "{kept} {reported}");
        drop(amg);

        // without the matrix, which only serves for the products here
        let mut fixed = vec![false; data.num_dofs()];
        bc.iter().for_each(|b| fixed[b.0] = true);
        let mut elements = |f: &mut dyn FnMut(Batch)| {
            for first in (0..data.num_elements()).step_by(200) {
                let elems = first..(first + 200).min(data.num_elements());
                let mut matrices = Vec::with_capacity(elems.len() * 24 * 24);
                for e in elems.clone() {
                    let mut out = ElementOutput::default();
                    kernel.cpu().unwrap().compute(&data, e, &mut out);
                    matrices.extend(out.ke);
                }
                let matrices = &matrices;
                f(Batch { elems, matrices });
            }
            Ok(())
        };
        let mut product = |x: &[f64], y: &mut [f64]| {
            k.spmv(x, y);
            bc.iter().for_each(|b| y[b.0] = x[b.0]);
            Ok(())
        };
        let options = AmgOptions::default();
        let before = HELD.load(Relaxed);
        PEAK.store(before, Relaxed);
        let (finest, next) =
            FinestLevel::new(&data, &fixed, &options, &mut elements, &mut product).unwrap();
        let amg = Amg::owning(next.matrix, &next.blocks, &next.nullspace, &options).unwrap();
        drop((next.blocks, next.nullspace));
        let kept = HELD.load(Relaxed) - before;
        let peak = PEAK.load(Relaxed) - before;
        let reported = finest.setup_bytes;
        eprintln!("without K: hierarchy {kept} B, peak {peak} B, reported {reported} B");
        assert!(kept < matrix * 2 / 10);
        assert!(peak < matrix * 5 / 10);
        assert!(peak.abs_diff(reported) < peak / 10);
        let reported = finest.memory_bytes() + amg.memory_bytes();
        assert!(kept.abs_diff(reported) < kept / 20, "{kept} {reported}");
    });
}
