//! Host memory of the AMG setup, measured on the heap. The only test of this file, because
//! the allocator counts for the whole process.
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
    });
}
