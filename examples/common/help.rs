//! Handle help before parsing simulation options or initializing a device.

pub fn requested(description: &str, options: &str) -> bool {
    if !std::env::args_os()
        .skip(1)
        .any(|a| a == "--help" || a == "-h")
    {
        return false;
    }
    println!(
        "{description}\n\nUsage: {} [OPTIONS]\n\nOptions:",
        env!("CARGO_CRATE_NAME")
    );
    for line in options.lines() {
        println!("  {}", line.trim());
    }
    println!("  -h, --help    Print this help and exit");
    true
}
