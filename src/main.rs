fn main() {
    if let Err(err) = starlinkpnt::cli::run() {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}
