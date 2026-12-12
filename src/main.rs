fn main() {
    if let Err(err) = leosop::cli::run() {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}
