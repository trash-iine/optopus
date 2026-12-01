//! Binary entry point. `optopus <config_file>` reads a TOML benchmark config
//! file and runs the specified heuristics on the specified instances, writing
//! results to a timestamped TOML file. `optopus generate <spec_file>` writes
//! instance files from a generation spec instead.

use std::process::ExitCode;

use optopus::benchmark::{Benchmark, BenchmarkConfig, GenerateConfig};
use optopus::error::OptError;

const USAGE: &str = "\
Usage: optopus <config_file>
       optopus generate <spec_file>

Runs the benchmark described by the TOML config file and writes the
results to result/<config_name>_<timestamp>.toml.

With `generate`, writes the instance files described by the TOML spec
file, and a manifest.toml beside them, to the spec's out_dir.

Options:
  -h, --help     Show this help
  -V, --version  Show version

Log verbosity is controlled by RUST_LOG (default: info).";

enum CliAction {
    Run(String),
    Generate(String),
    PrintHelp,
    PrintVersion,
}

fn parse_args() -> Result<CliAction, OptError> {
    match std::env::args().nth(1).as_deref() {
        Some("-h") | Some("--help") => Ok(CliAction::PrintHelp),
        Some("-V") | Some("--version") => Ok(CliAction::PrintVersion),
        Some("generate") => match std::env::args().nth(2).as_deref() {
            Some("-h") | Some("--help") => Ok(CliAction::PrintHelp),
            Some(spec) => Ok(CliAction::Generate(spec.to_string())),
            None => Err(OptError::Config(USAGE.to_string())),
        },
        Some(path) => Ok(CliAction::Run(path.to_string())),
        None => Err(OptError::Config(USAGE.to_string())),
    }
}

fn run() -> Result<(), OptError> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let config_file = match parse_args()? {
        CliAction::Run(path) => path,
        CliAction::Generate(spec) => return generate(&spec),
        CliAction::PrintHelp => {
            println!("{USAGE}");
            return Ok(());
        }
        CliAction::PrintVersion => {
            println!("optopus {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
    };

    let config_str = read(&config_file, "config file")?;

    let config: BenchmarkConfig = toml::from_str(&config_str)?;

    let report = Benchmark::run_from_config(config, &config_file)?;

    let output_file = report.write_to_dir("result")?;

    tracing::info!("Results written to {}", output_file.display());
    Ok(())
}

fn read(path: &str, what: &str) -> Result<String, OptError> {
    std::fs::read_to_string(path)
        .map_err(|e| OptError::Config(format!("failed to read {what} '{path}': {e}")))
}

fn generate(spec_file: &str) -> Result<(), OptError> {
    let spec: GenerateConfig = toml::from_str(&read(spec_file, "spec file")?)?;
    let files = spec.generate()?;
    tracing::info!(
        "Wrote {} instances and manifest.toml to {}",
        files.len(),
        spec.out_dir
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}
