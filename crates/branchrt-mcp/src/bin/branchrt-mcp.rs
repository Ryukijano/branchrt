//! Zero-dependency stdio MCP JSON-RPC 2.0 server and CLI binary for BranchRT.
//!
//! Backs the 10-tool [`branchrt_mcp::ExecutionService`] contract with
//! [`SchedulerExecutionService`] over [`MockAdapter`] in-process.

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use branchrt_core::{DeviceArch, MemoryLedgerConfig};
use branchrt_mcp::{
    dispatch_envelope, handle_jsonrpc_line, tool_catalog_json, ApiError, SchedulerExecutionService,
    TransportEnvelope,
};
use branchrt_sched::mock::MockAdapter;
use serde_json::Value;

/// Default VRAM budget (1 GiB) for the in-process reference backend.
const DEFAULT_BUDGET_BYTES: u64 = 1024 * 1024 * 1024;
/// Default fixed weight/state reservation for [`MockAdapter`].
const DEFAULT_MOCK_FIXED_BYTES: u64 = 1024;
/// Default per-candidate delta reservation for [`MockAdapter`].
const DEFAULT_MOCK_CANDIDATE_BYTES: u64 = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Command {
    Help,
    Stdio,
    ListTools,
    Call { tool: String, payload_json: String },
}

#[derive(Debug, Clone)]
struct CliConfig {
    budget_bytes: u64,
    trace_root: PathBuf,
    arch: DeviceArch,
    command: Command,
}

fn default_trace_root() -> PathBuf {
    env::temp_dir().join("branchrt-mcp-traces")
}

fn parse_arch(raw: &str) -> Result<DeviceArch, String> {
    match raw.to_ascii_lowercase().as_str() {
        "gb10" | "gb10_sm121" | "sm_121" => Ok(DeviceArch::Gb10Sm121),
        "l40s" | "l40s_sm89" | "sm_89" => Ok(DeviceArch::L40sSm89),
        "h200" | "h200_sm90" | "sm_90" => Ok(DeviceArch::H200Sm90),
        "gh200" | "gh200_sm90" => Ok(DeviceArch::Gh200Sm90),
        _ => Err(format!(
            "unknown --arch {raw:?}; expected one of: gb10_sm121, l40s_sm89, h200_sm90, gh200_sm90"
        )),
    }
}

fn print_help() {
    println!(
        "\
branchrt-mcp {} - BranchRT stdio MCP JSON-RPC 2.0 server and CLI

USAGE:
  branchrt-mcp [FLAGS] [SUBCOMMAND]

SUBCOMMANDS:
  stdio                         Run line-delimited JSON-RPC 2.0 MCP server on stdin/stdout (default)
  list-tools                    Print the 10-tool MCP catalog as JSON
  call <tool> [json_payload]    Dispatch one tool call (default payload: '{{}}')
  help                          Show this help message

FLAGS:
  --budget-bytes <BYTES>        Memory ledger budget ceiling in bytes (default: {DEFAULT_BUDGET_BYTES})
  --trace-root <PATH>           Root directory for trace exports (default: <temp>/branchrt-mcp-traces)
  --arch <ARCH>                 Target device arch: gb10_sm121 | l40s_sm89 | h200_sm90 | gh200_sm90 (default: h200_sm90)
  -h, --help                    Show this help message",
        env!("CARGO_PKG_VERSION")
    );
}

fn take_flag_value(
    flag: &str,
    inline: Option<&str>,
    args: &mut impl Iterator<Item = String>,
) -> Result<String, String> {
    if let Some(val) = inline {
        return Ok(val.to_string());
    }
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_args<I>(args: I) -> Result<CliConfig, String>
where
    I: IntoIterator<Item = String>,
{
    let mut budget_bytes = DEFAULT_BUDGET_BYTES;
    let mut trace_root = default_trace_root();
    let mut arch = DeviceArch::H200Sm90;
    let mut positionals: Vec<String> = Vec::new();

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(CliConfig {
                budget_bytes,
                trace_root,
                arch,
                command: Command::Help,
            });
        }
        if let Some(val) = arg.strip_prefix("--budget-bytes=") {
            budget_bytes = val
                .parse::<u64>()
                .map_err(|err| format!("invalid --budget-bytes {val:?}: {err}"))?;
            continue;
        }
        if arg == "--budget-bytes" {
            let val = take_flag_value("--budget-bytes", None, &mut iter)?;
            budget_bytes = val
                .parse::<u64>()
                .map_err(|err| format!("invalid --budget-bytes {val:?}: {err}"))?;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--trace-root=") {
            trace_root = PathBuf::from(take_flag_value("--trace-root", Some(val), &mut iter)?);
            continue;
        }
        if arg == "--trace-root" {
            trace_root = PathBuf::from(take_flag_value("--trace-root", None, &mut iter)?);
            continue;
        }
        if let Some(val) = arg.strip_prefix("--arch=") {
            arch = parse_arch(&take_flag_value("--arch", Some(val), &mut iter)?)?;
            continue;
        }
        if arg == "--arch" {
            let val = take_flag_value("--arch", None, &mut iter)?;
            arch = parse_arch(&val)?;
            continue;
        }
        if arg.starts_with('-') && positionals.is_empty() {
            return Err(format!("unknown flag {arg:?}; pass --help for usage"));
        }
        positionals.push(arg);
    }

    let command = match positionals.first().map(String::as_str) {
        None | Some("stdio") => {
            if positionals.len() > 1 {
                return Err("unexpected extra arguments for 'stdio'".to_string());
            }
            Command::Stdio
        }
        Some("help") => Command::Help,
        Some("list-tools") => {
            if positionals.len() > 1 {
                return Err("unexpected extra arguments for 'list-tools'".to_string());
            }
            Command::ListTools
        }
        Some("call") => {
            let Some(tool) = positionals.get(1).cloned() else {
                return Err("missing <tool> argument for 'call'".to_string());
            };
            if positionals.len() > 3 {
                return Err("too many arguments for 'call <tool> [json_payload]'".to_string());
            }
            let payload_json = positionals
                .get(2)
                .cloned()
                .unwrap_or_else(|| "{}".to_string());
            Command::Call { tool, payload_json }
        }
        Some(other) => {
            return Err(format!(
                "unknown subcommand {other:?}; pass --help for usage"
            ));
        }
    };

    Ok(CliConfig {
        budget_bytes,
        trace_root,
        arch,
        command,
    })
}

fn run_stdio(service: &SchedulerExecutionService<MockAdapter>) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line_res in stdin.lock().lines() {
        let line = line_res?;
        if let Some(resp) = handle_jsonrpc_line(service, &line) {
            writeln!(out, "{resp}")?;
            out.flush()?;
        }
    }
    Ok(())
}

fn run_call(
    service: &SchedulerExecutionService<MockAdapter>,
    tool: &str,
    payload_json: &str,
) -> ExitCode {
    let payload: Value = match serde_json::from_str(payload_json) {
        Ok(val) => val,
        Err(err) => {
            let api_err = ApiError::invalid_input(format!("invalid JSON payload: {err}"));
            eprintln!(
                "{}",
                serde_json::to_string_pretty(&api_err).unwrap_or_else(|_| "{}".to_string())
            );
            return ExitCode::from(1);
        }
    };

    let result =
        TransportEnvelope::new(tool, payload).and_then(|env| dispatch_envelope(service, env));

    match result {
        Ok(val) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&val).unwrap_or_else(|_| "{}".to_string())
            );
            ExitCode::SUCCESS
        }
        Err(api_err) => {
            eprintln!(
                "{}",
                serde_json::to_string_pretty(&api_err).unwrap_or_else(|_| "{}".to_string())
            );
            ExitCode::from(1)
        }
    }
}

fn main() -> ExitCode {
    let cfg = match parse_args(env::args().skip(1)) {
        Ok(cfg) => cfg,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    if cfg.command == Command::Help {
        print_help();
        return ExitCode::SUCCESS;
    }

    if cfg.command == Command::ListTools {
        println!(
            "{}",
            serde_json::to_string_pretty(&tool_catalog_json()).unwrap_or_else(|_| "[]".to_string())
        );
        return ExitCode::SUCCESS;
    }

    let ledger = match MemoryLedgerConfig::new(cfg.arch, cfg.budget_bytes, 0, None) {
        Ok(ledger) => ledger,
        Err(err) => {
            eprintln!("error: invalid ledger configuration: {err}");
            return ExitCode::from(2);
        }
    };
    let adapter = MockAdapter::new(DEFAULT_MOCK_FIXED_BYTES, DEFAULT_MOCK_CANDIDATE_BYTES);
    let service = SchedulerExecutionService::new_synchronous(adapter, ledger, cfg.trace_root);

    match cfg.command {
        Command::Stdio => {
            if let Err(err) = run_stdio(&service) {
                eprintln!("stdio error: {err}");
                return ExitCode::from(1);
            }
            ExitCode::SUCCESS
        }
        Command::Call { tool, payload_json } => run_call(&service, &tool, &payload_json),
        Command::Help | Command::ListTools => ExitCode::SUCCESS,
    }
}
