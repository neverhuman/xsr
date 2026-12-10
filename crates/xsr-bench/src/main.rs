//! `xsr-bench` command line.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use serde_json::{json, Value};

use xsr_bench::host;
use xsr_bench::probe::{self, ProbeClient};
use xsr_bench::prompts::{self, Bucket, Prompt, PromptSet};
use xsr_bench::receipt;
use xsr_bench::reject::Rules;
use xsr_bench::runner::AdapterSpec;
use xsr_bench::session::{self, SessionConfig};
use xsr_bench::stats;
use xsr_bench::synthetic;

const USAGE: &str = "\
xsr-bench — measured speed and energy for TTS engines (protocol xsr.speed_energy_protocol/v1)

  xsr-bench doctor [--cpu N] [--window-s 2] [--turbostat]
      Host report: CPU, topology of the candidate core, governor, load, which energy sources
      work.  --turbostat also cross-checks per-core watts against `sudo -n turbostat`.
  xsr-bench probe --cpus A,B [--period-ms 2000] [--powercap]
      The privileged reader (run as root).  Read-only; prints JSON lines; `s <tag>` / `q` on stdin.
  xsr-bench calibrate [--runs 10] [--active-s 5] [--baseline-s 2] [--cpu N] [--out DIR]
      Fixed busy-loop work on a quiet core; reports idle-subtracted core energy per run.
  xsr-bench prompts build|check [--dev FILE] [--sweep FILE] [--out FILE]
      Build or verify the frozen speed prompt set.
  xsr-bench run --engine ID --prompts FILE --out DIR [options] -- ADAPTER ARGV...
      --buckets S,M,L   --trials 60   --min-blocks 10   --warmups 3   --block-s 2
      --baseline-s 1    --cold 5      --seed 1234       --cpu N       --no-energy
      --no-canary       --load-json '{...}'             --env K=V (repeatable)
      --max-moves 30    --move-busy 0.25   (the adapter moves to a fresh core when another
                         tenant's task settles on its core or SMT sibling; never with --cpu)
  xsr-bench adapter-busy --work-iters N | --work-ms MS      (built-in synthetic adapter)
  xsr-bench canary --iters N | --calibrate-ms MS
";

struct Args(Vec<String>);

impl Args {
    fn opt(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .position(|a| a == name)
            .and_then(|i| self.0.get(i + 1))
            .map(String::as_str)
    }

    fn all(&self, name: &str) -> Vec<&str> {
        self.0
            .windows(2)
            .filter(|w| w[0] == name)
            .map(|w| w[1].as_str())
            .collect()
    }

    fn flag(&self, name: &str) -> bool {
        self.0.iter().any(|a| a == name)
    }

    fn num<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        match self.opt(name) {
            Some(v) => v.parse().map_err(|_| format!("bad value for {name}: {v}")),
            None => Ok(default),
        }
    }

    fn maybe<T: std::str::FromStr>(&self, name: &str) -> Result<Option<T>, String> {
        match self.opt(name) {
            Some(v) => v
                .parse()
                .map(Some)
                .map_err(|_| format!("bad value for {name}: {v}")),
            None => Ok(None),
        }
    }
}

fn main() -> ExitCode {
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    // Everything after `--` is the adapter command.
    let adapter_argv = match argv.iter().position(|a| a == "--") {
        Some(i) => {
            let rest = argv.split_off(i + 1);
            argv.pop();
            rest
        }
        None => Vec::new(),
    };
    let Some(cmd) = argv.first().cloned() else {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    };
    let args = Args(argv[1..].to_vec());
    let result = match cmd.as_str() {
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        "doctor" => doctor(&args),
        "probe" => cmd_probe(&args),
        "calibrate" => calibrate(&args),
        "prompts" => cmd_prompts(&args),
        "run" => cmd_run(&args, adapter_argv),
        "adapter-busy" => adapter_busy(&args),
        "canary" => canary(&args),
        other => Err(format!("unknown command '{other}'\n\n{USAGE}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("xsr-bench: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_probe(args: &Args) -> Result<(), String> {
    let cpus = host::parse_cpu_list(args.opt("--cpus").ok_or("probe needs --cpus")?);
    let period = Duration::from_millis(args.num("--period-ms", 2000u64)?.clamp(10, 60_000));
    probe::serve(&cpus, period, args.flag("--powercap")).map_err(|e| format!("probe: {e}"))
}

fn canary(args: &Args) -> Result<(), String> {
    if let Some(ms) = args.maybe::<f64>("--calibrate-ms")? {
        println!("{}", synthetic::calibrate_iters(ms));
    } else {
        let iters: u64 = args.num("--iters", 0)?;
        println!("{}", synthetic::run_canary(iters));
    }
    Ok(())
}

#[cfg(unix)]
fn adapter_busy(args: &Args) -> Result<(), String> {
    use std::os::unix::io::FromRawFd;
    let work = match args.maybe::<f64>("--work-ms")? {
        Some(ms) => synthetic::BusyWork::Millis(ms),
        None => synthetic::BusyWork::Iters(args.num("--work-iters", 100_000_000u64)?),
    };
    // SAFETY: F_GETFD only inspects the descriptor table.
    if unsafe { libc::fcntl(3, libc::F_GETFD) } < 0 {
        return Err("adapter-busy: fd 3 is not open (the harness provides it)".into());
    }
    // SAFETY: fd 3 is open (checked above) and is handed to this process by the harness for
    // PCM output; nothing else in this process owns it.
    let mut pcm = unsafe { std::fs::File::from_raw_fd(3) };
    synthetic::run_busy_adapter(work, &mut pcm).map_err(|e| format!("adapter-busy: {e}"))
}

#[cfg(not(unix))]
fn adapter_busy(_args: &Args) -> Result<(), String> {
    Err("adapter-busy needs a Unix host".into())
}

fn repo_default(rel: &str) -> PathBuf {
    PathBuf::from(rel)
}

fn cmd_prompts(args: &Args) -> Result<(), String> {
    let action = args.0.first().map(String::as_str).unwrap_or("");
    let dev = args.opt("--dev").map_or_else(
        || repo_default("docs/paper/data/prompts/dev_clean100_cased.json"),
        PathBuf::from,
    );
    let sweep = args.opt("--sweep").map_or_else(
        || repo_default("docs/paper/data/prompts/latency_sweep_20.json"),
        PathBuf::from,
    );
    let out = args.opt("--out").map_or_else(
        || repo_default("benchmarks/v6/speed/speed_v1.json"),
        PathBuf::from,
    );
    let read = |p: &Path| std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()));
    let built = prompts::build(&read(&dev)?, &read(&sweep)?)?.to_file_string();
    let sha = prompts::sha256_hex(built.as_bytes());
    let sha_path = out.with_extension("sha256");
    let name = out
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("speed_v1.json");
    match action {
        "build" => {
            if let Some(dir) = out.parent() {
                std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            }
            std::fs::write(&out, &built).map_err(|e| e.to_string())?;
            std::fs::write(&sha_path, format!("{sha}  {name}\n")).map_err(|e| e.to_string())?;
            println!("{sha}  {}", out.display());
            Ok(())
        }
        "check" => {
            if read(&out)? != built {
                return Err(format!(
                    "{} differs from what the builder produces",
                    out.display()
                ));
            }
            let recorded = read(&sha_path)?;
            if recorded.split_whitespace().next() != Some(sha.as_str()) {
                return Err(format!("{} does not match", sha_path.display()));
            }
            println!("ok {sha}  {}", out.display());
            Ok(())
        }
        _ => Err("usage: xsr-bench prompts build|check".into()),
    }
}

fn fmt_opt(v: Option<f64>, digits: usize) -> String {
    v.map_or_else(|| "n/a".into(), |x| format!("{x:.digits$}"))
}

fn doctor(args: &Args) -> Result<(), String> {
    let window = Duration::from_secs_f64(args.num("--window-s", 2.0f64)?.clamp(0.5, 30.0));
    println!("host            {}", host::hostname().unwrap_or_default());
    println!("cpu             {}", host::cpu_model().unwrap_or_default());
    println!(
        "kernel          {}",
        host::kernel_release().unwrap_or_default()
    );
    println!("logical cpus    {}", host::online_cpus().len());
    if let Some((a, b, c)) = host::loadavg() {
        println!("load average    {a:.2} {b:.2} {c:.2}");
    }
    println!(
        "node busy       {} %",
        fmt_opt(
            host::node_busy_fraction(Duration::from_millis(500)).map(|b| b * 100.0),
            1
        )
    );
    println!(
        "mem available   {} GB",
        fmt_opt(host::mem_available_kb().map(|k| k as f64 / 1_048_576.0), 1)
    );

    let cpu = match args.maybe::<u32>("--cpu")? {
        Some(c) => c,
        None => {
            let pick =
                host::pick_quiet_core(window, &[]).ok_or("could not rank CPUs; pass --cpu N")?;
            println!(
                "quietest core   L3 group {:?} is {:.2} % busy over {:.1} s; harness would use cpu {}",
                pick.l3_group,
                pick.group_busy * 100.0,
                window.as_secs_f64(),
                pick.harness_cpu
            );
            pick.cpu
        }
    };
    println!("candidate cpu   {cpu}");
    println!("  smt siblings  {:?}", host::smt_siblings(cpu));
    println!("  l3 group      {:?}", host::l3_group(cpu));
    println!(
        "  governor      {}",
        host::governor(cpu).unwrap_or_else(|| "n/a".into())
    );
    println!(
        "  driver        {}",
        host::scaling_driver(cpu).unwrap_or_else(|| "n/a".into())
    );
    println!(
        "  cur freq      {} kHz",
        host::scaling_cur_khz(cpu).map_or_else(|| "n/a".into(), |k| k.to_string())
    );
    println!(
        "  boost         {}",
        host::boost_enabled().map_or_else(|| "n/a".into(), |b| b.to_string())
    );

    println!("energy sources");
    match xsr_bench::energy::powercap::Powercap::open() {
        Ok(_) => println!("  powercap_package (unprivileged)  ok"),
        Err(e) => println!("  powercap_package (unprivileged)  unavailable: {e}"),
    }
    match xsr_bench::energy::apple_rusage::read(std::process::id() as i32) {
        Ok(_) => println!("  apple_rusage                     ok"),
        Err(e) => println!("  apple_rusage                     unavailable: {e}"),
    }
    let turbostat = args.flag("--turbostat").then(|| spawn_turbostat(window));
    match ProbeClient::start(&[cpu], Duration::from_secs(2), true) {
        Ok(mut p) => {
            let stat_a = host::read_proc_stat();
            let a = p.mark().map_err(|e| e.to_string())?;
            std::thread::sleep(window);
            let b = p.mark().map_err(|e| e.to_string())?;
            let stat_b = host::read_proc_stat();
            let d = probe::delta(&a, &b, cpu).ok_or("probe returned no delta")?;
            let core_w = d.core_j / d.seconds;
            let pkg_w = d.pkg_j / d.seconds;
            println!(
                "  amd_msr_core_energy ({})  ok",
                if p.via_sudo {
                    "probe via sudo -n"
                } else {
                    "probe as root"
                }
            );
            println!(
                "    core {cpu:<3}      {core_w:.3} W over {:.2} s",
                d.seconds
            );
            println!("    package       {pkg_w:.2} W");
            if let (Some(pa), Some(pb)) = (a.powercap_pkg_j, b.powercap_pkg_j) {
                let pc_w = (pb - pa) / d.seconds;
                println!(
                    "    powercap pkg  {pc_w:.2} W  (MSR vs powercap: {:+.2} %)",
                    (pkg_w - pc_w) / pc_w * 100.0
                );
            }
            println!(
                "    eff. freq     {} x nominal while running",
                fmt_opt(d.freq_ratio, 3)
            );
            let busy = |c: u32| -> Option<f64> {
                stat_b
                    .get(&Some(c))?
                    .busy_fraction_since(stat_a.get(&Some(c))?)
            };
            println!(
                "    cpu {cpu} busy   {} %",
                fmt_opt(busy(cpu).map(|b| b * 100.0), 2)
            );
            for s in host::smt_siblings(cpu).into_iter().filter(|&s| s != cpu) {
                println!(
                    "    sibling {s} busy {} %",
                    fmt_opt(busy(s).map(|b| b * 100.0), 2)
                );
            }
            if let Some(handle) = turbostat {
                match handle.and_then(|h| collect_turbostat(h, cpu)) {
                    Ok((ts_core, ts_pkg)) => println!(
                        "    turbostat     core {ts_core:.3} W ({:+.1} % vs MSR), package {ts_pkg:.2} W ({:+.1} %)",
                        (core_w - ts_core) / ts_core.max(1e-9) * 100.0,
                        (pkg_w - ts_pkg) / ts_pkg.max(1e-9) * 100.0
                    ),
                    Err(e) => println!("    turbostat     unavailable: {e}"),
                }
            }
        }
        Err(e) => println!("  amd_msr_core_energy              unavailable: {e}"),
    }
    Ok(())
}

/// Start `sudo -n turbostat` for one interval of `window`.  Read-only, opt-in.
fn spawn_turbostat(window: Duration) -> Result<std::process::Child, String> {
    std::process::Command::new("sudo")
        .args([
            "-n",
            "turbostat",
            "--quiet",
            "--show",
            "Core,CPU,CorWatt,PkgWatt",
        ])
        .args([
            "--interval",
            &format!("{:.1}", window.as_secs_f64()),
            "--num_iterations",
            "1",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())
}

/// `(core watts of the physical core holding cpu, package watts)` from turbostat's table.
fn collect_turbostat(child: std::process::Child, cpu: u32) -> Result<(f64, f64), String> {
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    parse_turbostat(
        &String::from_utf8_lossy(&out.stdout),
        &host::smt_siblings(cpu),
    )
    .ok_or_else(|| "could not parse turbostat output".into())
}

/// turbostat prints `CorWatt` once per physical core (on its first thread) and `PkgWatt` on the
/// summary row.
fn parse_turbostat(text: &str, core_cpus: &[u32]) -> Option<(f64, f64)> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines.next()?.split_whitespace().collect();
    let col = |name: &str| header.iter().position(|h| *h == name);
    let (c_cpu, c_core_w, c_pkg_w) = (col("CPU")?, col("CorWatt")?, col("PkgWatt")?);
    let (mut core_w, mut pkg_w) = (None, None);
    for line in lines {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.get(c_cpu) == Some(&"-") {
            pkg_w = f.get(c_pkg_w).and_then(|v| v.parse::<f64>().ok());
        } else if let Some(n) = f.get(c_cpu).and_then(|v| v.parse::<u32>().ok()) {
            if core_cpus.contains(&n) {
                if let Some(w) = f.get(c_core_w).and_then(|v| v.parse::<f64>().ok()) {
                    core_w = Some(w);
                }
            }
        }
    }
    Some((core_w?, pkg_w?))
}

fn self_exe() -> Result<String, String> {
    std::env::current_exe()
        .map_err(|e| e.to_string())
        .map(|p| p.display().to_string())
}

fn base_config(args: &Args, engine_id: &str, out_dir: PathBuf) -> Result<SessionConfig, String> {
    Ok(SessionConfig {
        engine_id: engine_id.into(),
        adapter: AdapterSpec {
            argv: Vec::new(),
            env: Vec::new(),
            cwd: None,
            pin_cpu: None,
        },
        load_params: Value::Null,
        prompts: PromptSet {
            schema: prompts::SCHEMA.into(),
            buckets: Vec::new(),
        },
        prompts_sha256: String::new(),
        prompts_path: String::new(),
        buckets: Vec::new(),
        trials_per_bucket: args.num("--trials", 60usize)?,
        min_blocks: args.num("--min-blocks", 10usize)?,
        warmups: args.num("--warmups", 3usize)?,
        min_block_s: args.num("--block-s", 2.0f64)?,
        baseline_s: args.num("--baseline-s", 1.0f64)?,
        cold_starts: args.num("--cold", 5usize)?,
        seed: args.num("--seed", 1234u32)?,
        cpu: args.maybe("--cpu")?,
        scan_s: args.num("--scan-s", 2.0f64)?,
        max_moves: args.num("--max-moves", 30usize)?,
        move_busy: args.num("--move-busy", 0.25f64)?,
        energy: !args.flag("--no-energy"),
        canary: !args.flag("--no-canary"),
        rules: Rules::V1,
        max_node_busy: args.num("--max-node-busy", 0.88f64)?,
        min_mem_available_gb: args.num("--min-mem-gb", 25.0f64)?,
        ready_timeout_s: args.num("--ready-timeout-s", 600u64)?,
        out_dir,
    })
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let mut text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    text.push('\n');
    let mut f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(text.as_bytes()).map_err(|e| e.to_string())
}

fn cmd_run(args: &Args, adapter_argv: Vec<String>) -> Result<(), String> {
    if adapter_argv.is_empty() {
        return Err("run needs an adapter command after `--`".into());
    }
    let engine = args.opt("--engine").ok_or("run needs --engine ID")?;
    let prompts_path = args.opt("--prompts").ok_or("run needs --prompts FILE")?;
    let out_dir = PathBuf::from(args.opt("--out").ok_or("run needs --out DIR")?);
    let (set, sha) = PromptSet::load(Path::new(prompts_path))?;
    let mut cfg = base_config(args, engine, out_dir)?;
    cfg.buckets = args
        .opt("--buckets")
        .unwrap_or("S,M,L")
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    cfg.prompts = set;
    cfg.prompts_sha256 = sha;
    cfg.prompts_path = prompts_path.into();
    cfg.adapter.argv = adapter_argv;
    for kv in args.all("--env") {
        let (k, v) = kv
            .split_once('=')
            .ok_or_else(|| format!("--env needs K=V, got {kv}"))?;
        cfg.adapter.env.push((k.into(), v.into()));
    }
    if let Some(text) = args.opt("--load-json") {
        cfg.load_params = serde_json::from_str(text).map_err(|e| format!("--load-json: {e}"))?;
    }

    let result = session::run(&cfg).map_err(|e| e.to_string())?;
    let m = receipt::measurement(&cfg, &result);
    let path = cfg.out_dir.join(format!("{engine}.measurement.json"));
    write_json(&path, &m)?;
    print_summary(&cfg, &m);
    println!("{}", path.display());
    if result.invalid {
        return Err("session invalid: too many rejected trials; reschedule".into());
    }
    Ok(())
}

fn print_summary(cfg: &SessionConfig, m: &Value) {
    let num = |v: &Value| {
        v.as_f64()
            .map_or_else(|| "n/a".to_string(), |x| format!("{x:.2}"))
    };
    eprintln!(
        "[xsr-bench] {}: {} attempted, {} rejected {}",
        cfg.engine_id,
        m["rejection"]["attempted"],
        m["rejection"]["rejected"],
        m["rejection"]["by_reason"]
    );
    for b in &cfg.buckets {
        let v = &m["warm"]["buckets"][b];
        eprintln!(
            "  {b}: n={} rtfx_wall {} (compute {})  ttfa {} ms  audible {} ms  lead {} ms  J/audio-s {}",
            v["n_accepted"],
            num(&v["rtfx_wall"]["median"]),
            num(&v["self_reported"]["rtfx_compute"]["median"]),
            num(&v["ttfa_ms"]["median"]),
            num(&v["audible_ttfa_ms"]["median"]),
            num(&v["lead_silence_ms"]["median"]),
            v["energy"]["j_per_audio_s"].as_f64().map_or_else(|| "n/a".into(), |x| format!("{x:.4}")),
        );
    }
    let e = &m["energy"];
    eprintln!(
        "  energy: {} J/audio-s {} ci {}  audio-h/kWh {}  J/1000 chars {}  ({} of {} blocks)",
        e["method"].as_str().unwrap_or("unavailable"),
        e["j_per_audio_s"]
            .as_f64()
            .map_or_else(|| "n/a".into(), |x| format!("{x:.4}")),
        e["j_per_audio_s_ci95"],
        num(&e["audio_hours_per_kwh"]),
        num(&e["j_per_1000_chars"]),
        e["blocks_used"],
        e["blocks_total"],
    );
    eprintln!(
        "  memory: peak RSS {} kB; cold exec→first PCM {} ms",
        m["memory"]["peak_rss_kb"],
        num(&m["cold_start"]["exec_to_first_pcm_ms_median"])
    );
}

/// Exit test for the energy reader: identical busy-loop work repeated in separate blocks.
fn calibrate(args: &Args) -> Result<(), String> {
    let runs: usize = args.num("--runs", 10)?;
    let active_s: f64 = args.num("--active-s", 5.0)?;
    let out_dir = PathBuf::from(args.opt("--out").unwrap_or("."));
    let mut cfg = base_config(args, "busy_loop_calibration", out_dir)?;
    cfg.baseline_s = args.num("--baseline-s", 2.0f64)?;
    cfg.min_block_s = active_s;
    cfg.min_blocks = runs;
    cfg.trials_per_bucket = 1;
    cfg.cold_starts = 0;
    cfg.warmups = 3;
    // One synth is ~250 ms of fixed work; the adapter sizes it once, at load, on the core the
    // harness pinned it to.
    cfg.adapter.argv = vec![
        self_exe()?,
        "adapter-busy".into(),
        "--work-ms".into(),
        "250".into(),
    ];
    let text = "fixed busy-loop work".to_string();
    cfg.prompts = PromptSet {
        schema: prompts::SCHEMA.into(),
        buckets: vec![Bucket {
            name: "CAL".into(),
            min_chars: 0,
            max_chars: 100,
            prompts: vec![Prompt {
                id: "CAL01".into(),
                source: "synthetic".into(),
                chars: text.chars().count(),
                text,
            }],
        }],
    };
    cfg.prompts_sha256 = prompts::sha256_hex(cfg.prompts.to_file_string().as_bytes());
    cfg.prompts_path = "(built in)".into();
    cfg.buckets = vec!["CAL".into()];

    let result = session::run(&cfg).map_err(|e| e.to_string())?;
    let cpu = result.placement.cpu;
    let iters = result.ready.extra.get("work_iters").and_then(Value::as_u64);
    if !result.energy_available {
        return Err(format!(
            "no energy reading: {}",
            result.energy_unavailable_reason.clone().unwrap_or_default()
        ));
    }
    let floor = session::idle_floor(&result.blocks, &cfg.rules);
    let floor_w = floor.map(|f| f.floor_w);
    println!("run  cpu  trials  active_s  W_gross  W_net  J_net/trial  idle_pre  idle_post  pkg_W  freq_ratio  sibling%  status");
    let mut rows = Vec::new();
    let (mut net_w, mut net_j_trial, mut gross_w, mut gross_j_trial) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for b in &result.blocks {
        let Some(gross) = b.core_j_gross else {
            continue;
        };
        let net = floor_w.map(|f| gross - f * b.active_s);
        let status = if b.energy_ok {
            "ok".to_string()
        } else {
            let mut why: Vec<&str> = b.rejected.iter().map(|r| r.label()).collect();
            why.extend(b.energy_note);
            format!("excluded:{}", why.join("+"))
        };
        println!(
            "{:>3}  {:>3}  {:>6}  {:>8.3}  {:>7.4}  {:>5}  {:>11}  {:>8}  {:>9}  {:>5}  {:>10}  {:>8}  {status}",
            b.index,
            b.cpu,
            b.n_trials,
            b.active_s,
            gross / b.active_s,
            fmt_opt(net.map(|n| n / b.active_s), 4),
            fmt_opt(net.map(|n| n / b.n_trials as f64), 5),
            fmt_opt(b.idle_pre.core_w, 3),
            fmt_opt(b.idle_post.core_w, 3),
            fmt_opt(b.pkg_j.map(|j| j / b.active_s), 1),
            fmt_opt(b.signals.freq_ratio, 4),
            fmt_opt(b.signals.sibling_busy.map(|s| s * 100.0), 2),
        );
        if b.energy_ok {
            gross_w.push(gross / b.active_s);
            gross_j_trial.push(gross / b.n_trials as f64);
            if let Some(n) = net {
                net_w.push(n / b.active_s);
                net_j_trial.push(n / b.n_trials as f64);
            }
        }
        rows.push(json!({
            "run": b.index, "cpu": b.cpu, "n_trials": b.n_trials, "active_s": b.active_s,
            "core_w_gross": gross / b.active_s,
            "core_w_net": net.map(|n| n / b.active_s),
            "net_j_per_trial": net.map(|n| n / b.n_trials as f64),
            "gross_j_per_trial": gross / b.n_trials as f64,
            "idle_pre_w": b.idle_pre.core_w, "idle_post_w": b.idle_post.core_w,
            "idle_pre_clean": b.idle_pre.clean(&cfg.rules), "idle_post_clean": b.idle_post.clean(&cfg.rules),
            "package_w": b.pkg_j.map(|j| j / b.active_s),
            "freq_ratio": b.signals.freq_ratio, "sibling_busy": b.signals.sibling_busy,
            "irq_share": b.signals.irq_share, "canary_ms": b.signals.canary_ms,
            "runq_wait_ms": b.runq_wait_ms,
            "energy_ok": b.energy_ok, "energy_note": b.energy_note,
            "rejected": b.rejected.iter().map(|r| r.label()).collect::<Vec<_>>(),
        }));
    }
    let spread = |v: &[f64]| -> Option<f64> {
        let med = stats::median(v)?;
        let (lo, hi) = v
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
                (lo.min(x), hi.max(x))
            });
        (med != 0.0).then(|| (hi - lo) / med)
    };
    let spread_j = spread(&net_j_trial);
    let pass = net_j_trial.len() >= 10 && spread_j.is_some_and(|s| s <= 0.05);
    let report = json!({
        "schema": "xsr.energy_calibration/v1",
        "host": host::hostname(), "cpu_model": host::cpu_model(), "cpu_first": cpu,
        "cpus_used": result.blocks.iter().map(|b| b.cpu).collect::<std::collections::BTreeSet<_>>(),
        "moves": result.placement.moves.len(),
        "work_iters_per_trial": iters, "runs_requested": runs, "runs_used": net_j_trial.len(),
        "idle_floor_w": floor_w,
        "idle_clean_window_median_w": floor.map(|f| f.clean_median_w),
        "idle_clean_windows": floor.map(|f| f.clean_windows),
        "idle_windows": floor.map(|f| f.windows),
        "core_w_gross_median": stats::median(&gross_w), "core_w_net_median": stats::median(&net_w),
        "net_j_per_trial_median": stats::median(&net_j_trial),
        "spread_net_j_per_trial": spread_j, "spread_gross_j_per_trial": spread(&gross_j_trial),
        "spread_core_w_net": spread(&net_w),
        "spread_definition": "(max - min) / median over the runs used",
        "criterion": "spread of idle-subtracted core energy for identical work <= 5 % over >= 10 usable runs",
        "pass": pass,
        "trial_rejections": result.trials.iter().filter(|t| !t.rejected.is_empty()).count(),
        "trials": result.trials.len(),
        "blocks_excluded": result.blocks.iter().filter(|b| !b.energy_ok).count(),
        "session_freq_median": result.session_freq_median,
        "session_canary_ms_median": result.session_canary_median,
        "loadavg_at_start": result.loadavg_at_start.map(|(a, b, c)| vec![a, b, c]),
        "node_busy_at_start": result.node_busy_at_start,
        "raw_trials": result.raw_path.display().to_string(),
        "runs": rows,
    });
    let path = cfg.out_dir.join("busy_loop_calibration.json");
    write_json(&path, &report)?;
    println!(
        "first cpu {cpu}, {} moves: gross {} W, idle floor {} W, net {} W, net J/trial {} ; spread net J {} %, gross J {} %, net W {} % ; {} of {} runs used ; {}",
        result.placement.moves.len(),
        fmt_opt(stats::median(&gross_w), 4),
        fmt_opt(floor_w, 4),
        fmt_opt(stats::median(&net_w), 4),
        fmt_opt(stats::median(&net_j_trial), 5),
        fmt_opt(spread_j.map(|s| s * 100.0), 2),
        fmt_opt(spread(&gross_j_trial).map(|s| s * 100.0), 2),
        fmt_opt(spread(&net_w).map(|s| s * 100.0), 2),
        net_j_trial.len(),
        result.blocks.len(),
        if pass { "PASS" } else { "FAIL" }
    );
    println!("{}", path.display());
    if pass {
        Ok(())
    } else {
        Err("calibration did not meet the 5 % criterion".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turbostat_table_is_parsed_per_physical_core() {
        let text = "Core\tCPU\tCorWatt\tPkgWatt\n-\t-\t120.50\t249.10\n0\t0\t3.46\t249.10\n0\t64\n5\t5\t5.99\n5\t69\n";
        assert_eq!(parse_turbostat(text, &[5, 69]), Some((5.99, 249.10)));
        assert_eq!(parse_turbostat(text, &[0, 64]), Some((3.46, 249.10)));
        assert_eq!(parse_turbostat(text, &[9, 73]), None);
        assert_eq!(parse_turbostat("", &[0]), None);
    }

    #[test]
    fn option_parsing() {
        let a = Args(vec![
            "--cpu".into(),
            "5".into(),
            "--env".into(),
            "A=1".into(),
            "--env".into(),
            "B=2".into(),
            "--x".into(),
        ]);
        assert_eq!(a.opt("--cpu"), Some("5"));
        assert_eq!(a.all("--env"), vec!["A=1", "B=2"]);
        assert!(a.flag("--x") && !a.flag("--y"));
        assert_eq!(a.num("--cpu", 0u32), Ok(5));
        assert_eq!(a.num("--missing", 7u32), Ok(7));
        assert!(a.num::<u32>("--env", 0).is_err());
        assert_eq!(a.maybe::<u32>("--missing"), Ok(None));
    }
}
