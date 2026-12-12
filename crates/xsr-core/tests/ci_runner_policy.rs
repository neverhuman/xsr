//! Owner rule (2026-12-12): CI for `neverhuman/xsr` runs only on the shared neverhuman
//! self-hosted LAN runners (runner group `neverhuman-lan`, ephemeral VMs on xbabe0–xbabe4),
//! never on GitHub-hosted runners.
//!
//! The check fails closed. In every workflow under `.github/workflows/`:
//! - jobs are written in block style with two-space indentation, so every job id sits at
//!   indent 2 under a top-level `jobs:`;
//! - every job sets `runs-on:` on one line at indent 4 to exactly one of [`ALLOWED_RUNS_ON`];
//! - no other line mentions `runs-on`, which refuses matrix, expression, list and multi-line
//!   forms (any of them could resolve to a GitHub-hosted label);
//! - no job calls a reusable workflow (a job-level `uses:`), because the called workflow picks
//!   its own runner.

use std::fs;
use std::path::{Path, PathBuf};

/// The only runner selections allowed. Pinning `group:` as well as the labels means a job can
/// only be scheduled onto the neverhuman LAN runner group.
const ALLOWED_RUNS_ON: [&str; 2] = [
    "runs-on: {group: neverhuman-lan, labels: [self-hosted, Linux, X64, lan-ci, ubuntu24]}",
    "runs-on: {group: neverhuman-lan, labels: [self-hosted, Linux, ARM64, lan-ci, ubuntu24]}",
];

fn workflows_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.github/workflows")
}

/// One message per violation of the policy in a workflow file's text.
fn violations(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut saw_jobs = false;
    let mut in_jobs = false;
    // (job id, 1-based line, has an allowed runs-on)
    let mut job: Option<(String, usize, bool)> = None;

    fn close(job: &mut Option<(String, usize, bool)>, out: &mut Vec<String>) {
        if let Some((id, line, has_runs_on)) = job.take() {
            if !has_runs_on {
                out.push(format!(
                    "line {line}: job `{id}` has no allowed `runs-on:` line"
                ));
            }
        }
    }

    for (i, raw) in text.lines().enumerate() {
        let n = i + 1;
        if raw.starts_with('\t') {
            out.push(format!("line {n}: tab indentation is not allowed"));
            continue;
        }
        let body = raw.trim_start();
        if body.is_empty() || body.starts_with('#') {
            continue;
        }
        let indent = raw.len() - body.len();
        let body = body.trim_end();

        if raw.contains("runs-on") {
            let allowed = in_jobs && indent == 4 && ALLOWED_RUNS_ON.contains(&body);
            match (&mut job, allowed) {
                (Some((_, _, has)), true) => *has = true,
                _ => out.push(format!(
                    "line {n}: `{body}` is not an allowed runner; use exactly one of {ALLOWED_RUNS_ON:?} \
                     at job level (never a GitHub-hosted runner)"
                )),
            }
            continue;
        }

        if indent == 0 {
            close(&mut job, &mut out);
            in_jobs = body == "jobs:";
            if body.starts_with("jobs:") && !in_jobs {
                out.push(format!("line {n}: `jobs:` must be written in block style"));
            }
            saw_jobs |= in_jobs;
        } else if in_jobs && indent == 2 {
            close(&mut job, &mut out);
            match body.strip_suffix(':') {
                Some(id) if !id.contains(':') => job = Some((id.to_string(), n, false)),
                _ => out.push(format!(
                    "line {n}: job `{body}` must be written in block style"
                )),
            }
        } else if in_jobs && indent < 4 {
            out.push(format!("line {n}: use two-space indentation under `jobs:`"));
        } else if in_jobs && indent == 4 && body.starts_with("uses:") {
            out.push(format!(
                "line {n}: reusable workflow calls (`{body}`) are not allowed; they choose their own runner"
            ));
        }
    }
    close(&mut job, &mut out);
    if !saw_jobs {
        out.push("no top-level `jobs:` block found".to_string());
    }
    out
}

#[test]
fn every_workflow_runs_only_on_the_neverhuman_lan_runners() {
    let dir = workflows_dir();
    let Ok(entries) = fs::read_dir(&dir) else {
        return; // no workflows means no CI at all, which cannot use GitHub-hosted runners
    };
    let mut failures = Vec::new();
    let mut checked = 0;
    for entry in entries {
        let path = entry.expect("readable .github/workflows entry").path();
        let is_workflow = matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("yml") | Some("yaml")
        );
        if !is_workflow {
            continue;
        }
        let text = fs::read_to_string(&path).expect("readable workflow file");
        checked += 1;
        for v in violations(&text) {
            failures.push(format!("{}: {v}", path.display()));
        }
    }
    assert!(
        failures.is_empty(),
        "CI must run only on the neverhuman self-hosted LAN runners:\n{}",
        failures.join("\n")
    );
    assert!(
        checked > 0,
        "{} exists but holds no workflow files",
        dir.display()
    );
}

mod checker {
    use super::violations;

    const GOOD: &str = "\
name: CI
on: [push]
jobs:
  gate:
    # comment mentioning runs-on: ubuntu-latest is ignored
    if: github.event_name != 'pull_request'
    runs-on: {group: neverhuman-lan, labels: [self-hosted, Linux, X64, lan-ci, ubuntu24]}
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
      - name: test
        uses: actions/setup-node@249970729cb0ef3589644e2896645e5dc5ba9c38
  arm:
    runs-on: {group: neverhuman-lan, labels: [self-hosted, Linux, ARM64, lan-ci, ubuntu24]}
    steps:
      - run: cargo test
";

    #[test]
    fn accepts_the_lan_runner_literals() {
        assert_eq!(violations(GOOD), Vec::<String>::new());
    }

    fn rejects(text: &str, needle: &str) {
        let v = violations(text);
        assert!(
            v.iter().any(|m| m.contains(needle)),
            "expected `{needle}` in {v:?}"
        );
    }

    #[test]
    fn rejects_github_hosted_labels() {
        for label in [
            "ubuntu-latest",
            "ubuntu-24.04",
            "macos-15",
            "windows-latest",
            "[self-hosted, lan-ci]",
        ] {
            rejects(
                &format!("jobs:\n  a:\n    runs-on: {label}\n"),
                "not an allowed runner",
            );
        }
    }

    #[test]
    fn rejects_expression_matrix_and_multiline_forms() {
        rejects(
            "jobs:\n  a:\n    runs-on: ${{ matrix.os }}\n",
            "not an allowed runner",
        );
        rejects(
            "jobs:\n  a:\n    runs-on:\n      group: neverhuman-lan\n",
            "not an allowed runner",
        );
        rejects(
            "jobs:\n  a:\n    \"runs-on\": ubuntu-latest\n",
            "not an allowed runner",
        );
        rejects(
            "jobs: {a: {runs-on: ubuntu-latest}}\n",
            "not an allowed runner",
        );
    }

    #[test]
    fn rejects_jobs_without_runs_on_and_reusable_workflow_calls() {
        rejects("jobs:\n  a:\n    steps: []\n", "has no allowed `runs-on:`");
        rejects(
            "jobs:\n  a:\n    uses: octo/repo/.github/workflows/ci.yml@main\n",
            "reusable workflow",
        );
    }

    #[test]
    fn rejects_layouts_the_checker_cannot_read() {
        rejects("jobs:\n  a: {steps: []}\n", "block style");
        rejects("jobs:\n   a:\n", "two-space indentation");
        rejects("jobs:\n\ta:\n", "tab indentation");
        rejects("name: x\n", "no top-level `jobs:`");
    }
}
