//! The frozen speed prompt set (`xsr.speed_prompts/v1`).
//!
//! Three length buckets of 20 prompts each, built deterministically from the two prompt files
//! the benchmark already uses, so every engine is timed on the same text:
//!
//! * **S** (14–40 characters): the 10 `short_turn` prompts of `latency_sweep_20.json` plus the
//!   10 shortest sentences of `dev_clean100_cased.json`.
//! * **M** (80–130 characters): a fixed stride over the `dev_clean100_cased.json` sentences in
//!   that range.
//! * **L** (350–510 characters): the 10 `long_form` prompts plus 10 deterministic
//!   concatenations of consecutive `dev_clean100_cased.json` sentences.

use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const SCHEMA: &str = "xsr.speed_prompts/v1";
pub const BUCKETS: [&str; 3] = ["S", "M", "L"];
pub const PER_BUCKET: usize = 20;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Prompt {
    pub id: String,
    pub source: String,
    pub chars: usize,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bucket {
    pub name: String,
    pub min_chars: usize,
    pub max_chars: usize,
    pub prompts: Vec<Prompt>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSet {
    pub schema: String,
    pub buckets: Vec<Bucket>,
}

#[derive(Deserialize)]
struct DevRow {
    uid: String,
    text: String,
}

#[derive(Deserialize)]
struct SweepRow {
    id: String,
    category: String,
    text: String,
}

fn chars(s: &str) -> usize {
    s.chars().count()
}

fn prompt(bucket: &str, n: usize, source: String, text: String) -> Prompt {
    Prompt {
        id: format!("{bucket}{:02}", n + 1),
        source,
        chars: chars(&text),
        text,
    }
}

/// Build the set from the contents of the two source files.
pub fn build(dev_clean100_json: &str, latency_sweep_json: &str) -> Result<PromptSet, String> {
    let dev: Vec<DevRow> =
        serde_json::from_str(dev_clean100_json).map_err(|e| format!("dev_clean100: {e}"))?;
    let sweep: Vec<SweepRow> =
        serde_json::from_str(latency_sweep_json).map_err(|e| format!("latency_sweep: {e}"))?;

    // S: short turns, then the 10 shortest dev sentences (ties broken by uid).
    let mut s = Vec::new();
    for row in sweep.iter().filter(|r| r.category == "short_turn") {
        s.push((format!("latency_sweep_20:{}", row.id), row.text.clone()));
    }
    let mut by_len: Vec<&DevRow> = dev.iter().collect();
    by_len.sort_by(|a, b| chars(&a.text).cmp(&chars(&b.text)).then(a.uid.cmp(&b.uid)));
    for row in by_len.iter().take(10) {
        s.push((format!("dev_clean100:{}", row.uid), row.text.clone()));
    }

    // M: fixed stride over the 80..=130 character sentences, in file order.
    let mid: Vec<&DevRow> = dev
        .iter()
        .filter(|r| (80..=130).contains(&chars(&r.text)))
        .collect();
    if mid.len() < PER_BUCKET {
        return Err(format!("only {} sentences of 80-130 characters", mid.len()));
    }
    let mut m = Vec::new();
    for i in 0..PER_BUCKET {
        let row = mid[i * mid.len() / PER_BUCKET];
        m.push((format!("dev_clean100:{}", row.uid), row.text.clone()));
    }

    // L: long-form prompts, then greedy concatenations starting every 10th sentence.
    let mut l = Vec::new();
    for row in sweep.iter().filter(|r| r.category == "long_form") {
        l.push((format!("latency_sweep_20:{}", row.id), row.text.clone()));
    }
    for k in 0..10 {
        let start = k * dev.len() / 10;
        let mut text = String::new();
        let mut uids = Vec::new();
        for step in 0..dev.len() {
            if chars(&text) >= 350 {
                break;
            }
            let row = &dev[(start + step) % dev.len()];
            let extra = chars(&row.text) + usize::from(!text.is_empty());
            if chars(&text) + extra > 510 {
                continue;
            }
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&row.text);
            uids.push(row.uid.as_str());
        }
        l.push((format!("dev_clean100:{}", uids.join("+")), text));
    }

    let make = |name: &str,
                lo: usize,
                hi: usize,
                items: Vec<(String, String)>|
     -> Result<Bucket, String> {
        if items.len() != PER_BUCKET {
            return Err(format!(
                "bucket {name} has {} prompts, expected {PER_BUCKET}",
                items.len()
            ));
        }
        let prompts: Vec<Prompt> = items
            .into_iter()
            .enumerate()
            .map(|(i, (src, text))| prompt(name, i, src, text))
            .collect();
        if let Some(bad) = prompts.iter().find(|p| !(lo..=hi).contains(&p.chars)) {
            return Err(format!(
                "prompt {} has {} characters, outside {lo}-{hi}",
                bad.id, bad.chars
            ));
        }
        Ok(Bucket {
            name: name.into(),
            min_chars: lo,
            max_chars: hi,
            prompts,
        })
    };
    Ok(PromptSet {
        schema: SCHEMA.into(),
        buckets: vec![
            make("S", 14, 40, s)?,
            make("M", 80, 130, m)?,
            make("L", 350, 510, l)?,
        ],
    })
}

impl PromptSet {
    /// Canonical file bytes: pretty JSON with a trailing newline.
    pub fn to_file_string(&self) -> String {
        let mut s = serde_json::to_string_pretty(self).unwrap_or_default();
        s.push('\n');
        s
    }

    pub fn load(path: &Path) -> Result<(Self, String), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let set: PromptSet =
            serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        if set.schema != SCHEMA {
            return Err(format!(
                "{}: schema '{}' is not {SCHEMA}",
                path.display(),
                set.schema
            ));
        }
        Ok((set, sha256_hex(&bytes)))
    }

    pub fn bucket(&self, name: &str) -> Option<&Bucket> {
        self.buckets.iter().find(|b| b.name == name)
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_file(rel: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel);
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    }

    #[test]
    fn committed_prompt_file_is_what_the_builder_produces() {
        let built = build(
            &repo_file("docs/paper/data/prompts/dev_clean100_cased.json"),
            &repo_file("docs/paper/data/prompts/latency_sweep_20.json"),
        )
        .expect("build");
        let committed = repo_file("benchmarks/v6/speed/speed_v1.json");
        assert_eq!(
            built.to_file_string(),
            committed,
            "regenerate with `xsr-bench prompts build`"
        );
        let recorded = repo_file("benchmarks/v6/speed/speed_v1.sha256");
        assert_eq!(
            recorded.split_whitespace().next(),
            Some(sha256_hex(committed.as_bytes()).as_str())
        );
    }

    #[test]
    fn buckets_have_twenty_prompts_inside_their_ranges() {
        let set = build(
            &repo_file("docs/paper/data/prompts/dev_clean100_cased.json"),
            &repo_file("docs/paper/data/prompts/latency_sweep_20.json"),
        )
        .expect("build");
        assert_eq!(set.buckets.len(), 3);
        for b in &set.buckets {
            assert_eq!(b.prompts.len(), PER_BUCKET, "{}", b.name);
            for p in &b.prompts {
                assert!(
                    (b.min_chars..=b.max_chars).contains(&p.chars),
                    "{} {}",
                    p.id,
                    p.chars
                );
                assert_eq!(p.chars, p.text.chars().count());
            }
            let mut ids: Vec<&str> = b.prompts.iter().map(|p| p.id.as_str()).collect();
            ids.dedup();
            assert_eq!(ids.len(), PER_BUCKET);
        }
        assert_eq!(
            set.bucket("M").map(|b| b.prompts[0].id.as_str()),
            Some("M01")
        );
    }

    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
