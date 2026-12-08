use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use xsr_text::LexiconG2P;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let lex_path = args.get(1).map(PathBuf::from).unwrap_or_default();
    let mode = args.get(2).map(|s| s.as_str()).unwrap_or("v4");
    let mut g2p = if lex_path.exists() {
        LexiconG2P::from_tsv(&lex_path).expect("load lexicon")
    } else {
        LexiconG2P::default()
    };
    g2p = match mode {
        "v4" => g2p.with_v4_textplan(true),
        "v3" => g2p.with_v3_textplan(true),
        _ => g2p,
    };
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line.expect("read line");
        // Unescape \n in single-line protocol
        let text = line.replace("\\n", "\n");
        let ids = g2p.encode(&text, true);
        let s: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
        writeln!(stdout, "{}", s.join(" ")).expect("write");
    }
}
