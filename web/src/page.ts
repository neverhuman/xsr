// Static leaderboard page: one self-contained HTML file (inline CSS, JS, figure SVGs). It makes no
// network request of any kind and opens from the filesystem. Rows are rendered server-side so the
// content is present without JS; the script only adds sorting and filtering.

import type { Leaderboard, Row } from "./types.ts";
import { THEMES } from "./theme.ts";
import type { Theme } from "./theme.ts";
import { isLegacyXsr } from "./loader.ts";
import { esc } from "./util.ts";

const CAT_LABEL: Record<string, string> = { real_human: "Human reference", xsr: "XSR", oss_cpu: "Open-source, CPU", oss_gpu: "Open-source, GPU/Metal" };
const HW_LABEL: Record<string, string> = { ground_truth: "Recording", cpu_1core: "1 CPU core", gpu_cuda: "GPU (CUDA)", gpu_metal: "GPU (Metal)" };

export interface PageOptions {
  /** Inline hero SVGs (no xmlns), light and dark. */
  hero?: { light: string; dark: string } | null;
}

const n = (v: number | null, d: number): string => (v === null ? "n/a" : v.toFixed(d));
const sortAttr = (v: number | string | null): string => (v === null ? "" : String(v));

function cell(text: string, sort: number | string | null, cls = ""): string {
  return `<td${cls ? ` class="${cls}"` : ""} data-v="${esc(sortAttr(sort))}">${text}</td>`;
}

function tag(kind: "measured" | "modelled"): string {
  return `<span class="tag ${kind}" title="${kind === "measured" ? "measured on the benchmark host" : "modelled: assumed platform power, not a power measurement"}">${kind}</span>`;
}

function rankedRow(r: Row, rank: string): string {
  const e = r.energy;
  const ci = r.compositeCi as readonly [number, number];
  return `<tr data-cat="${esc(r.category)}" data-hw="${esc(r.hardware)}" data-search="${esc(`${r.displayName} ${r.engineId}`.toLowerCase())}"${r.category === "xsr" ? ' class="xsr"' : ""}>
${cell(esc(rank), rank === "ref" ? -1 : Number(rank), "num")}${cell(`<span class="name">${esc(r.displayName)}</span><br><code>${esc(r.engineId)}</code>`, r.displayName.toLowerCase())}${cell(esc(CAT_LABEL[r.category] ?? r.category), r.category)}${cell(esc(HW_LABEL[r.hardware] ?? r.hardware), r.hardware)}${cell(`<strong>${n(r.composite, 4)}</strong> <span class="ci">${ci[0].toFixed(4)} to ${ci[1].toFixed(4)}</span>`, r.composite, "num")}${cell(r.heldout === null ? "n/a" : n(r.heldout, 4), r.heldout, "num")}${cell(r.rtfx === null ? "n/a" : `${r.rtfx} ${tag("measured")}`, r.rtfx, "num")}${cell(e ? `${e.jPerAudioS.toPrecision(3)} ${tag(e.kind)}` : `n/a`, e ? e.jPerAudioS : null, "num")}${cell(r.audibleTtfaMs === null ? "n/a" : `${r.audibleTtfaMs} ${tag("measured")}`, r.audibleTtfaMs, "num")}${cell(r.costUsdPer1MChars === null ? "n/a" : `${r.costUsdPer1MChars} ${tag("modelled")}`, r.costUsdPer1MChars, "num")}${cell(r.nativeSrHz ? (r.nativeSrHz / 1000).toString() : "n/a", r.nativeSrHz, "num")}${cell(n(r.utmos, 2), r.utmos, "num")}${cell(n(r.werPct, 2), r.werPct, "num")}
</tr>`;
}

function pendingRow(r: Row): string {
  return `<tr data-cat="${esc(r.category)}" data-hw="${esc(r.hardware)}" data-search="${esc(`${r.displayName} ${r.engineId}`.toLowerCase())}">
<td><span class="name">${esc(r.displayName)}</span><br><code>${esc(r.engineId)}</code></td><td>${esc(CAT_LABEL[r.category] ?? r.category)}</td><td>${esc(HW_LABEL[r.hardware] ?? r.hardware)}</td><td class="num">${r.rtfx === null ? "n/a" : `${r.rtfx} ${tag("measured")}`}</td><td>${esc(r.pendingReason ?? "")}</td>
</tr>`;
}

const HEAD: readonly [string, string][] = [
  ["Rank", "num"], ["System", ""], ["Category", ""], ["Hardware", ""], ["Super-Loss, 95% CI (lower is better)", "num"], ["Held-out", "num"],
  ["x real time, 1 core", "num"], ["Energy J per audio s", "num"], ["Audible TTFA ms", "num"], ["Cost $ per 1M chars", "num"], ["Native kHz", "num"], ["UTMOS22", "num"], ["WER %", "num"],
];

const CSS = (l: Theme, d: Theme): string => `
:root{color-scheme:light dark;--bg:${l.surface};--ink:${l.ink};--ink2:${l.ink2};--grid:${l.grid};--axis:${l.axis};--xsr:${l.xsr};--accent:${l.oss};--human:${l.human};--chip:#f3f3f3}
@media (prefers-color-scheme:dark){:root{--bg:${d.surface};--ink:${d.ink};--ink2:${d.ink2};--grid:${d.grid};--axis:${d.axis};--xsr:${d.xsr};--accent:${d.oss};--human:${d.human};--chip:#262626}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 Helvetica Neue,Helvetica,Arial,Liberation Sans,Nimbus Sans,sans-serif}
main{max-width:1240px;margin:0 auto;padding:24px 20px 60px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:32px 0 8px}
p,li{color:var(--ink2);max-width:80ch}
.banner{border:2px solid var(--xsr);color:var(--xsr);font-weight:700;padding:8px 12px;margin:12px 0}
.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin:14px 0}
.controls label{display:flex;flex-direction:column;font-size:13px;color:var(--ink2);gap:3px}
select,input{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--axis);border-radius:4px;padding:5px 8px}
.scroll{overflow-x:auto;border:1px solid var(--grid)}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:6px 9px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
th{position:sticky;top:0;background:var(--bg);font-weight:700;white-space:nowrap}
th button{all:unset;cursor:pointer;font-weight:700;padding:2px 0}
th button:hover{text-decoration:underline}
th[aria-sort=ascending] button::after{content:" \\25B2"}th[aria-sort=descending] button::after{content:" \\25BC"}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
code{font-size:12px;color:var(--ink2)}
.ci{color:var(--ink2);font-size:12px}
tr.xsr td:first-child{border-left:4px solid var(--xsr)}tr.xsr .name{font-weight:700}
.tag{display:inline-block;font-size:10.5px;padding:0 5px;border-radius:3px;background:var(--chip);color:var(--ink2);border:1px solid var(--axis);vertical-align:1px}
.tag.modelled{border-style:dashed;font-style:italic}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
.fig svg{max-width:100%;height:auto}.fig .dark{display:none}
@media (prefers-color-scheme:dark){.fig .light{display:none}.fig .dark{display:block}}
.hidden{display:none}
`;

const JS = `
(function(){
  var tables=document.querySelectorAll('table[data-sortable]');
  function val(td){var v=td.getAttribute('data-v');return v===null?'':v}
  tables.forEach(function(t){
    var body=t.tBodies[0];
    t.querySelectorAll('th button').forEach(function(b,i){
      b.addEventListener('click',function(){
        var th=b.parentNode, asc=th.getAttribute('aria-sort')!=='ascending';
        t.querySelectorAll('th').forEach(function(h){h.removeAttribute('aria-sort')});
        th.setAttribute('aria-sort',asc?'ascending':'descending');
        var rows=Array.prototype.slice.call(body.rows);
        rows.sort(function(a,c){
          var x=val(a.cells[i]),y=val(c.cells[i]);
          if(x===''&&y==='')return 0; if(x==='')return 1; if(y==='')return -1;
          var nx=parseFloat(x),ny=parseFloat(y),r;
          r=(isNaN(nx)||isNaN(ny))?x.localeCompare(y):nx-ny;
          return asc?r:-r;
        });
        rows.forEach(function(r){body.appendChild(r)});
      });
    });
  });
  var cat=document.getElementById('f-cat'),hw=document.getElementById('f-hw'),q=document.getElementById('f-q'),out=document.getElementById('f-count');
  function apply(){
    var shown=0;
    document.querySelectorAll('table[data-sortable] tbody tr').forEach(function(r){
      var ok=(!cat.value||r.dataset.cat===cat.value)&&(!hw.value||r.dataset.hw===hw.value)&&(!q.value||r.dataset.search.indexOf(q.value.toLowerCase())>=0);
      r.classList.toggle('hidden',!ok); if(ok)shown++;
    });
    out.textContent=shown+' rows shown';
  }
  [cat,hw,q].forEach(function(e){e.addEventListener('input',apply)});
  apply();
})();
`;

function options(map: Record<string, string>, present: readonly string[]): string {
  return `<option value="">All</option>${Object.entries(map).filter(([k]) => present.includes(k)).map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join("")}`;
}

export function renderLeaderboardPage(lb: Leaderboard, opt: PageOptions = {}): string {
  // Legacy XSR rows are never shown as results: they are not part of the v6 comparison.
  const rows = lb.rows.filter((r) => !isLegacyXsr(r));
  const ranked = rows.filter((r) => r.ranked);
  const humans = ranked.filter((r) => r.category === "real_human").sort((a, b) => (a.composite as number) - (b.composite as number));
  const systems = ranked.filter((r) => r.category !== "real_human").sort((a, b) => (a.composite as number) - (b.composite as number) || a.engineId.localeCompare(b.engineId));
  const pending = rows.filter((r) => !r.ranked).sort((a, b) => a.engineId.localeCompare(b.engineId));
  const cats = [...new Set(rows.map((r) => r.category))];
  const hws = [...new Set(rows.map((r) => r.hardware))];
  const l = THEMES.light;
  const d = THEMES.dark;

  const ths = HEAD.map(([h, c]) => `<th scope="col" class="${c}"><button type="button" aria-label="Sort by ${esc(h)}">${esc(h)}</button></th>`).join("");
  const rankedBody = [...humans.map((r) => rankedRow(r, "ref")), ...systems.map((r, i) => rankedRow(r, String(i + 1)))].join("\n");
  const pendHead = ["System", "Category", "Hardware", "x real time, 1 core", "Why it is not ranked"].map((h) => `<th scope="col"><button type="button">${esc(h)}</button></th>`).join("");
  const hero = opt.hero
    ? `<section class="fig" aria-label="Hero figure"><div class="light">${opt.hero.light}</div><div class="dark">${opt.hero.dark}</div></section>`
    : "";

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>XSR v6 Super-Loss leaderboard</title>
<style>${CSS(l, d)}</style>
</head>
<body>
<main>
<h1>XSR v6 Super-Loss leaderboard</h1>
<p>Formula <code>${esc(lb.formulaVersion)}</code> (sha256 <code>${esc(lb.formulaSha256.slice(0, 16))}...</code>). Lower is better; 0 means inside the human band on every term. ${ranked.length} ranked, ${pending.length} pending. Human recordings are a reference band, not competitors.</p>
${lb.synthetic ? '<div class="banner" role="alert">SYNTHETIC FIXTURE DATA - NOT BENCHMARK RESULTS</div>' : ""}
${hero}
<h2>Ranked</h2>
<form class="controls" onsubmit="return false" aria-label="Filters">
<label>Category<select id="f-cat">${options(CAT_LABEL, cats)}</select></label>
<label>Hardware class<select id="f-hw">${options(HW_LABEL, hws)}</select></label>
<label>Search<input id="f-q" type="search" placeholder="name or engine id"></label>
<span id="f-count" role="status" aria-live="polite"></span>
</form>
<p>Tags: <span class="tag measured">measured</span> values come from the benchmark host; <span class="tag modelled">modelled</span> values assume a platform power and are not power measurements. Speed and time-to-first-audio are measured; cost and (unless tagged otherwise) energy are modelled.</p>
<div class="scroll" role="region" aria-label="Ranked systems" tabindex="0">
<table data-sortable>
<caption class="hidden">Ranked systems, sortable by any column</caption>
<thead><tr>${ths}</tr></thead>
<tbody>
${rankedBody}
</tbody>
</table>
</div>
<h2>Pending (not ranked)</h2>
<p>These systems have no waveform-measured Super-Loss yet, so they carry no score and no rank.</p>
<div class="scroll" role="region" aria-label="Pending systems" tabindex="0">
<table data-sortable>
<caption class="hidden">Pending systems</caption>
<thead><tr>${pendHead}</tr></thead>
<tbody>
${pending.map(pendingRow).join("\n")}
</tbody>
</table>
</div>
</main>
<script>${JS}</script>
</body>
</html>
`;
}
