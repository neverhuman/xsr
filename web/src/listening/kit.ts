// Generated blind A/B listening page. Two directories of WAVs with matching file names; the page
// randomises order and left/right from a seed the listener types in, records preferences (with a
// "no preference" option) and exports the answers as JSON. No audio is committed or embedded: the
// page references the files by relative path.

import { esc } from "../util.ts";
import { assignTrials, hashSeed, mulberry32 } from "./assign.ts";

export interface KitOptions {
  title: string;
  /** Relative URL prefix of the directory holding system A's WAVs, and of system B's. */
  dirA: string;
  dirB: string;
  labelA: string;
  labelB: string;
  /** File names present in both directories. */
  pairs: readonly string[];
}

const STYLE = `
body{font:16px/1.5 Helvetica Neue,Helvetica,Arial,Liberation Sans,sans-serif;max-width:760px;margin:24px auto;padding:0 16px;color:#191919;background:#fff}
@media (prefers-color-scheme:dark){body{color:#efefef;background:#191919}input,button{color:#efefef;background:#191919}}
fieldset{border:1px solid #888;margin:12px 0;padding:10px 14px}legend{font-weight:700}
.row{display:flex;gap:24px;flex-wrap:wrap;margin:8px 0}.row div{flex:1;min-width:260px}audio{width:100%}
button,input[type=text]{font:inherit;padding:6px 12px;border:1px solid #888;border-radius:4px}
:focus-visible{outline:3px solid #257de0;outline-offset:2px}.hidden{display:none}
`;

export function renderListeningPage(o: KitOptions): string {
  const cfg = JSON.stringify({ dirA: o.dirA, dirB: o.dirB, labelA: o.labelA, labelB: o.labelB, pairs: [...o.pairs].sort() }).replace(/</g, "\\u003c");
  const lib = [hashSeed, mulberry32, assignTrials].map((f) => f.toString()).join("\n");
  const js = `
${lib}
var CFG=${cfg};
var trials=[],answers={},idx=0,seed="",listener="";
function $(id){return document.getElementById(id)}
function show(){
  var t=trials[idx];
  $("progress").textContent="Pair "+(idx+1)+" of "+trials.length;
  var l=CFG[t.aOn==="left"?"dirA":"dirB"]+"/"+t.pair, r=CFG[t.aOn==="left"?"dirB":"dirA"]+"/"+t.pair;
  $("aud-left").src=l;$("aud-right").src=r;
  var prev=answers[t.pair];
  ["left","right","none"].forEach(function(v){$("c-"+v).checked=(prev===v)});
  $("prev").disabled=idx===0;$("next").textContent=idx===trials.length-1?"Finish":"Next";
}
function save(){var t=trials[idx];["left","right","none"].forEach(function(v){if($("c-"+v).checked)answers[t.pair]=v})}
$("start").addEventListener("click",function(){
  seed=$("seed").value.trim();listener=$("listener").value.trim();
  if(!seed||!listener){$("msg").textContent="Enter a listener id and a seed.";return}
  trials=assignTrials(seed,CFG.pairs);idx=0;answers={};
  $("setup").classList.add("hidden");$("trial").classList.remove("hidden");show();
});
$("prev").addEventListener("click",function(){save();if(idx>0){idx--;show()}});
$("next").addEventListener("click",function(){
  save();
  if(!answers[trials[idx].pair]){$("msg2").textContent="Pick one option (or no preference) first.";return}
  $("msg2").textContent="";
  if(idx<trials.length-1){idx++;show();return}
  var out={format:"xsr.listening/v1",listener:listener,seed:seed,labelA:CFG.labelA,labelB:CFG.labelB,
    answers:trials.map(function(t){return{pair:t.pair,aOn:t.aOn,choice:answers[t.pair]}})};
  var a=$("dl");a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:"application/json"}));
  a.download="listening_"+listener+".json";
  $("trial").classList.add("hidden");$("done").classList.remove("hidden");
});
`;
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${esc(o.title)}</title><style>${STYLE}</style></head>
<body><main>
<h1>${esc(o.title)}</h1>
<section id="setup">
<p>You will hear ${o.pairs.length} pairs of recordings of the same sentence. For each pair, choose the one that sounds more natural, or say you have no preference. Which system is on which side, and the order of the pairs, are randomised from the seed below; you will not be told which is which.</p>
<p><label>Listener id <input id="listener" type="text" autocomplete="off"></label></p>
<p><label>Seed (any text; use a different one per listener) <input id="seed" type="text" autocomplete="off"></label></p>
<p><button id="start" type="button">Start</button> <span id="msg" role="alert"></span></p>
</section>
<section id="trial" class="hidden">
<p id="progress" role="status"></p>
<div class="row"><div><strong>Sample 1</strong><audio id="aud-left" controls preload="auto"></audio></div><div><strong>Sample 2</strong><audio id="aud-right" controls preload="auto"></audio></div></div>
<fieldset><legend>Which sounds more natural?</legend>
<label><input type="radio" name="c" id="c-left"> Sample 1</label><br>
<label><input type="radio" name="c" id="c-right"> Sample 2</label><br>
<label><input type="radio" name="c" id="c-none"> No preference</label></fieldset>
<p><button id="prev" type="button">Back</button> <button id="next" type="button">Next</button> <span id="msg2" role="alert"></span></p>
</section>
<section id="done" class="hidden"><p>Thank you. Download your answers and send the file back.</p><p><a id="dl" href="#">Download answers (JSON)</a></p></section>
</main>
<script>${js}</script>
</body></html>
`;
}
