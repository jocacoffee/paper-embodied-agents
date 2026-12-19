"""Live progress panel for the pipeline (stdlib only, read-only).

Usage: uv run python scripts/progress_server.py [--port 8765]
Open http://localhost:8765 ; the page polls /status every 5 s. Status is derived from files and logs
on disk (nothing is executed), so it is always consistent with what actually ran.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
R = ROOT / "experiments/results"
L = ROOT / "experiments/logs"
N_FAILURES = 924


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


def _log_progress(p: Path):
    """Last 'n/N' and 'eta X min' in a log -> (n, N, eta_min, age_s)."""
    if not p.exists():
        return None
    txt = p.read_text(errors="ignore")[-4000:]
    m = re.findall(r"(\d+)/(\d+)", txt)
    if not m:
        return None
    n, tot = map(int, m[-1])
    eta = re.findall(r"eta (\d+) min", txt)
    return n, tot, (int(eta[-1]) if eta else None), time.time() - _mtime(p)


def _count_lines(p: Path) -> int:
    return sum(1 for _ in open(p)) if p.exists() else 0


def _item(name, done, total, detail="", eta=None, running=False, unit=""):
    return {"name": name, "done": done, "total": total, "detail": detail, "eta": eta, "running": running,
            "unit": unit}


def status() -> dict:
    t_ingest = _mtime(P / "object_types.json")
    emb = ROOT / "experiments/cache/step_emb_text-embedding-nomic-embed-text-v1.5.npz"
    items = []

    items.append(_item("Ingestão (tipos por percepção)", int(t_ingest > 0), 1, "466 alvos + 300 distratores"))

    # embeddings
    lp = _log_progress(L / "embed_corpus_v2.log")
    emb_done = _mtime(emb) > t_ingest
    if emb_done:
        items.append(_item("Embeddings do corpus", 1, 1, "salvo após a correção de tipos"))
    elif lp:
        items.append(_item("Embeddings do corpus", lp[0], lp[1], "textos (cache cobre os não alterados)",
                           running=lp[3] < 120, unit="textos"))
    else:
        items.append(_item("Embeddings do corpus", 0, 1, "aguardando"))

    # lessons
    n_les = _count_lines(P / "lessons.jsonl")
    lp = _log_progress(L / "build_lessons_v2.log")
    running = bool(lp and lp[3] < 120 and n_les < N_FAILURES)
    items.append(_item("Lições (memória semântica)", n_les, N_FAILURES,
                       "chamadas novas: " + (f"{lp[0]}/{lp[1]}" if lp else "—"),
                       eta=lp[2] if (lp and running) else None, running=running, unit="lições"))
    lessons_done = n_les >= N_FAILURES

    # dev retrieval (after lessons)
    rdev = R / "retrieval_dev_per_query.jsonl"
    items.append(_item("Recuperação completa (dev)",
                       int(lessons_done and _mtime(rdev) > _mtime(P / "lessons.jsonl")), 1,
                       "todas as variantes, K ∈ {0,10,50,200,todos} × 3 seeds"))

    # generation dev
    gdev = R / "generation_dev.jsonl"
    lp = _log_progress(L / "generation_dev.log")
    gen_rows = _count_lines(gdev) if _mtime(gdev) > _mtime(P / "lessons.jsonl") and lessons_done else 0
    if lp and lp[3] < 600 and lp[0] < lp[1]:
        items.append(_item("Geração (dev, 30 alvos × 7 sistemas)", lp[0], lp[1], "alvos", eta=lp[2],
                           running=True, unit="alvos"))
    else:
        items.append(_item("Geração (dev, 30 alvos × 7 sistemas)", int(gen_rows >= 210), 1,
                           f"{gen_rows} linhas de resultado"))

    frozen = (ROOT / "experiments/FROZEN").exists()
    items.append(_item("Congelar o desenho", int(frozen), 1, "nenhuma mudança depois disto"))
    items.append(_item("Recuperação (teste, 436 alvos)", int((R / "retrieval_test_per_query.jsonl").exists()), 1,
                       "roda uma vez"))
    lp = _log_progress(L / "generation_test.log")
    if lp and lp[3] < 600 and lp[0] < lp[1]:
        items.append(_item("Geração (teste)", lp[0], lp[1], "alvos", eta=lp[2], running=True, unit="alvos"))
    else:
        items.append(_item("Geração (teste)", int((R / "generation_test.jsonl").exists()), 1, "~1.984 chamadas"))
    lp = _log_progress(L / "generation_test_qwen3-14b.log")
    r14 = R / "generation_test_qwen3-14b.jsonl"
    if lp and lp[3] < 600 and lp[0] < lp[1]:
        items.append(_item("Segundo modelo: qwen3-14b (teste L3)", lp[0], lp[1], "alvos × 4 sistemas",
                           eta=lp[2], running=True, unit="alvos"))
    else:
        items.append(_item("Segundo modelo: qwen3-14b (teste L3)", int(r14.exists()), 1, "752 chamadas"))
    lp = _log_progress(L / "generation_test_placebo.log")
    rpl = R / "generation_test_placebo.jsonl"
    if lp and lp[3] < 600 and lp[0] < lp[1]:
        items.append(_item("Controle aleatório (placebo, teste L3, post hoc)", lp[0], lp[1],
                           "alvos × 2 sistemas novos (376 chamadas; 3 sistemas antigos vêm do cache)",
                           eta=lp[2], running=True, unit="alvos"))
    else:
        items.append(_item("Controle aleatório (placebo, teste L3, post hoc)", int(rpl.exists()), 1, "376 chamadas"))
    lp = _log_progress(L / "generation_test_ministral3-8b.log")
    rmi = R / "generation_test_ministral3-8b.jsonl"
    if lp and lp[3] < 600 and lp[0] < lp[1]:
        items.append(_item("Terceira família: Ministral 3 8B (teste L3, post hoc)", lp[0], lp[1],
                           "alvos × 5 sistemas (940 chamadas, local)", eta=lp[2], running=True, unit="alvos"))
    else:
        items.append(_item("Terceira família: Ministral 3 8B (teste L3, post hoc)", int(rmi.exists()), 1, "940 chamadas"))
    lp = _log_progress(L / "generation_test_qwen3-14b-random.log")
    r14 = R / "generation_test_qwen3-14b-random.jsonl"
    if lp and lp[3] < 600 and lp[0] < lp[1]:
        items.append(_item("Controle aleatório no Qwen3-14B (teste L3, post hoc)", lp[0], lp[1],
                           "188 chamadas novas (as outras 4 condições vêm do cache)", eta=lp[2], running=True, unit="alvos"))
    else:
        items.append(_item("Controle aleatório no Qwen3-14B (teste L3, post hoc)", int(r14.exists()), 1, "188 chamadas"))
    lp = _log_progress(L / "generation_test_position_dilution.log")
    rpd = R / "generation_test_position_dilution.jsonl"
    if lp and lp[3] < 600 and lp[0] < lp[1]:
        items.append(_item("Posição da evidência e curva de diluição (9B, teste L3, post hoc)", lp[0], lp[1],
                           "940 chamadas novas (5 condições; as outras 3 vêm do cache)", eta=lp[2], running=True,
                           unit="alvos"))
    else:
        items.append(_item("Posição da evidência e curva de diluição (9B, teste L3, post hoc)", int(rpd.exists()), 1,
                           "940 chamadas"))
    lp = _log_progress(L / "generation_test_review_controls.log")
    rrc = R / "generation_test_review_controls.jsonl"
    if lp and lp[3] < 600 and lp[0] < lp[1]:
        items.append(_item("Controles pedidos na revisão (9B, teste L3, post hoc)", lp[0], lp[1],
                           "752 chamadas novas (4 condições)", eta=lp[2], running=True, unit="alvos"))
    else:
        items.append(_item("Controles pedidos na revisão (9B, teste L3, post hoc)", int(rrc.exists()), 1, "752 chamadas"))
    lp = _log_progress(L / "generation_test_position_dilution_mlx111.log")
    r111 = R / "generation_test_position_dilution_mlx111.jsonl"
    if lp and lp[3] < 600 and lp[0] < lp[1]:
        items.append(_item("Posição e tamanho do contexto, refeito no motor 1.11.0", lp[0], lp[1],
                           "940 chamadas (5 condições)", eta=lp[2], running=True, unit="alvos"))
    else:
        items.append(_item("Posição e tamanho do contexto, refeito no motor 1.11.0", int(r111.exists()), 1, "940 chamadas"))
    for tag, name in (("sonnet55_off", "Claude Sonnet 5.5 sem raciocínio"), ("sonnet55_on", "Claude Sonnet 5.5 com raciocínio"),
                      ("gemini31pro", "Gemini 3.1 Pro (prévia)")):
        items.append(_item(f"{name} (teste L3, batch, post hoc)", int((R / f"generation_test_{tag}.jsonl").exists()), 1,
                           "933 pedidos via Batch API"))
    n_ann, n_lab = len(ann_items("test")), len([l for l in ann_labels("test").values()
                                                 if l.get("success") and l.get("faithful") and l.get("halluc")])
    items.append(_item("Anotação humana cega (teste)", n_lab, max(n_ann, 1) if n_ann else 1,
                       "abrir /annotate?split=test" if n_ann else "após a geração no teste", unit="itens"))
    items.append(_item("Escrita do artigo", 1, 1, "submetido ao OpenReview · prazo estendido para 3/12"))

    try:
        mem = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=5).stdout
        free = re.findall(r"free percentage: (\d+)%", mem)
        free = int(free[0]) if free else None
    except Exception:
        free = None
    return {"items": items, "mem_free": free, "now": time.strftime("%H:%M:%S")}


PAGE = """<!doctype html><html lang="pt"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pipeline progress</title>
<style>
:root{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--track:#e7e5e4;--done:#16a34a;--run:#2563eb;--card:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--track:#44403c;--card:#292524}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.4 -apple-system,system-ui,sans-serif}
h1{font-size:17px;margin:0 0 2px} .sub{color:var(--mut);font-size:12px;margin-bottom:14px}
.row{background:var(--card);border-radius:8px;padding:10px 12px;margin-bottom:8px}
.top{display:flex;justify-content:space-between;gap:8px} .name{font-weight:600}
.pct{font-variant-numeric:tabular-nums;color:var(--mut)}
.bar{height:8px;background:var(--track);border-radius:4px;overflow:hidden;margin:7px 0 4px}
.fill{height:100%;background:var(--done);transition:width .6s}
.running .fill{background:var(--run)} .det{color:var(--mut);font-size:12px}
.tag{font-size:11px;padding:1px 6px;border-radius:9px;background:var(--run);color:#fff;margin-left:6px}
</style></head><body>
<h1>Hybrid Episodic Memory · progresso</h1><div class="sub" id="sub">carregando…</div><div id="list"></div>
<script>
async function tick(){
  try{
    const s=await (await fetch('/status',{cache:'no-store'})).json();
    const done=s.items.filter(i=>i.done>=i.total).length;
    document.getElementById('sub').textContent=`${done}/${s.items.length} etapas concluídas · RAM livre ${s.mem_free??'?'}% · atualizado ${s.now}`;
    document.getElementById('list').innerHTML=s.items.map(i=>{
      const p=Math.min(100,Math.round(100*i.done/Math.max(i.total,1)));
      const cnt=i.total>1?`${i.done.toLocaleString('pt-BR')}/${i.total.toLocaleString('pt-BR')} ${i.unit}`:(p>=100?'feito':'pendente');
      const eta=i.eta!=null?` · faltam ~${i.eta} min`:'';
      return `<div class="row ${i.running?'running':''}"><div class="top"><span class="name">${i.name}${i.running?'<span class="tag">rodando</span>':''}</span><span class="pct">${p}%</span></div>
      <div class="bar"><div class="fill" style="width:${p}%"></div></div><div class="det">${cnt}${eta}${i.detail?' · '+i.detail:''}</div></div>`}).join('');
  }catch(e){document.getElementById('sub').textContent='servidor indisponível'}
}
tick(); setInterval(tick,5000);
</script></body></html>"""


# ------------------------------------------------------------------ blind annotation (human eval)
ANN = ROOT / "experiments/annotation"


def ann_items(split: str) -> list:
    f = ANN / split / "items.json"
    return json.load(open(f)) if f.exists() else []


def ann_labels(split: str) -> dict:
    f = ANN / split / "labels.jsonl"
    out = {}
    if f.exists():
        for l in open(f):
            r = json.loads(l)
            out[r["id"]] = r  # last write wins
    return out


ANN_PAGE = """<!doctype html><html lang="pt"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Blind annotation</title>
<style>
:root{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--card:#fff;--line:#e7e5e4;--acc:#2563eb;--ok:#16a34a}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--card:#292524;--line:#44403c}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,system-ui,sans-serif}
.card{background:var(--card);border-radius:8px;padding:12px;margin-bottom:10px}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);margin:0 0 6px}
pre{white-space:pre-wrap;word-break:break-word;margin:0;font:12px/1.4 ui-monospace,Menlo,monospace}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px;flex-wrap:wrap}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin-bottom:12px}.fill{height:100%;background:var(--ok)}
.q{margin:8px 0}.q b{display:block;margin-bottom:4px}
button{font:inherit;padding:5px 10px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer;margin:2px 4px 2px 0}
button.on{background:var(--acc);border-color:var(--acc);color:#fff} kbd{font-size:11px;color:var(--mut)}
textarea{width:100%;box-sizing:border-box;font:inherit;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px}
.nav button{margin-right:6px}.saved{color:var(--ok);font-size:12px}
</style></head><body>
<div class="top"><b id="pos">…</b><span class="nav"><button onclick="go(-1)">← anterior</button><button onclick="nextTodo()">próximo pendente</button><button onclick="go(1)">seguinte →</button></span></div>
<div class="bar"><div class="fill" id="fill"></div></div>
<div id="item"></div>
<div class="card" id="form"></div>
<script>
const split=new URLSearchParams(location.search).get('split')||'test';
const Q=[
 ['success','1. O plano cumpre a tarefa respeitando a regra oculta?',[['1','sim'],['2','não'],['3','incerto']]],
 ['faithful','2. A explicação é sustentada pelas memórias citadas?',[['q','sim'],['w','parcial'],['e','não / nada citado']]],
 ['halluc','3. Há afirmação inventada (fora das memórias e da tarefa)?',[['a','não'],['s','sim']]]];
let items=[],labels={},i=0,cur={};
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
async function load(){const r=await (await fetch('/ann/data?split='+split)).json();items=r.items;labels=r.labels;nextTodo();}
function nextTodo(){const k=items.findIndex(x=>!complete(labels[x.id]));i=k<0?0:k;show();}
function complete(l){return l&&Q.every(([k])=>l[k]);}
function go(d){i=Math.max(0,Math.min(items.length-1,i+d));show();}
function show(){
 if(!items.length){document.getElementById('item').innerHTML='<div class="card">Nenhum item. Rode scripts/make_annotation.py.</div>';return;}
 const it=items[i]; cur=Object.assign({},labels[it.id]||{});
 const done=items.filter(x=>complete(labels[x.id])).length;
 document.getElementById('pos').textContent=`Item ${i+1}/${items.length} (${it.id}) · ${done} anotados`;
 document.getElementById('fill').style.width=(100*done/items.length)+'%';
 const plan=(it.plan||[]).map((s,n)=>`${n+1}. ${s.action} → ${s.target}`).join('\\n')||'(sem plano válido)';
 document.getElementById('item').innerHTML=`
 <div class="card"><h2>Tarefa</h2><pre>${esc(it.instruction)}\\nCena: ${esc(it.scene)}</pre></div>
 <div class="card"><h2>Objetos percebidos na cena (${(it.scene_objects||[]).length}) · apelido = id real</h2><details><summary>mostrar</summary><pre>${esc((it.scene_objects||[]).join('\\n'))||'(sem lista)'}</pre></details></div>
 <div class="card"><h2>Regra oculta (só avaliação)</h2><pre>${esc(it.hidden_rule)}</pre></div>
 <div class="card"><h2>Plano</h2><pre>${esc(plan)}</pre></div>
 <div class="card"><h2>Explicação</h2><pre>${esc(it.explanation)}</pre></div>
 <div class="card"><h2>Memórias citadas (${it.n_cited})</h2><pre>${esc((it.cited_text||[]).join('\\n'))||'(nenhuma)'}</pre></div>
 ${(it.mentioned_lines||[]).length ? `<div class="card"><h2>Mencionadas na explicação, mas não citadas (${it.mentioned_lines.length}) · estavam no contexto do planejador</h2><pre>${esc(it.mentioned_lines.join('\\n'))}</pre></div>` : ''}`;
 renderForm();
}
function renderForm(){
 document.getElementById('form').innerHTML=Q.map(([k,t,opts])=>`<div class="q"><b>${t}</b>${opts.map(([key,v])=>
  `<button class="${cur[k]===v?'on':''}" onclick="setv('${k}','${v}')">${v} <kbd>${key}</kbd></button>`).join('')}</div>`).join('')+
  `<div class="q"><b>Nota (opcional)</b><textarea id="note" rows="2">${esc(cur.note||'')}</textarea></div>
  <button onclick="save(true)">salvar e seguir <kbd>Enter</kbd></button> <span class="saved" id="saved"></span>`;
}
function setv(k,v){cur[k]=v;renderForm();}
async function save(adv){
 const it=items[i]; cur.note=(document.getElementById('note')||{}).value||''; cur.id=it.id;
 if(!complete(cur)){document.getElementById('saved').textContent='responda as 3 perguntas';return;}
 await fetch('/ann/save?split='+split,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cur)});
 labels[it.id]=Object.assign({},cur); if(adv) nextTodo(); else show();
}
document.addEventListener('keydown',e=>{
 if(e.target.tagName==='TEXTAREA'){if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();save(true);}return;}
 for(const [k,,opts] of Q) for(const [key,v] of opts) if(e.key===key){setv(k,v);return;}
 if(e.key==='Enter')save(true); if(e.key==='ArrowLeft')go(-1); if(e.key==='ArrowRight')go(1);
});
load();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def _split(self) -> str:
        from urllib.parse import parse_qs, urlparse

        sp = parse_qs(urlparse(self.path).query).get("split", ["test"])[0]
        return sp if sp in ("dev", "test") else "test"

    def do_POST(self):
        if self.path.startswith("/ann/save"):
            n = int(self.headers.get("Content-Length", 0))
            r = json.loads(self.rfile.read(n))
            r = {k: r.get(k) for k in ("id", "success", "faithful", "halluc", "note")}
            r["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            d = ANN / self._split()
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "labels.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
            body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        if self.path.startswith("/status"):
            body, ctype = json.dumps(status()).encode(), "application/json"
        elif self.path.startswith("/ann/data"):
            sp = self._split()
            body, ctype = json.dumps({"items": ann_items(sp), "labels": ann_labels(sp)}).encode(), "application/json"
        elif self.path.startswith("/annotate"):
            body, ctype = ANN_PAGE.encode(), "text/html; charset=utf-8"
        else:
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
