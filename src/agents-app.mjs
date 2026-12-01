// The four "In use" pages (RAG, Tool calls, Agents, Always-on): one small lab each. Everything shown is hand-written or simple counting; no model is run.
import {DOCS, QUESTIONS, retrieve, TOOL_STEPS, HARNESS_TASK, HARNESS_STEPS, HARNESS_PARTS, PRODUCTS, PRODUCT_ROWS} from './agents-engine.mjs';

const $ = s => document.querySelector(s), esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const state = {question: 0, rag: true, tool: 0, turn: 0, product: null};

/* ---------- 01 RAG ---------- */
function renderRag() {
 const q = QUESTIONS[state.question], r = retrieve(q.text), top = new Set(r.top.map(t => t.doc.id)), max = Math.max(1, ...r.scored.map(s => s.score));
 $('#rag-questions').innerHTML = QUESTIONS.map((x, i) => `<button type="button" data-q="${i}" aria-pressed="${i === state.question}">${esc(x.text)}</button>`).join('');
 document.querySelectorAll('#rag-mode button').forEach(b => b.setAttribute('aria-pressed', String((b.dataset.rag === 'on') === state.rag)));
 $('#rag-docs').innerHTML = DOCS.map(d => { const s = r.scored.find(x => x.doc.id === d.id), on = state.rag && top.has(d.id);
  return `<div class="rag-doc${on ? ' on' : ''}${state.rag ? '' : ' idle'}"><b>${esc(d.title)}</b><span>${esc(d.text)}</span><div class="rag-score" title="${s.shared.length ? 'shared words: ' + esc(s.shared.join(', ')) : 'no shared words'}"><i style="width:${state.rag ? s.score / max * 100 : 0}%"></i></div><small>${state.rag ? `${s.score} shared word${s.score === 1 ? '' : 's'}${on ? ' · picked' : ''}` : 'not searched'}</small></div>`; }).join('');
 const pasted = state.rag ? r.top.map(t => `<span class="by-tool">${esc(t.doc.title)}: ${esc(t.doc.text)}</span>`).join('\n') : '';
 $('#rag-prompt').innerHTML = (state.rag ? `<span class="by-app">Answer using only the notes below.</span>\n${pasted}\n\n` : '') + `<span class="by-user">Question: ${esc(q.text)}</span>\n<span class="by-model">Answer: ${esc(state.rag ? q.withDocs : q.without)}</span>`;
 $('#rag-result').textContent = state.rag ? `The app looked for the question’s words (${r.keywords.join(', ')}) in six passages and pasted the best ${r.top.length === 1 ? 'match' : 'two'} above the question. The model answers from ${r.top.length === 1 ? 'it' : 'them'}${r.top.length > 1 && r.top[1].score < r.top[0].score ? ', and ignores the one that is beside the point' : ''}.`
  : 'With retrieval off, the model sees only the question. It was never trained on this shop’s handbook, so the best it can do is a general guess.';
}

/* ---------- 02 Tool calls ---------- */
function renderTool() {
 const n = state.tool, WHO = {app: 'added by the app', user: 'your words', model: 'written by the model', tool: 'tool result pasted in'};
 $('#tool-flow').innerHTML = TOOL_STEPS.map((s, i) => `<span class="flow-step${i === n ? ' now' : i < n ? ' done' : ''}">${i + 1} · ${esc(s.label)}</span>`).join('');
 $('#tool-stream').innerHTML = TOOL_STEPS.slice(0, n + 1).map((s, i) => `<span class="by-${s.by}${i === n ? ' fresh' : ''}">${esc(s.text)}</span>`).join('\n\n');
 $('#tool-note').innerHTML = `<b>${esc(TOOL_STEPS[n].label)}.</b> ${esc(TOOL_STEPS[n].note)}`;
 $('#tool-outside').classList.toggle('on', TOOL_STEPS[n].by === 'tool');
 $('#tool-key').innerHTML = Object.entries(WHO).map(([k, v]) => `<span><i class="by-${k}"></i>${v}</span>`).join('');
 $('#tool-back').disabled = n === 0; $('#tool-next').disabled = n === TOOL_STEPS.length - 1;
}

/* ---------- 03 Harness ---------- */
function renderHarness() {
 const t = state.turn, step = t ? HARNESS_STEPS[t - 1] : null, active = step ? new Set(['loop', step.part]) : new Set();
 $('#hx-parts').innerHTML = HARNESS_PARTS.map(p => `<div class="hx-part${active.has(p.id) ? ' on' : ''}" data-part="${p.id}"><b>${esc(p.name)}</b><span>${esc(p.what)}</span></div>`).join('');
 $('#hx-model').classList.toggle('on', !!step);
 $('#hx-trace').innerHTML = `<li class="hx-task"><span>YOU</span>${esc(HARNESS_TASK)}</li>` + HARNESS_STEPS.slice(0, t).map((s, i) => `<li class="${i === t - 1 ? 'now' : ''}"><span>TURN ${s.turn}</span><p><b>Model:</b> ${esc(s.model)}</p><p><b>Harness:</b> ${esc(s.harness)}</p></li>`).join('');
 $('#hx-result').textContent = !step ? 'You give the task once. Press “Next turn” to watch the loop run.'
  : t === HARNESS_STEPS.length ? `Done after ${t} turns. You wrote one message; the harness called the model ${t} times and ran every tool in between.`
  : `Turn ${t} of ${HARNESS_STEPS.length}. The model decides the step; the harness does it and hands back the result.`;
 $('#hx-back').disabled = t === 0; $('#hx-next').disabled = t === HARNESS_STEPS.length;
}

/* ---------- 05 Products ---------- */
function renderProducts() {
 const W = 520, H = 330, L = 70, R = 30, T = 30, B = 56, px = x => L + x * (W - L - R), py = y => H - B - y * (H - T - B);
 $('#pm-map').innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="The five products placed by where they run and by what starts their work">
<rect class="pm-area" x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" rx="10"/>
<text class="pm-axis" x="${L}" y="${H - 30}">YOUR OWN MACHINE</text><text class="pm-axis" x="${W - R}" y="${H - 30}" text-anchor="end">THE MAKER’S CLOUD COMPUTER</text><text class="pm-axis soft" x="${(L + W - R) / 2}" y="${H - 10}" text-anchor="middle">where the agent runs →</text>
<text class="pm-axis" transform="translate(${L - 14} ${H - B}) rotate(-90)">STARTS WHEN YOU ASK</text><text class="pm-axis" transform="translate(${L - 14} ${T}) rotate(-90)" text-anchor="end">STARTS ON ITS OWN</text><text class="pm-axis soft" transform="translate(${L - 44} ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">what starts the work →</text>
${PRODUCTS.map(p => { const x = px(p.x), y = py(p.y), left = p.x > 0.5; return `<g class="pm-dot${state.product === p.id ? ' on' : ''}" data-product="${p.id}" tabindex="0" role="button" aria-label="${esc(p.name)}"><circle cx="${x}" cy="${y}" r="9"/><text x="${left ? x - 15 : x + 15}" y="${y + 4}" text-anchor="${left ? 'end' : 'start'}">${esc(p.name)}</text></g>`; }).join('')}</svg>`;
 $('#pm-table').innerHTML = `<div class="pm-row head" role="row"><span role="columnheader"></span>${PRODUCTS.map(p => `<span role="columnheader" data-product="${p.id}" class="${state.product === p.id ? 'on' : ''}"><b>${esc(p.name)}</b><small>${esc(p.maker)}</small></span>`).join('')}</div>`
  + PRODUCT_ROWS.map(([k, label]) => `<div class="pm-row" role="row"><span role="rowheader">${label}</span>${PRODUCTS.map(p => `<span role="cell" data-product="${p.id}" class="${state.product === p.id ? 'on' : ''}">${esc(p[k])}</span>`).join('')}</div>`).join('');
}

function mount() {
 if ($('#rag-lab')) { renderRag();
 $('#rag-lab').addEventListener('click', e => { const q = e.target.closest('[data-q]'), m = e.target.closest('[data-rag]'); if (q) state.question = Number(q.dataset.q); else if (m) state.rag = m.dataset.rag === 'on'; else return; renderRag(); }); }
 if ($('#tool-lab')) { renderTool();
 $('#tool-lab').addEventListener('click', e => { const b = e.target.closest('button[data-step]'); if (!b) return; state.tool = Math.min(TOOL_STEPS.length - 1, Math.max(0, state.tool + Number(b.dataset.step))); renderTool(); }); }
 if ($('#hx-lab')) { renderHarness();
 $('#hx-lab').addEventListener('click', e => { const b = e.target.closest('button[data-step]'); if (!b) return; state.turn = b.dataset.step === '0' ? 0 : Math.min(HARNESS_STEPS.length, Math.max(0, state.turn + Number(b.dataset.step))); renderHarness(); }); }
 if (!$('#pm-map')) return;
 renderProducts();
 const pick = id => { if (state.product !== id) { state.product = id; renderProducts(); } };
 for (const host of [$('#pm-map'), $('#pm-table')]) {
  host.addEventListener('pointerover', e => { const el = e.target.closest('[data-product]'); if (el) pick(el.dataset.product); });
  host.addEventListener('pointerleave', () => pick(null));
  host.addEventListener('focusin', e => { const el = e.target.closest('[data-product]'); if (el) pick(el.dataset.product); });
 }
}
mount();
