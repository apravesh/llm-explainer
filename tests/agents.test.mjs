import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile, access} from 'node:fs/promises';
import {DOCS, QUESTIONS, keywords, retrieve, TOOL_STEPS, HARNESS_STEPS, HARNESS_PARTS, PRODUCTS, PRODUCT_ROWS} from '../src/agents-engine.mjs';
const read = name => readFile(new URL('../' + name, import.meta.url), 'utf8');

test('retrieval is a real count of shared words and finds the right passage for every question', () => {
 assert.deepEqual(keywords('How much does it cost to fix a flat tyre?'), ['cost', 'fix', 'flat', 'tyre']);
 assert.deepEqual(keywords('Bikes that have been returned'), ['bike', 'return'], 'plurals and -ed endings are folded');
 const want = {tyre: 'repairs', return: 'returns', sunday: 'hours'};
 for (const q of QUESTIONS) {
  const r = retrieve(q.text);
  assert.equal(r.top[0].doc.id, want[q.id], q.id);
  assert.ok(r.top.length >= 1 && r.top.length <= 2);
  for (const s of r.scored) { const words = new Set(keywords(s.doc.text + ' ' + s.doc.title)); assert.equal(s.score, r.keywords.filter(w => words.has(w)).length); assert.equal(s.score, s.shared.length); }
  assert.ok(r.top.every(t => t.score > 0), 'a passage with no shared word is never pasted');
  assert.ok(q.withDocs && q.without && q.withDocs !== q.without);
 }
 assert.equal(retrieve('zebra').top.length, 0);
 assert.equal(DOCS.length, 6);
});

test('the tool call is one stream: app, user, model request, tool result, model answer', () => {
 assert.deepEqual(TOOL_STEPS.map(s => s.by), ['app', 'user', 'model', 'tool', 'model']);
 const call = JSON.parse(TOOL_STEPS[2].text); assert.equal(call.tool, 'get_weather'); assert.deepEqual(call.arguments, {city: 'Lisbon', day: 'tomorrow'});
 assert.ok(TOOL_STEPS[0].text.includes('get_weather'), 'the tool was offered before it was called');
 const result = JSON.parse(TOOL_STEPS[3].text.replace('Tool result: ', '')); assert.equal(result.chance_of_rain, 0.8);
 assert.match(TOOL_STEPS[4].text, /80%/); assert.match(TOOL_STEPS[4].text, /17 °C/);
});

test('the harness run ends when the model stops asking for tools, and every step names a real part', () => {
 const ids = new Set(HARNESS_PARTS.map(p => p.id));
 for (const s of HARNESS_STEPS) assert.ok(ids.has(s.part), s.part);
 assert.deepEqual(HARNESS_STEPS.map(s => s.turn), [1, 2, 3, 4]);
 assert.match(HARNESS_STEPS.at(-1).model, /^No tool call/);
 for (const id of ['loop', 'tools', 'context', 'permissions', 'log', 'subagents']) assert.ok(ids.has(id), id);
});

test('five products, every row filled; the map separates where it runs from what starts it', () => {
 assert.deepEqual(PRODUCTS.map(p => p.name), ['DeepSeek Harness', 'OpenClaw', 'Claude Cowork', 'Grok Bot', 'Muse']);
 for (const p of PRODUCTS) { for (const [k] of PRODUCT_ROWS) assert.ok(p[k] && p[k].length > 5, `${p.id}.${k}`); assert.ok(p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1); }
 const at = id => PRODUCTS.find(p => p.id === id);
 assert.ok(at('dsh').x < 0.5 && at('dsh').y < 0.5, 'a kit you run yourself, per task');
 assert.ok(at('openclaw').x < 0.5 && at('openclaw').y > 0.5, 'always-on, but on your own machine');
 assert.ok(at('grokbot').x > 0.5 && at('muse').x > 0.5 && at('muse').y > at('grokbot').y && at('grokbot').y > at('cowork').y);
 assert.match(at('dsh').what, /open-source/); assert.match(at('openclaw').what, /host yourself/); assert.match(at('cowork').runs, /cloud session/); assert.match(at('grokbot').starts, /schedule, an event/); assert.match(at('muse').starts, /proactive/);
});

const PAGES = {
 'rag.html': ['IN USE / 01 · RAG', 'The model has never read your documents', 'retrieval-augmented generation', 'id="rag-lab"', 'The model learned nothing', 'Glean', 'NotebookLM', 'Perplexity', 'href="tools.html"'],
 'tools.html': ['IN USE / 02 · TOOL CALLS', 'All it can do is write text', 'Text about an action is not the action', 'id="tool-lab"', 'MCP', 'Connectors', 'href="harness.html"'],
 'harness.html': ['IN USE / 03 · AGENTS', 'Somebody has to keep the work going', 'class="pb-chain"', 'id="hx-lab"', 'The same model in a different harness is a different agent', 'Claude Code', 'DeepSeek Harness', 'Claude Cowork', 'href="always-on.html"'],
 'always-on.html': ['IN USE / 04 · ALWAYS-ON AGENTS', 'An agent only works while you are watching it start', 'persistent session', 'id="pm-map"', 'id="pm-table"', 'OpenClaw', 'Grok Bot', 'Muse', 'dots', 'as of November 2026', 'takes no view on which product is better'],
};
test('each In use page opens with the problem, then the idea, real examples and limits', async () => {
 for (const [file, parts] of Object.entries(PAGES)) {
  const html = await read(file);
  for (const part of [...parts, 'No model runs on this page', 'src="src/agents-app.mjs"', file === 'always-on.html' ? 'id="pm-map"' : 'class="ex-list"', 'class="pb-demo', 'Sources &amp; scope']) assert.ok(html.includes(part), `${file}: ${part}`);
  const order = ['id="problem"', 'id="idea"', 'id="examples"', 'id="limits"', 'id="sources"'].map(x => html.indexOf(x));
  assert.ok(order.every((v, i) => v > 0 && (i === 0 || v > order[i - 1])), `${file}: section order`);
  assert.match(html, /01 \/ THE PROBLEM/); assert.match(html, /02 \/ THE IDEA/); assert.match(html, /03 \/ IN PRACTICE/);
  assert.equal((html.match(/class="here"/g) || []).length, 1, `${file}: one current step in the ladder`);
  assert.equal((html.match(/class="sd-svg"/g) || []).length, 1, `${file}: one system diagram`);
  assert.ok(html.indexOf('id="idea"') < html.indexOf('class="sd-svg"') && html.indexOf('class="sd-svg"') < html.indexOf('id="examples"'), `${file}: the diagram opens the idea section`);
  for (const m of html.matchAll(/href="#([a-z0-9-]+)"/g)) assert.ok(html.includes(`id="${m[1]}"`), `${file}#${m[1]}`);
  for (const [, href] of html.matchAll(/href="([^"#:]+\.(?:html|css|svg))(?:#[a-z0-9-]+)?"/g)) await access(new URL('../' + href, import.meta.url));
  const ids = [...html.matchAll(/id="([^"]+)"/g)].map(m => m[1]); assert.equal(new Set(ids).size, ids.length, file);
  assert.ok(!html.slice(html.indexOf('<main')).includes('—'), file);
 }
});
test('the four pages are in every header and on the home page; the old page redirects', async () => {
 for (const page of ['index.html', 'what-is-an-llm.html', 'tokenization.html', 'transformer.html', 'vision.html', 'moe.html', 'analytics.html', 'pretraining.html', 'post-training-instruct.html', 'post-training-rl.html', 'glossary.html', ...Object.keys(PAGES)])
  assert.match(await read(page), /<span class="nav-group">In use<\/span><a href="rag\.html"[^>]*>RAG<\/a><a href="tools\.html"[^>]*>Tools<\/a><a href="harness\.html"[^>]*>Agents<\/a><a href="always-on\.html"[^>]*>Always-on<\/a><span class="nav-group">Reference<\/span>/, page);
 const home = await read('index.html'), group = home.slice(home.indexOf('id="in-use"'), home.indexOf('id="reference"'));
 assert.deepEqual([...group.matchAll(/class="chapter-link" href="([^"]+)"/g)].map(m => m[1]), Object.keys(PAGES));
 const old = await read('agents.html'); assert.match(old, /http-equiv="refresh" content="0; url=rag\.html"/);
 const g = await read('glossary.html'); for (const part of ['id="term-always-on-agent"', 'href="tools.html"', 'href="harness.html', 'href="always-on.html"', 'href="rag.html"']) assert.ok(g.includes(part), part);
 for (const f of ['glossary.html', 'what-is-an-llm.html', 'index.html']) assert.ok(!(await read(f)).includes('agents.html'), f);
});
test('each system diagram shows the parts that page adds around the model', async () => {
 const want = {'rag.html': ['The app', 'Search index', 'Documents', 'ADDED AROUND THE MODEL', '4 passages + question', 'unchanged'],
  'tools.html': ['The app', 'Weather service', '3 tool call, as text', '4 runs it', '5 result pasted in', 'only writes text'],
  'harness.html': ['THE HARNESS', 'Permission check', 'Tool runner', 'Context', 'Session log', 'final answer'],
  'always-on.html': ['WHAT CAN START IT', 'A schedule', 'An event in an app', 'KEPT BETWEEN RUNS', 'Sign-ins', 'Memory', 'Check', 'asks for approval, reports back']};
 for (const [file, parts] of Object.entries(want)) { const html = await read(file), svg = html.slice(html.indexOf('<svg class="sd-svg"'), html.indexOf('</svg>', html.indexOf('<svg class="sd-svg"'))); for (const part of [...parts, 'odel', 'You']) assert.ok(svg.includes(part), `${file}: ${part}`); }
});
