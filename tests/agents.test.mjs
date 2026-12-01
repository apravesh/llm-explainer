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

test('four products, every row filled, ordered from your machine and on request to the cloud and on its own', () => {
 assert.deepEqual(PRODUCTS.map(p => p.name), ['DeepSeek Harness', 'Claude Cowork', 'Grok Bot', 'Muse']);
 for (const p of PRODUCTS) { for (const [k] of PRODUCT_ROWS) assert.ok(p[k] && p[k].length > 5, `${p.id}.${k}`); assert.ok(p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1); }
 for (let i = 1; i < PRODUCTS.length; i++) { assert.ok(PRODUCTS[i].x >= PRODUCTS[i - 1].x); assert.ok(PRODUCTS[i].y > PRODUCTS[i - 1].y); }
 assert.match(PRODUCTS[0].what, /open-source/); assert.match(PRODUCTS[1].runs, /cloud session/); assert.match(PRODUCTS[2].starts, /schedule, an event/); assert.match(PRODUCTS[3].starts, /proactive/);
});

test('the Agents page has the five sections, honest labels and sources, and is linked from the site', async () => {
 const html = await read('agents.html');
 for (const part of ['IN USE / 01', '01 / RAG', '02 / TOOL CALLS', '03 / AGENTIC HARNESS', '04 / ALWAYS-ON AGENTS', '05 / FOUR PRODUCTS', 'id="rag-lab"', 'id="tool-lab"', 'id="hx-lab"', 'id="pm-map"', 'id="pm-table"', 'retrieval-augmented generation', 'The model learned nothing', 'The same model in a different harness is a different agent', 'persistent session', 'as of November 2026', 'takes no view on which is better', 'No model runs on this page', 'are invented', 'support.claude.com', 'datacamp.com', 'src="src/agents-app.mjs"']) assert.ok(html.includes(part), part);
 for (const m of html.matchAll(/href="#([a-z0-9-]+)"/g)) assert.ok(html.includes(`id="${m[1]}"`), m[1]);
 for (const [, href] of html.matchAll(/href="([^"#:]+\.(?:html|css|svg))(?:#[a-z-]+)?"/g)) await access(new URL('../' + href, import.meta.url));
 const ids = [...html.matchAll(/id="([^"]+)"/g)].map(m => m[1]); assert.equal(new Set(ids).size, ids.length);
 assert.ok(!html.slice(html.indexOf('<main')).includes('—'));
 for (const page of ['index.html', 'what-is-an-llm.html', 'tokenization.html', 'transformer.html', 'vision.html', 'moe.html', 'analytics.html', 'pretraining.html', 'post-training-instruct.html', 'post-training-rl.html', 'glossary.html', 'agents.html'])
  assert.match(await read(page), /<span class="nav-group">In use<\/span><a href="agents\.html"[^>]*>Agents<\/a><span class="nav-group">Reference<\/span>/, page);
 const home = await read('index.html'); assert.match(home, /id="in-use"[\s\S]*class="chapter-link" href="agents\.html"/); assert.ok(home.indexOf('id="training"') < home.indexOf('id="in-use"') && home.indexOf('id="in-use"') < home.indexOf('id="reference"'));
 const g = await read('glossary.html'); for (const part of ['id="term-always-on-agent"', 'agents.html#tools', 'agents.html#harness', 'agents.html#always-on']) assert.ok(g.includes(part), part);
});
