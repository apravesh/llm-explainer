// Data and small pieces of real arithmetic for the Agents page.
// The shop, its handbook, the weather and the invoices are invented. The model's replies are hand-written
// illustrations. The retrieval scores are real: a plain count of shared words.

export const DOCS = Object.freeze([
 {id: 'returns', title: 'Returns', text: 'Unused items can be returned within 30 days with the receipt. Bikes that have been ridden can be exchanged but not refunded.'},
 {id: 'hours', title: 'Opening hours', text: 'The shop is open Tuesday to Saturday, 9 am to 6 pm. It is closed on Sunday and Monday.'},
 {id: 'repairs', title: 'Repairs', text: 'A basic service costs 45 euros and takes two working days. A flat tyre is fixed while you wait for 12 euros.'},
 {id: 'rentals', title: 'Rentals', text: 'City bikes rent for 18 euros a day. A deposit of 100 euros is held on your card and released when the bike comes back.'},
 {id: 'delivery', title: 'Delivery', text: 'Orders over 80 euros are delivered free within the city. Delivery takes three to five days.'},
 {id: 'test-rides', title: 'Test rides', text: 'Any bike in the shop can be taken for a 20-minute test ride. Bring a photo ID.'},
]);

export const QUESTIONS = Object.freeze([
 {id: 'tyre', text: 'How much does it cost to fix a flat tyre?', withDocs: 'Fixing a flat tyre costs 12 euros, and it is done while you wait.', without: 'I do not have this shop’s prices. A flat tyre repair often costs somewhere between 10 and 25 euros, but you would need to ask them.'},
 {id: 'return', text: 'Can I return a bike I have already ridden?', withDocs: 'Not for a refund. A bike that has been ridden can be exchanged, but not refunded.', without: 'Many shops accept returns within a few weeks, but policies for used bikes differ. I cannot tell you this shop’s rule.'},
 {id: 'sunday', text: 'Is the shop open on Sunday?', withDocs: 'No. The shop is open Tuesday to Saturday, 9 am to 6 pm, and closed on Sunday and Monday.', without: 'I do not know this shop’s opening hours. Many bike shops are closed on Sundays, so it is worth checking.'},
]);

const STOP = new Set('a an and are as at be been but by can do does for have how i in is it much not of on or that the to with while when your you'.split(' '));
const stem = w => w.length > 4 && w.endsWith('ing') ? w.slice(0, -3) : w.length > 4 && w.endsWith('ed') ? w.slice(0, -2) : w.length > 3 && w.endsWith('s') ? w.slice(0, -1) : w;
export const keywords = text => [...new Set(text.toLowerCase().match(/[a-z0-9]+/g).filter(w => !STOP.has(w)).map(stem))];

// Score = how many of the question's words appear in the passage. Real systems compare embeddings instead.
export function retrieve(question, k = 2, docs = DOCS) {
 const q = keywords(question);
 const scored = docs.map((doc, order) => { const words = new Set(keywords(doc.text + ' ' + doc.title)); const shared = q.filter(w => words.has(w)); return {doc, order, shared, score: shared.length}; });
 const ranked = [...scored].sort((a, b) => b.score - a.score || a.order - b.order);
 return {keywords: q, scored, top: ranked.slice(0, k).filter(r => r.score > 0)};
}

// One tool call, as the single stream of text the model reads and continues. `by` says who wrote each part.
export const TOOL_STEPS = Object.freeze([
 {by: 'app', label: 'The app lists the tools', text: 'Tools you can use:\n  get_weather(city, day)   returns the forecast\n  set_reminder(time, text) adds a reminder\nTo use one, reply with JSON only.', note: 'Before you type anything, the app tells the model which tools exist and how to ask for one. The model cannot run them. It can only write text.'},
 {by: 'user', label: 'You ask', text: 'User: Do I need an umbrella in Lisbon tomorrow?', note: 'Your question is added to the text. The model was trained months ago, so it cannot know tomorrow’s weather.'},
 {by: 'model', label: 'The model asks for a tool', text: '{"tool": "get_weather", "arguments": {"city": "Lisbon", "day": "tomorrow"}}', note: 'Instead of an answer, the model writes a tool call: a short, structured request. This is still just predicted text. Nothing has happened yet.'},
 {by: 'tool', label: 'The app runs it', text: 'Tool result: {"forecast": "rain", "chance_of_rain": 0.8, "high_c": 17}', note: 'The app reads the request, calls a real weather service, and pastes the result back into the text. This step happens outside the model.'},
 {by: 'model', label: 'The model answers', text: 'Assistant: Yes, take one. Rain is likely in Lisbon tomorrow (an 80% chance), with a high of 17 °C.', note: 'The model reads everything again, now including the result, and writes the answer from it.'},
]);

// A short agent run. `part` is the piece of the harness doing the work at that step.
export const HARNESS_TASK = 'Rename the files in invoices/ by date and tell me the total.';
export const HARNESS_STEPS = Object.freeze([
 {turn: 1, model: 'list_files("invoices/")', part: 'tools', harness: 'Runs the tool and returns three file names.'},
 {turn: 2, model: 'read_file(...) for each of the three files', part: 'context', harness: 'Returns the contents. The text the model reads is getting long, so older steps are shortened to fit.'},
 {turn: 3, model: 'rename_file("scan1.pdf", "2026-03-04.pdf") and two more', part: 'permissions', harness: 'Renaming changes your files, so it stops and asks you first. You approve.'},
 {turn: 4, model: 'No tool call: “Renamed 3 invoices. The total is 1,240 euros.”', part: 'log', harness: 'No tool was asked for, so the loop ends. Every step is saved, so the session can be reopened later.'},
]);
export const HARNESS_PARTS = Object.freeze([
 {id: 'loop', name: 'The loop', what: 'Calls the model, runs what it asks for, feeds the result back, and repeats until the model stops asking.'},
 {id: 'tools', name: 'Tools', what: 'The actions on offer: read a file, run a command, search, open a web page.'},
 {id: 'context', name: 'Context', what: 'Decides what text the model sees each turn, and shortens old steps when it gets too long.'},
 {id: 'permissions', name: 'Permissions and sandbox', what: 'Limits what can run and where, and asks you before risky actions.'},
 {id: 'log', name: 'Session log', what: 'A record of every step, so work can be resumed, reviewed or replayed.'},
 {id: 'subagents', name: 'Sub-agents', what: 'Fresh copies of the loop for side tasks, so the main one stays focused.'},
]);

// Five products, as documented in November 2026. `x`: 0 = your machine, 1 = the maker's cloud. `y`: 0 = starts when you ask, 1 = starts on its own.
export const PRODUCTS = Object.freeze([
 {id: 'dsh', name: 'DeepSeek Harness', maker: 'DeepSeek', x: 0.1, y: 0.1,
  what: 'An open-source toolkit for building agents. Every part, including the model, the tools and the loop itself, is a plugin you can swap. It works with DeepSeek, Anthropic, OpenAI or local models.',
  who: 'Developers building their own agents', runs: 'On your own machine. Sessions are stored locally by default.', starts: 'You, for each task.',
  keeps: 'An event log for each session, which can be resumed, forked or replayed.', control: 'A sandbox and permission presets that you configure.'},
 {id: 'openclaw', name: 'OpenClaw', maker: 'Open-source project', x: 0.1, y: 0.8,
  what: 'An open-source personal agent that you host yourself. It connects a model of your choice, such as Claude, GPT or a local model, to your files, terminal and browser, and you talk to it through chat apps such as WhatsApp or Telegram.',
  who: 'People who want an always-on assistant on hardware they control', runs: 'On your own computer, or a server you rent. It runs continuously.', starts: 'You, by sending it a chat message, and routines it runs by itself, such as a morning briefing.',
  keeps: 'Its memory of earlier conversations and its files, all on your machine.', control: 'Whatever you set up. It has the access of the machine it runs on, so securing it is your job.'},
 {id: 'cowork', name: 'Claude Cowork', maker: 'Anthropic', x: 0.62, y: 0.38,
  what: 'The agent mode of the Claude app. You describe an outcome and it plans and carries out the steps, with sub-agents for larger jobs.',
  who: 'Anyone working with documents, files and research', runs: 'In a cloud session. It reaches your files and browser through the desktop app when a task needs them.', starts: 'You, or a task you scheduled.',
  keeps: 'Sessions and files, saved to your account. Work continues when your laptop is closed.', control: 'Approval modes (ask each time, an automatic check, or no pauses) and a permission for each connected tool.'},
 {id: 'grokbot', name: 'Grok Bot', maker: 'xAI, built with Cursor', x: 0.9, y: 0.72,
  what: 'A team of named, always-on agents, in beta since August 2026. Bots can message each other and hand work over.',
  who: 'Standing work by role, alone or in a team', runs: 'On its own persistent cloud computer, with a desktop, files and a terminal.', starts: 'You, a schedule, an event in another app (a new Slack thread, a GitHub pull request), or another bot.',
  keeps: 'The cloud computer’s files and sign-ins, shared by your bots, and a team memory.', control: 'A second AI reviews each action and allows it, blocks it or asks you. You can add rules in plain language.'},
 {id: 'muse', name: 'Muse', maker: 'Meta', x: 0.9, y: 0.92,
  what: 'A personal agent, launched in September 2026. It learns from your conversations and comes back with ideas and follow-ups on your goals.',
  who: 'Personal tasks and long-term goals', runs: 'On a dedicated virtual machine in Meta’s cloud, with its own browser.', starts: 'You, and the agent itself: it is proactive.',
  keeps: 'Logged-in sites, files and work in progress, plus what it has learned about you.', control: 'You approve actions such as sending an email or buying something. It keeps a record of what it did.'},
]);
export const PRODUCT_ROWS = Object.freeze([['what', 'What it is'], ['who', 'Made for'], ['runs', 'Where it runs'], ['starts', 'What starts the work'], ['keeps', 'What it keeps between runs'], ['control', 'How you stay in control']]);
