const $ = (id) => document.getElementById(id);
const read = (key, fallback) => {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
};
const write = (key, value) => {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage full or blocked */ }
};
const ideas = ["Hello! Who are you?", "Give me a tip for studying", "What is a Python list?", "Tell me something about space"];
let chats = read("yeroxChats", []);
const settings = read("yeroxSettings", { temp: 0.7, len: 80 });
let current = chats[0] || null;
let yery = null, busy = false, stopped = false;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(label, onClick, className) {
  const b = el("button", className, label);
  b.onclick = onClick;
  return b;
}

async function copy(text, b) {
  try { await navigator.clipboard.writeText(text); b.textContent = "Copied"; }
  catch { b.textContent = "Copy failed"; }
}

function markdown(node, text) {
  if (!window.marked || !window.DOMPurify) { node.textContent = text; return; }
  node.innerHTML = DOMPurify.sanitize(marked.parse(text));
  node.querySelectorAll("pre code").forEach((code) => {
    window.hljs?.highlightElement(code);
    const b = button("Copy code", () => copy(code.textContent, b));
    code.parentElement.after(b);
  });
}

function renderChats() {
  const query = $("search").value.toLowerCase();
  $("chats").replaceChildren(...chats.filter((c) => c.title.toLowerCase().includes(query)).map((c) => {
    const row = el("div", "chat" + (c === current ? " active" : ""));
    const open = button(c.title, () => {
      if (busy) return;
      current = c;
      document.body.classList.remove("open");
      render();
    }, "title");
    const remove = button("✕", () => {
      if (busy || !confirm("Delete this chat?")) return;
      chats = chats.filter((x) => x !== c);
      if (current === c) current = null;
      write("yeroxChats", chats);
      render();
    });
    remove.setAttribute("aria-label", "Delete " + c.title);
    row.append(open, remove);
    return row;
  }));
}

function addMessage(message, isLast) {
  const wrap = el("div", "msg " + message.role);
  const body = el("div", "body");
  if (message.role === "assistant") markdown(body, message.content);
  else body.textContent = message.content;
  const actions = el("div", "actions");
  const copyButton = button("Copy", () => copy(message.content, copyButton));
  actions.append(copyButton);
  if (message.role === "assistant" && isLast) {
    actions.append(button("Try again", () => {
      if (busy || !yery) return;
      current.messages.pop();
      answer();
    }));
  }
  wrap.append(body, actions);
  $("log").append(wrap);
}

function render() {
  $("log").replaceChildren();
  if (current) {
    current.messages.forEach((m, i) => addMessage(m, i === current.messages.length - 1));
  } else {
    const empty = el("div", "empty");
    const grid = el("div", "ideas");
    grid.append(...ideas.map((text) => button(text, () => { $("input").value = text; send(); })));
    empty.append(el("h2", "", "What should we talk about?"), grid);
    $("log").append(empty);
  }
  $("log").scrollTop = $("log").scrollHeight;
  renderChats();
}

function setBusy(value) {
  busy = value;
  $("send").textContent = value ? "Stop" : "Send";
  $("send").disabled = !yery;
}

async function answer() {
  const chat = current;
  stopped = false;
  setBusy(true);
  render();
  const wrap = el("div", "msg assistant");
  const body = el("div", "body thinking", "Thinking…");
  wrap.append(body);
  $("log").append(wrap);
  $("log").scrollTop = $("log").scrollHeight;
  await new Promise((r) => setTimeout(r, 30));
  let text = "";
  try {
    yery.sample = (logits) => Object.getPrototypeOf(yery).sample.call(yery, logits, settings.temp);
    text = await yery.reply(chat.messages, (partial) => {
      if (stopped) throw new Error("stopped");
      text = partial;
      body.className = "body";
      body.textContent = partial;
      $("log").scrollTop = $("log").scrollHeight;
    }, settings.len);
  } catch (error) {
    if (!stopped) text = "Couldn't generate a reply: " + error.message;
  }
  chat.messages.push({ role: "assistant", content: text || "(stopped)" });
  write("yeroxChats", chats);
  setBusy(false);
  render();
}

function send() {
  const text = $("input").value.trim();
  if (!text || !yery || busy) return;
  if (!current) {
    current = { title: text.slice(0, 40), messages: [] };
    chats.unshift(current);
  }
  current.messages.push({ role: "user", content: text });
  $("input").value = "";
  $("input").style.height = "auto";
  write("yeroxChats", chats);
  answer();
}

async function load() {
  setBusy(false);
  try {
    const { Yery } = await import("./yery.mjs");
    const get = async (file) => {
      const response = await fetch(file, { cache: "no-cache" });
      if (!response.ok) throw new Error(file);
      return response;
    };
    const [meta, bin] = await Promise.all([
      get("model.json").then((r) => r.json()),
      get("model.bin").then((r) => r.arrayBuffer()),
    ]);
    yery = new Yery(meta, bin);
    $("status").textContent = "Ready, running on your device";
  } catch {
    $("status").textContent = "No model found. Run Train Yery, then reload.";
  }
  setBusy(false);
}

$("send").onclick = () => (busy ? (stopped = true) : send());
$("input").oninput = (e) => {
  e.target.style.height = "auto";
  e.target.style.height = e.target.scrollHeight + "px";
};
$("input").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
};
$("new").onclick = () => {
  if (busy) return;
  current = null;
  document.body.classList.remove("open");
  render();
};
$("menu").onclick = () => document.body.classList.add("open");
$("shade").onclick = () => document.body.classList.remove("open");
$("search").oninput = renderChats;
$("export").onclick = () => {
  if (!current) return;
  const link = el("a");
  link.href = URL.createObjectURL(new Blob([current.messages.map((m) => `${m.role}: ${m.content}`).join("\n\n")]));
  link.download = "yery-chat.txt";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
for (const key of ["temp", "len"]) {
  $(key).value = settings[key];
  $(key + "Out").textContent = settings[key];
  $(key).oninput = () => {
    settings[key] = Number($(key).value);
    $(key + "Out").textContent = settings[key];
    write("yeroxSettings", settings);
  };
}
$("settings").onclick = () => $("dialog").showModal();
$("close").onclick = () => $("dialog").close();
$("clear").onclick = () => {
  if (busy || !confirm("Delete all chats?")) return;
  chats = [];
  current = null;
  write("yeroxChats", chats);
  $("dialog").close();
  render();
};
render();
load();
