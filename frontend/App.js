const $ = (id) => document.getElementById(id);
let api = localStorage.getItem("yeroxApi") || "http://localhost:8000";
let history = JSON.parse(sessionStorage.getItem("yeroxChat") || "[]");
let busy = false;

function show(kind, text) {
  const div = document.createElement("div");
  div.className = "msg " + kind;
  if (kind === "assistant") {
    div.innerHTML = DOMPurify.sanitize(marked.parse(text));
    div.querySelectorAll("pre code").forEach((code) => {
      hljs.highlightElement(code);
      const copy = document.createElement("button");
      copy.textContent = "Copy code";
      copy.onclick = async () => {
        await navigator.clipboard.writeText(code.textContent);
        copy.textContent = "Copied";
      };
      code.parentElement.after(copy);
    });
  } else {
    div.textContent = text;
  }
  $("log").append(div);
  div.scrollIntoView();
  return div;
}

function render() {
  $("log").replaceChildren();
  history.forEach((m) => show(m.role, m.content));
}

const save = () => sessionStorage.setItem("yeroxChat", JSON.stringify(history));

async function checkStatus() {
  try {
    const data = await (await fetch(api + "/api/health")).json();
    $("status").textContent = `${data.model}: ${data.ready ? "ready" : "not trained yet"}`;
  } catch {
    $("status").textContent = "Yery 3.5: backend offline";
  }
}

async function send() {
  const text = $("input").value.trim();
  if (!text || busy) return;
  busy = true;
  $("send").disabled = $("new").disabled = true;
  $("input").value = "";
  history.push({ role: "user", content: text });
  show("user", text);
  const loading = show("loading", "Yery is thinking…");
  try {
    const response = await fetch(api + "/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: history.slice(-40) }),
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : "The message was rejected. Try a shorter one.");
    }
    history.push({ role: "assistant", content: data.reply });
    save();
    show("assistant", data.reply);
  } catch (error) {
    history.pop(); // keep failed turns out of the history
    $("input").value = text;
    show("error", error instanceof TypeError ? "Can't reach the backend. Start it, then send again." : error.message);
  }
  loading.remove();
  busy = false;
  $("send").disabled = $("new").disabled = false;
}

$("send").onclick = send;
$("input").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
};
$("new").onclick = () => { history = []; save(); render(); };
$("settings").onclick = () => {
  const url = prompt("Backend URL", api);
  if (url) { api = url.replace(/\/$/, ""); localStorage.setItem("yeroxApi", api); checkStatus(); }
};

render();
checkStatus();
