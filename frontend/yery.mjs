// Runs Yery 3.5 in the browser: tokenizer plus GPT with a key/value cache.
export class Yery {
  constructor(meta, buffer) {
    this.m = meta;
    this.w = {};
    let offset = 0;
    for (const [name, size] of meta.weights) {
      this.w[name] = new Float32Array(buffer, offset, size);
      offset += size * 4;
    }
    this.rank = new Map(meta.merges.map((p, i) => [p.join(","), i]));
  }

  encode(text) {
    const out = [];
    for (const chunk of text.match(/\s*\S+|\s+/g) || []) {
      let ids = [...new TextEncoder().encode(chunk)];
      for (;;) {
        let best = Infinity;
        for (let i = 0; i + 1 < ids.length; i++) best = Math.min(best, this.rank.get(ids[i] + "," + ids[i + 1]) ?? Infinity);
        if (best === Infinity) break;
        const [a, b] = this.m.merges[best];
        const next = [];
        for (let i = 0; i < ids.length; i++) {
          if (ids[i] === a && ids[i + 1] === b) { next.push(256 + best); i++; } else next.push(ids[i]);
        }
        ids = next;
      }
      out.push(...ids);
    }
    return out;
  }

  decode(ids) {
    const bytes = [];
    const add = (id) => (id < 256 ? bytes.push(id) : this.m.merges[id - 256].forEach(add));
    ids.forEach(add);
    return new TextDecoder().decode(new Uint8Array(bytes));
  }

  linear(name, x, size) {
    const w = this.w[name], n = x.length, y = new Float32Array(size);
    for (let i = 0; i < size; i++) {
      let sum = 0;
      for (let j = 0, k = i * n; j < n; j++, k++) sum += w[k] * x[j];
      y[i] = sum;
    }
    return y;
  }

  norm(name, x) {
    const n = x.length;
    const mean = x.reduce((a, b) => a + b, 0) / n;
    const dev = Math.sqrt(x.reduce((a, b) => a + (b - mean) ** 2, 0) / n + 1e-5);
    return x.map((v, i) => ((v - mean) / dev) * this.w[name + ".weight"][i] + this.w[name + ".bias"][i]);
  }

  newCache() {
    return Array.from({ length: this.m.layers }, () => ({ k: [], v: [] }));
  }

  step(token, cache) {
    const { dim, heads, layers } = this.m, size = dim / heads, pos = cache[0].k.length;
    const tok = this.w["tok.weight"], where = this.w["pos.weight"];
    const x = new Float32Array(dim).map((_, i) => tok[token * dim + i] + where[pos * dim + i]);
    for (let l = 0; l < layers; l++) {
      const p = `blocks.${l}.`, c = cache[l];
      const qkv = this.linear(p + "qkv.weight", this.norm(p + "ln1", x), 3 * dim);
      c.k.push(qkv.slice(dim, 2 * dim));
      c.v.push(qkv.slice(2 * dim));
      const out = new Float32Array(dim);
      for (let h = 0; h < heads; h++) {
        const from = h * size;
        const scores = c.k.map((k) => {
          let s = 0;
          for (let i = from; i < from + size; i++) s += qkv[i] * k[i];
          return s / Math.sqrt(size);
        });
        const top = Math.max(...scores);
        const exp = scores.map((s) => Math.exp(s - top));
        const total = exp.reduce((a, b) => a + b, 0);
        exp.forEach((e, t) => {
          for (let i = from; i < from + size; i++) out[i] += (e / total) * c.v[t][i];
        });
      }
      this.linear(p + "proj.weight", out, dim).forEach((v, i) => (x[i] += v));
      const up = this.linear(p + "up.weight", this.norm(p + "ln2", x), 4 * dim)
        .map((v) => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v ** 3))));
      this.linear(p + "down.weight", up, dim).forEach((v, i) => (x[i] += v));
    }
    return this.linear("tok.weight", this.norm("norm", x), tok.length / dim);
  }

  sample(logits, temperature = 0.7, topK = 40) {
    const best = [...logits.keys()].sort((a, b) => logits[b] - logits[a]).slice(0, topK);
    const p = best.map((i) => Math.exp((logits[i] - logits[best[0]]) / temperature));
    let r = Math.random() * p.reduce((a, b) => a + b, 0);
    return best.find((_, i) => (r -= p[i]) <= 0) ?? best[0];
  }

  async reply(messages, onText, maxNew = 100) {
    const { user, bot, end, block } = this.m;
    let ids = messages.flatMap((m) => [m.role === "user" ? user : bot, ...this.encode(m.content), end]);
    ids.push(bot);
    ids = ids.slice(-(block - maxNew));
    const cache = this.newCache(), made = [];
    let logits;
    for (const id of ids) logits = this.step(id, cache);
    while (made.length < maxNew) {
      const next = this.sample(logits);
      if (next === end || next === user || next === bot) break;
      made.push(next);
      onText(this.decode(made));
      await new Promise((r) => setTimeout(r));
      if (made.length < maxNew) logits = this.step(next, cache);
    }
    return this.decode(made) || "(no reply)";
  }
}
