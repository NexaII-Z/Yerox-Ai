// Fails the workflow if the browser model disagrees with PyTorch.
import { readFileSync } from "node:fs";
import { Yery } from "../frontend/yery.mjs";

const read = (f) => readFileSync("export/" + f);
const bin = read("model.bin");
const yery = new Yery(JSON.parse(read("model.json")), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length));
const check = JSON.parse(read("parity.json"));

const ids = yery.encode(check.text);
if (ids.join() !== check.ids.slice(1, -2).join()) throw new Error("Tokenizer mismatch");

const cache = yery.newCache();
let logits;
for (const id of check.ids) logits = yery.step(id, cache);
const worst = Math.max(...check.logits.map((v, i) => Math.abs(v - logits[i])));
if (!(worst < 0.01)) throw new Error("Model mismatch: " + worst);

const answer = await yery.reply([{ role: "user", content: check.text }], () => {});
console.log("Parity OK. Sample reply:", answer);
