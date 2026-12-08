// node --experimental-strip-types golden_check.mjs <demo-data dir>: prompt.ts must reproduce every golden prompt byte for byte.
import { readFileSync } from "node:fs";
import { renderPromptText, renderStayMessages } from "./prompt.ts";

const dir = process.argv[2];
const golden = JSON.parse(readFileSync(`${dir}/golden-prompts.json`, "utf8"));
let bad = 0;
for (const g of golden) {
  const [pid, h] = g.case_id.split("@h");
  const p = JSON.parse(readFileSync(`${dir}/patients/${pid}.json`, "utf8"));
  const msgs = renderStayMessages(p, Number(h));
  const text = renderPromptText(msgs);
  if (text !== g.text || JSON.stringify(msgs) !== JSON.stringify(g.messages)) {
    bad++;
    let i = 0;
    while (text[i] === g.text[i]) i++;
    console.log(`MISMATCH ${g.case_id} at char ${i}:\n  ts: ${JSON.stringify(text.slice(i - 40, i + 40))}\n  py: ${JSON.stringify(g.text.slice(i - 40, i + 40))}`);
  }
}
console.log(`${golden.length - bad}/${golden.length} golden prompts identical`);
process.exit(bad ? 1 : 0);
