// Veto prompt for the demo app: a TypeScript port of judge_eval.render_stay_prompts + render_prompt_text
// (gpt-oss-multiturn template) + PREFIX + p_veto_from_logprobs. golden_check.mjs proves it byte-identical
// to the Python on demo-data/golden-prompts.json. Input is one demo-data/patients/<pid>.json file.

export const PREFIX = '{"decision": "';
export const TAU = 0.5;
export const WINDOW_H = 24;

export const SYSTEM = `You are the ICU physician covering this patient right now, at the last hour shown. You see only the
chart below: bedside vital signs and lab results, timed in hours since ICU admission. There are no notes, medication
lists or culture results.`;

const task = (score: string) => `An hourly sepsis screener (LightGBM on chart values, rolling stats and path signatures) has raised a sepsis
alarm for this patient: risk score ${score}, alarm threshold 0.50. Keep the alarm, or veto it. Veto only
when the chart shows that sepsis has not started in the last few hours and is unlikely to start within the next 12
hours: a missed sepsis costs far more than a false alarm.

Answer with one JSON object only, no other text: {"decision": "alarm" to keep it or "hold" to veto it, "reason": one or
two sentences citing the chart values behind the decision}.`;

export const VITALS_CHART: [string, string][] = [
  ["HR", "HR"], ["O2Sat", "SpO2"], ["Temp", "Temp C"], ["SBP", "SBP"],
  ["MAP", "MAP"], ["DBP", "DBP"], ["Resp", "RR"], ["FiO2", "FiO2"],
];

// [column, chart name, unit, normal low, normal high]
export const LABS_CHART: [string, string, string, number, number][] = [
  ["BaseExcess", "Base excess", "mmol/L", -3, 3],
  ["HCO3", "Bicarbonate", "mmol/L", 22, 29],
  ["pH", "pH", "", 7.35, 7.45],
  ["PaCO2", "pCO2", "mmHg", 35, 45],
  ["SaO2", "SaO2", "%", 94, 100],
  ["AST", "AST", "U/L", 0, 40],
  ["BUN", "Urea nitrogen", "mg/dL", 7, 20],
  ["Alkalinephos", "Alkaline phosphatase", "U/L", 40, 130],
  ["Calcium", "Calcium", "mg/dL", 8.5, 10.5],
  ["Chloride", "Chloride", "mmol/L", 96, 108],
  ["Creatinine", "Creatinine", "mg/dL", 0.5, 1.2],
  ["Bilirubin_direct", "Bilirubin, direct", "mg/dL", 0, 0.3],
  ["Glucose", "Glucose", "mg/dL", 70, 140],
  ["Lactate", "Lactate", "mmol/L", 0.5, 2.0],
  ["Magnesium", "Magnesium", "mg/dL", 1.6, 2.6],
  ["Phosphate", "Phosphate", "mg/dL", 2.5, 4.5],
  ["Potassium", "Potassium", "mmol/L", 3.5, 5.1],
  ["Bilirubin_total", "Bilirubin, total", "mg/dL", 0.1, 1.2],
  ["TroponinI", "Troponin I", "ng/mL", 0, 0.04],
  ["Hct", "Hematocrit", "%", 36, 50],
  ["Hgb", "Hemoglobin", "g/dL", 12, 17],
  ["PTT", "PTT", "s", 25, 36],
  ["WBC", "White blood cells", "K/uL", 4, 12],
  ["Fibrinogen", "Fibrinogen", "mg/dL", 200, 400],
  ["Platelets", "Platelet count", "K/uL", 150, 400],
];

export interface Patient {
  pid: string;
  age: number;
  sex: "M" | "F";
  hour: number[]; // ICULOS per row
  score: number[]; // screener risk per row (4 dp)
  vars: Record<string, (number | null)[]>; // chart values per row, already 2-dp
  decisions?: Record<string, { s: string }>; // alarm hours -> exact 2-dp score string
}
export type Message = { role: "system" | "user"; content: string };

// Python f"{x:.2f}".rstrip("0").rstrip("."); values in patients/*.json are already 2-dp, so toFixed has no tie cases.
export const fmt = (x: number) => x.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");

const pad3 = (h: number) => String(h).padStart(3, "0");

/** Chat messages for the alarm the screener raised at ICU hour `cut` (any row of the stay may be used). */
export function renderStayMessages(p: Patient, cut: number, scoreOverride?: number): Message[] {
  const j = p.hour.indexOf(cut);
  if (j < 0) throw new Error(`hour ${cut} not in stay ${p.pid}`);
  const band = p.age < 90 ? `${Math.floor(p.age / 10) * 10}s` : "90+";
  const lines: string[] = [];
  for (let i = 0; i <= j; i++) {
    const h = p.hour[i];
    if (!(h > cut - WINDOW_H)) continue; // searchsorted(hours, cut - 24, side="right")
    if ((cut - h) % 2 === 0) {
      for (const [col, name] of VITALS_CHART) {
        const v = p.vars[col]?.[i];
        if (v != null) lines.push(`+${pad3(h)}:00  VITAL ${name} ${fmt(v)}`);
      }
    }
    for (const [col, name, unit, lo, hi] of LABS_CHART) {
      const v = p.vars[col]?.[i];
      if (v == null) continue;
      const flag = lo <= v && v <= hi ? "" : " (abnormal)";
      lines.push(`+${pad3(h)}:00  LAB   ${name} ${fmt(v)}${unit ? " " + unit : ""}${flag}`);
    }
  }
  const head =
    `Patient: ${p.sex}, age band ${band}\nAdmission: ICU\nChart shown: the ` +
    `${Math.min(cut, WINDOW_H)} hours up to hour ${cut} of the ICU stay (times are hours since ICU admission)`;
  const chart = head + "\n\n" + lines.join("\n");
  const score = scoreOverride != null ? scoreOverride.toFixed(2) : (p.decisions?.[String(cut)]?.s ?? p.score[j].toFixed(2));
  return [
    { role: "system", content: SYSTEM },
    { role: "user", content: `${task(score)}\n\n<chart>\n${chart}\n</chart>` },
  ];
}

/** Rendered completion prompt, exactly what the model saw in judge_eval (ends with PREFIX). */
export function renderPromptText(messages: Message[]): string {
  return (
    messages.map((m) => `<|start|>${m.role}<|message|>${m.content}<|end|>`).join("") +
    "<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>" +
    PREFIX
  );
}

/** P(hold) / (P(hold) + P(alarm)) over the first generated token's top logprobs. */
export function pVetoFromTop(top: Record<string, number>): number | null {
  let hold = 0, alarm = 0;
  for (const [tok, lp] of Object.entries(top)) {
    const w = tok.trim();
    if (w && "hold".startsWith(w)) hold += Math.exp(lp);
    else if (w && "alarm".startsWith(w)) alarm += Math.exp(lp);
  }
  return hold + alarm ? hold / (hold + alarm) : null;
}
