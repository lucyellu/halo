# Working on the sepsis entry from PC, phone or the cloud

Three places hold the project. Each has one job.

| Place | Job | Link |
|---|---|---|
| Plan doc | The plan: thesis, eval criteria, day plan, data-source status | https://claude.ai/artifact/63K47gnaLM6f6iZNXuL6aD |
| This repo, branch `work` | Code, configs, the brief and the session handoff | https://github.com/lucyellu/halo-private/tree/work |
| PC (`L:\Projects\white-circle`) | GPU-free local runs, API keys (`assets/keys`, never committed), private MIMIC work | — |

## Start of every session (PC, phone, or claude.ai/code)

1. Pick repo `lucyellu/halo-private`, branch **`work`** (not `main`).
2. `git pull` (PC only; cloud sessions clone fresh).
3. Read `competition/BRIEF.md` → "Where we are". That is the latest handoff.
4. Glance at the plan doc if the task touches scope, eval criteria or the day plan.

## End of every session

1. Update "Where we are" in `competition/BRIEF.md`: done, next steps in order, open questions.
2. Commit and push to `work`. Cloud sessions: push to `work` directly, or open a PR into `work` and merge it from the GitHub app.
3. If the plan changed (status of a data source, day plan, a decision), update the plan doc too. Claude can edit it from any session with the Claude Docs connector.

## Data in the repo

- `competition/sepsis/data/train.jsonl` and `dev73.jsonl`: rendered PhysioNet 2019 charts (CC BY 4.0), copied from the qualia pilot so cloud sessions can rebuild everything.
- `competition/sepsis/data/ch2019-setA.parquet` and `ch2019-setB.parquet`: every hourly row of the 2019 challenge, one file per hospital (40,336 patients, CC BY 4.0). PhysioNet has no bulk download for it, so it is committed. `ch2019-patients.csv` indexes each patient: hospital, length of stay, septic, first labelled hour. No git file may exceed 10 MB (the App drops it).
- Raw downloads go to `data/raw/` (git-ignored). Fetch them on any machine:
  ```bash
  python competition/sepsis/fetch_data.py            # 2012 challenge, eICU demo, MIMIC-IV demo, PMC-Patients
  python competition/sepsis/fetch_data.py --mirror L:/Projects/ai-research/hindsight/data   # PC: copy what's already on disk
  ```
  MIMIC-IV demo stays local: nothing made from it goes in the repo or to an API. PMC-Patients is CC BY-NC-SA, so anything made from it inherits that licence.
- Guidelines (Surviving Sepsis 2021, Sepsis-3, the 2019 challenge paper) are pulled with Firecrawl into `data/guidelines/`. They are copyrighted: cite and quote sparingly, never commit.
- Rebuild the streams (they are git-ignored under `/data/`):
  ```bash
  python competition/sepsis/build_dataset.py train competition/sepsis/data/train.jsonl data/sepsis/streams-train.jsonl
  cp competition/sepsis/data/dev73.jsonl data/sepsis/dev73.jsonl
  ```

## Never commit

- API keys or `.env` (the repo's `.env` is git-ignored; keys live in `L:\Projects\white-circle\assets\keys` on the PC only).
- MIMIC data, or anything generated from it.

This repo becomes public at submission, so treat everything committed as public.
