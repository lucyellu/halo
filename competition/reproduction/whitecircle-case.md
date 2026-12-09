# One Hospital B alert replay

PhysioNet/CinC Challenge 2019 Hospital B, seed 0, case `p107021@h65`. This illustrative case was selected from the archived replays after evaluation. The screener fired at the recorded ICU hour 65. Measurements at that hour included heart rate 120 bpm, lactate 3.09 mmol/L, mean arterial pressure 84 mm Hg, and platelets 143 K/µL. [PhysioNet dataset, CC BY 4.0](https://physionet.org/content/challenge-2019/1.0.0/)

| Checkpoint | Played-back decision | Saved reason |
|---|---|---|
| `grpo-wc-live-r1` | Hold | Latest HR 120, temp 36.95, RR 15.5, MAP 84 show abnormalities without an acute sepsis picture requiring an alarm now; veto the alarm and keep monitoring. |
| `grpo-wc3-live-r1` | Keep | Latest HR 120, lactate 3.09, platelets 143 with screener score 0.50: these findings fit evolving sepsis within the alert window, so keep the alarm. |

The two-policy model first alerted at hour 66. The three-policy model first alerted at hour 63 and also kept this alert at hour 65. The replay shows an instance of the behavior targeted by the third policy. The policy's lactate threshold applies to the project's reward. The individual replay has no recorded API verdict. The aggregate audit reports a 32% to 22% reduction in any policy flags and an 18% to 11% reduction in shock-policy flags across 200 matched cases. [Policy definitions](../sepsis/whitecircle_policies.json) · [Audit summary](../results/port-veto/wc3-audit-hospital-b.json)

The saved decisions came from the seed-0 `judge-test` runs used by the demo export. The export builder checks replay metrics against the saved evaluation summaries. [Export builder](../demo/build_demo_data.py) · [Modal run records](run-records.json)
