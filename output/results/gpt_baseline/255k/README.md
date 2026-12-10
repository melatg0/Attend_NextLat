# Plain transformer (GPT) baseline: Manhattan at 255k updates

These are the recovered summary metrics for the next-token-only transformer control. The GPT model uses the same 48-layer, eight-head, width-384 inference backbone as the NextLat and Attend-NextLat Manhattan runs, with seed 1234. It has no auxiliary dynamics predictor.

| Evaluation | Trials/routes | Metric | Result |
|---|---:|---|---:|
| Paired legal detours (forced alternative probability 0.75) | 1,000 | Every turn legal | 87.6% |
| Paired legal detours | 1,000 | Reached destination | 52.9% |
| Ordinary generation | 6,400 | Valid trips | 96.06% |

A legal detour can stop away from the destination or reach the step limit; reaching the destination is reported separately. At the same checkpoint, NextLat scored 88.4% legal detours and 54.9% destination reached, while Attend-NextLat with head share 0.25 scored 85.5% and 56.5%. These are single-training-seed results; the small GPT–NextLat differences should not be presented as a reliable objective advantage.

**Provenance and scope:** Values are transcribed from the previously recovered baseline evaluation summary. The raw evaluation archive and model checkpoint are not included in this commit, and were not independently re-read for this transcription. Sequence-compression scores are omitted because the evaluator's prefix conditioning needs correction before those scores can be used.
