# Emotion vectors and emotion neurons in Marin 32B: results (2026-12-08)

Design and pass rules: `PREREG.md` (written before extraction; deviations at its end).
Raw outputs: `out/phase12.json`, `out/screen.json`, `out/screen_passing.parquet` (and `.csv`),
`out/steer.json`, `out/v6_atlas_windows.json`, `out/vectors.npz` (65 layers x 24 emotions x 5120).

## Summary

| test | result | pre-registered bar | verdict |
|---|---|---|---|
| V1 held-out stories, layer 36 | 54.1% top-1 of 24 (58.2% synonym-lenient); shuffled 95th pct 6.1%; mean AUROC 0.93 | 30%, AUROC 0.85 | pass |
| V2 shown vs mentioned | 19 of 24 (fails: grateful, amused, proud, loving, optimistic) | 18 | pass |
| V3 GoEmotions (human) | 17 of 17 AUROC >= 0.65 (0.70–0.83); top-1 across labels 7.5% (chance 5.9%) | 12 | pass |
| V4 minimal pairs | afraid up in 5/6 (fails: lost on trail), calm down in 6/6 | 5 and 5 | pass |
| V5 geometry | PC1 (43% var) = valence, AUC 1.0; PC2 = arousal, AUC 0.98 | 0.9 / 0.8 | pass |
| Screen | 26,535 sides pass (25,526 distinct); shuffled nulls 0, 0, 0; control L47-N26485 fails | >= 10x null; control fails | pass, with amused and angry void by the 0.1% gate |
| S1 emotion words, direction | 6 of 6 beat random (effect 1.0–3.2 vs random 95th 0.19–0.29) | 5 of 6 | pass |
| S2 preference | effects ~0.01 nats for real and random alike; sign right 2/6, beats random 0/6 | 5/6 and 4/6 | fail |
| S3 neuron sets (top 20 writers) | 6 of 6 beat random same-layer sets (angry void); 23–130% of the direction's effect | most eligible | pass |

Layer choice: validation accuracy peaks at layers 32 and 36 (56.5%, 56.3%); 36 is closer to two-thirds depth.

## Notes

- Positive-valence vectors respond partly to the emotion word itself (all V2 failures are positive).
- On human text each vector ranks its own emotion's comments well, but raw scores are not comparable
  across emotions (top-1 near chance).
- S2 likely failed for design reasons: steering touched only the 2–6 tokens of option A, and the base
  model's A/B preference barely moved under any direction, real or random. Not evidence against the
  vectors; needs a different design.
- S1 "sad" weakens at alpha 0.2 (1.05 at 0.1 -> 0.75 at 0.2): non-monotonic, like the paper's anger result.
- 33 passing neurons already have repo explanations; many fit (e.g. L40-N24516- afraid/scared: "word
  before an emotional or bodily reaction"; L39-N2599- grateful: "before a gratitude word";
  L44-N9568+ lonely; L57-N10940+ proud: "fires on 'pride'").
- Steered continuations are illustrative only (`out/steer.json`, "demo").
