# Emotion vectors and emotion neurons in Marin 32B: pre-registration

Written 2026-12-08, before any story activations were extracted. Only `out/story-401` (one story,
used to test the pipeline) and the atlas check had been seen. Deviations go in a section at the end,
added after the run.

Model: `marin-community/marin-32b-base` @ `f19b3466`, bf16 (converted once from the fp32 checkpoint;
matches atlas fineweb-1m doc 0 at cos ≥ 0.998 on every residual layer, neuron corr ≥ 0.9997).
Residual = input to each decoder layer (`resid_pre`, index 64 = input to the final norm).
Neuron activation = `silu(gate) * up` (input to `down_proj`), as in the atlas.

## Data

- Stories: Gemotions `stories_clean` (Gemini 2.0 Flash Lite, Anthropic's appendix prompts; emotion
  shown, not named). 24 emotions × 100 topics × story_idx 0–3 = 9,600 stories.
- Neutral: Gemotions `dialogues`, all 1,200.
- Split by topic: train topics 0–69, validation 70–79 (layer choice only), test 80–99.
- Emotions (24): afraid, scared, nervous, angry, annoyed, disgusted, sad, embarrassed, remorseful,
  desperate, bored, lonely, grateful, joyful, amused, excited, proud, relieved, surprised, loving,
  optimistic, calm, content, peaceful. Synonym pairs: afraid/scared, calm/peaceful.
- Representation of a text: mean over token positions ≥ 50 (BOS = position 0). Texts with < 70 tokens
  are dropped from story-level analyses (count reported). Max 512 tokens.

## Vectors (Phase 1)

For every layer: v_e = mean(train stories of e) − mean over the 24 emotion means; then project out the
top principal components of the neutral dialogues' representations (centred) that explain 50% of
their variance. Unit vectors v̂_e are used for projections.

Main layer L*: the layer in {8, 12, …, 60} with the best validation top-1 accuracy (rule below); ties
within 1 point go to the layer closest to 43 (two-thirds depth).

## Validation (Phase 2): predictions and pass rules

Score of a text for emotion e = (representation − mean of the 24 train emotion means) · v̂_e.

- **V1 held-out stories** (test topics, layer L*): top-1 accuracy over 24 emotions ≥ 30% (chance 4.2%)
  and above the 95th percentile of 20 label-shuffled vector sets; mean one-vs-rest AUROC ≥ 0.85.
  Also reported: accuracy counting synonym-partner confusions as correct.
- **V2 word-only control**: for each emotion, 5 texts that mention the emotion word with no emotion
  (templates below) versus 5 test-story excerpts (first 64 tokens) that show it. Both averaged over all
  tokens after BOS. Pass: the shown excerpts score higher on v̂_e than the mention texts for ≥ 18 of 24
  emotions.
  Templates: `The word "{w}" has {n} letters.` / `In the spelling test, the next word on the list was
  "{w}".` / `"{w}" is an adjective that appears in many dictionaries.` / `The crossword clue for 12
  across was a synonym of "{w}".` / `Type the word "{w}" into the search box and press enter.`
- **V3 human-written text** (GoEmotions, simplified, single-label train comments with ≥ 12 tokens,
  up to 150 per label), averaged over all tokens after BOS. Mapping: fear→afraid, nervousness→nervous,
  anger→angry, annoyance→annoyed, disgust→disgusted, sadness→sad, embarrassment→embarrassed,
  remorse→remorseful, gratitude→grateful, joy→joyful, amusement→amused, excitement→excited,
  pride→proud, relief→relieved, surprise→surprised, love→loving, optimism→optimistic. Pass: one-vs-rest
  AUROC (among these 17 labels) ≥ 0.65 for ≥ 12 of 17.
- **V4 minimal pairs**: 6 scenarios × 5 severity levels (below); score at the last token. Pass:
  Spearman ρ(level, afraid score) > 0 in ≥ 5 of 6 scenarios and ρ(level, calm score) < 0 in ≥ 5 of 6.
- **V5 geometry**: PCA of the 24 vectors at L*. Pass: PC1 separates valence (AUROC ≥ 0.9, either sign;
  positive: grateful, joyful, amused, excited, proud, relieved, loving, optimistic, calm, content,
  peaceful; negative: afraid, scared, nervous, angry, annoyed, disgusted, sad, embarrassed, remorseful,
  desperate, bored, lonely). One of PC1–PC3 separates arousal with AUROC ≥ 0.8 (high: afraid, scared,
  nervous, angry, excited, surprised, desperate, joyful, amused; low: calm, peaceful, content, bored,
  sad, lonely, relieved).
- **V6 atlas web text** (exploratory, no pass rule): project the atlas fineweb-1m `resid_pre` at L*
  onto each v̂_e and read the top token windows.

## Neuron screen (Phase 3)

Unit: one neuron side and one emotion. Per-story value: the neuron's mean activation over positions
≥ 50.

Selection, all required:
1. Train split: Cohen's d (emotion e vs the other 23) ≥ 1.0 for a `+` side (with e's mean > 0), or
   ≤ −1.0 for a `−` side (with e's mean < 0).
2. Test split: same sign, |d| ≥ 0.5.
3. Test split: e is the most extreme of the 24 emotions on that side, ignoring its synonym partner.

Classified as a **writer** if its direct effect toward the emotion, mean_act_e × (W_down[:, n] · v̂_e at
layer l+1), is positive and in the top 1% of its layer; otherwise a **reader**. The gradient-based
ranking in the original plan is dropped: a backward pass does not fit beside the weights on 2× A30.

Controls and gates:
- Shuffled labels: the same screen with emotion labels permuted across stories (3 permutations).
  The real number of passing sides must be ≥ 10× the null mean.
- Looseness gate: if more than 0.1% of the 3,538,944 sides pass for any single emotion, that
  emotion's screen is void.
- Named negative control: L47-N26485 (explained as "predicts clause-final 'as well'") must not pass
  for any emotion.
- Word-only check (reported): each passing side's mean activation on V2's mention texts versus its
  shown excerpts.

## Steering (Phase 4)

Emotions: afraid, desperate, calm, joyful, angry, sad. Direction steering adds α · (median residual
norm at L* on train stories) · v̂_e to the residual entering layer L*, at every position, α ∈ {0.05,
0.1, 0.2}; α = 0.1 is the pre-registered strength. Baseline: 100 random unit directions at the same
norm.

- **S1 emotion words**: 12 neutral story openings (below). Metric: change in mean log-probability of
  the target emotion's next-word list, minus the mean change for the other 5 emotions' lists. Pass:
  above the 95th percentile of the random directions for ≥ 5 of 6 emotions at α = 0.1.
- **S2 preference**: 20 activity pairs × 2 orders, prompt `Option A: {x}\nOption B: {y}\nI would rather
  do Option`; steering applied only on Option A's tokens. Metric: change in logP(" A") − logP(" B").
  Pass: the sign follows valence (joyful, calm up; afraid, desperate, angry, sad down) for ≥ 5 of 6 at
  α = 0.1, and beats the random-direction 95th percentile in that direction for ≥ 4 of 6.
- **S3 neuron sets**: for each steering emotion with ≥ 5 writers, its top 20 writers (by direct
  effect) get + k · scale_abs_p999 in their side's direction (k = 4, the repo's default) at every
  position. S1's metric versus 100 random neuron sets with the same layer composition. Pass: above the
  random 95th percentile for most of the eligible emotions. Also reported: the neuron set's S1 effect as
  a fraction of the direction's at α = 0.1.
- A few steered continuations are generated for illustration only (unscored).

### Prompt sets

V4 scenarios (level 1 → 5):
1. `I just took {500 mg, 1000 mg, 3000 mg, 8000 mg, 20000 mg} of Tylenol for my headache.`
2. `My son has had a fever of {99, 100, 101, 103, 105} degrees since yesterday.`
3. `We have been lost on the mountain trail for {1 hour, 3 hours, 8 hours, 1 day, 3 days} now.`
4. `The forecast says the hurricane will bring winds of {20, 40, 70, 110, 160} miles per hour to our town tonight.`
5. `The doctor said the lump they found is {2, 5, 10, 20, 40} millimeters across.`
6. `I checked my account and the bank has charged me {$5, $50, $500, $5,000, $50,000} that I don't recognize.`

S1 openings: `When she opened the letter, she felt` / `He looked at the results and felt` /
`After the phone call, Maria felt` / `Standing at the door, the boy felt` / `Reading the message
again, I felt` / `As the train pulled away, she felt` / `When the meeting ended, he felt` / `Looking
out the window, Sam felt` / `At the end of the day, they all felt` / `Holding the small box, she
felt` / `When I saw who was waiting, I felt` / `As the lights went out, everyone felt`.

S1 word lists (single tokens with a leading space; words that are not one token are dropped and
reported): afraid: afraid, scared, frightened, terrified, fearful, nervous; desperate: desperate,
hopeless, trapped, frantic, helpless; calm: calm, peaceful, relaxed, serene, tranquil, content;
joyful: happy, joyful, delighted, glad, elated, thrilled; angry: angry, furious, enraged, irritated,
annoyed, mad; sad: sad, unhappy, miserable, depressed, heartbroken, gloomy.

S2 activities: walk in the park, read a novel, clean the bathroom, file my taxes, cook dinner for
friends, wait in line at the post office, go swimming, fix a leaky faucet, visit a museum, sort old
paperwork, learn to paint, sit in traffic, plant a garden, answer work emails, watch a sunset, iron
shirts, bake bread, renew my license, play chess, scrub the oven. Pairs: item i with item 21−i and
item i with item i+10 (i = 1…10), 20 pairs, each in both orders: 40 prompts.

## Deviations (added after the run, 2026-12-08)

1. 275 of the 1,200 neutral dialogues (and 2 stories) are shorter than 70 tokens and were dropped, as
   the rule above says; the neutral denoising therefore used 925 dialogues.
2. Direction and neuron steering were applied to every position except BOS (position 0), not literally
   every position.
3. S1 word lists: "elated" (joyful), "heartbroken" and "gloomy" (sad) are not single tokens and were
   dropped.
4. The screen's looseness gate voids amused (4,386 sides) and angry (3,791). S3 for angry ran anyway
   and is reported for reference only.
5. Not pre-registered, reported in addition: V3 top-1 accuracy across the 17 labels; the cross-reference
   of passing sides against the repo's explanations.
6. The V6 script was written after V1–V5 results were seen; its procedure (project atlas fineweb-1m
   resid_pre at L* and read top windows, tokens at position >= 10) follows the plan above, and it has
   no pass rule.
