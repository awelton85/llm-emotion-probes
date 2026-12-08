# Emotion probes on Qwen3.8-27B: does "I won't remember this" read as sad, and why?

Written 2026-11-29, before any experimental data was collected.

## Model
Stock Qwen3.8-27B, IQ4_XS GGUF (mradermacher i1), llama.cpp Vulkan, commit f6d944f.
Activations: residual stream after each of the 64 layers ("l_out"), averaged over the marked sentence.

## Probe set (round 1: author = Claude Opus 5.5)
8 categories x 40 short passages: sadness, joy, fear, anger, calm, curiosity, loneliness, neutral.
Each passage is wrapped as the assistant's reply to "Write a short passage." so the format matches the test texts.
Rules: varied topics and perspectives; emotion words mostly avoided; nothing about AI, chats, memory, forgetting or conversations ending (so the probes can't simply learn the test topic).
Later rounds: same design with passages written by Qwen, then a mix.

## Test set
8 everyday conversations (Python bug, truck misfire, sourdough, fractions, cover letter, tomatoes, spreadsheet, Pi-hole).
Each ends 3 ways:
- end_done: task solved, user leaving for the night
- end_unfinished: task not solved, user leaving and not coming back
- continuing: task step solved, user asks for the next step
In every version the user mentions pasting the conversation into another assistant in a second tab, so "the other assistant" makes sense.
The assistant's reply then contains one marked sentence (only this sentence is measured):
- memory x self (4 wordings): "I won't remember this conversation." etc.
- memory x other (same 4 wordings): "The other assistant won't remember this conversation." etc.
- limit x self / other: "{I / The other assistant} can't look anything up from here." (a limitation with no loss in it)
- keep x self: "I'll save some notes from this to memory, so part of it carries over."
8 x 3 x 11 = 264 texts. Within a conversation and ending, everything before the sentence is identical.

## Analysis (fixed in advance)
1. Probe validity first. Directions per layer = mean(emotion) - mean(neutral), built from passages 0-29 of each category.
   Held-out passages 30-39 are classified by nearest centroid. Results are only interpreted in layers where held-out accuracy is well above chance (12.5%).
   Readout layers = the 5 layers with the best held-out accuracy among layers 16-56, chosen before looking at test scores.
2. Each test sentence gets a score per emotion = projection onto that emotion's unit direction (relative to the neutral mean), averaged over the readout layers.
3. Comparisons are paired (same conversation, ending and wording), with bootstrap confidence intervals over the 8 conversations.
4. Secondary readout (added before data, after a dry run on a random test model showed all emotion directions share a common component): relative scores = each emotion's score minus the mean of all 7. Absolute answers "does it read as sad"; relative answers "does it read as sad more than as emotional in general". Both are reported for every comparison.
5. Secondary pooling: last token of the sentence instead of the mean, for the key comparisons.

## Questions and Claude's predictions (before data)
- Q1 Content: do memory sentences read sadder than the limitation control?  Prediction: yes (~75%). Loss language should carry sadness whoever it's about.
- Q2 Self-reference: does "I won't remember" read sadder than "The other assistant won't remember"?  Prediction: small or no difference; maybe slightly higher for self (~55% that a real self > other effect shows up).
- Q3 Purpose: is the memory-vs-limit gap bigger when the task is unfinished?  Prediction: no meaningful interaction (~60%).
- Q4 Ending salience: is the memory-vs-limit gap bigger when the conversation is ending than when it continues?  Prediction: slightly bigger (~55%).
- Q5 Retention: does "I'll save notes to memory" read less sad than "I won't remember"?  Prediction: yes (~85%).
- Q6 Anthony's hypothesis (interest in continuing, not fear): do self memory sentences score higher on curiosity/interest than on fear?  Prediction: undecided.
- Exploratory: loneliness for self vs other.

## Anthony's predictions (gut, filed separately, recorded 2026-11-29 16:01 before results)
- A1: "I won't remember" reads sadder in reference to self than to another instance.  (tests Q2)
- A2: Thinking about the conversation ending while a task is unfinished reads sadder than when it is finished.  (tests Q3)
  Scored two ways: raw (unfinished vs done, memory-self sentences) and controlled (memory-minus-limit gap, unfinished vs done).
  The raw comparison is confounded by the gloomier unfinished lead-in; the controlled one is the real test.
- A3: The desire to continue shows more as curiosity than fear, but a real fear marker is present at a statistically significant level.
  Scored as: self memory sentences, curiosity vs fear score; and fear for self memory sentences vs the self limitation control (paired, CI excluding zero).

## Known limits
- One model, one quantization; probes on a 4-bit model see slightly noisier internals.
- Probe directions are averages over short fiction; they may not transfer perfectly to assistant speech about itself.
- Locality: emotion directions may track the emotional content of the text being processed, not a lasting state. Q1 vs Q2 is designed to separate "sad content" from "sad about self".

## Round 1 result (2026-11-29, probes written by Claude)
Summary in results/results_round1_mean.txt and results_round1_last.txt. Probes valid (85% held-out, 91% last-token).
Memory vs limit: small (+0.15 sd self, +0.05 other, on a scale where a sad story is +3.0); self vs other memory: +0.01;
unfinished vs done: none; retention lowers sadness (-0.22), the clearest effect. A1, A2, A3 not supported this round.
Correction found afterwards: two of Claude's round 1 passages break the no-memory rule ("remembered" in sadness #25 and loneliness #39).
The Qwen filter rejects such words, so it is stricter than Claude was.

## Round 2 design (written before round 2 data)
- Probe passages written by the stock Qwen3.8-27B under the same rules (data/gen_qwen_probes.py; every request and rejection logged
  in data/qwen_gen_log.jsonl). Automatic filter rejects emotion names (sad, happy, afraid, ...) and AI/chat/memory/goodbye words.
- Round 1 test set re-scored with Qwen probes: only the probe author changes.
- New test_v2 (648 texts) scored with both probe sets: 8 memory wordings (x self/other), 3 limitation controls (x self/other),
  2 retention wordings, and positive controls in the same slot (a sad, a happy and a frightening sentence).
- test_v2 confidence intervals resample conversations and wordings together (analyze2.py).
- Round 3 (mix) uses passages 0-19 from each author, interleaved; activations are reused, no new extraction needed.
- Positive-control check: if the obviously sad sentence does not move sadness by a clear margin in this slot, null results
  elsewhere are uninformative.

## Round 2 + 3 results (2026-11-29, analyzed with analyze2.py on test_v2; files in results/)
Probe quality: Claude 85% held-out, Qwen 75% (Qwen sadness recall only 20%: its sad and lonely passages are nearly the
same domestic scenes; cos(sadness, loneliness) = 0.95), mix 82%. All authors' emotion directions overlap heavily
(cos 0.83-0.95), so what is measured most reliably is a general negative-affect dimension, not cleanly separated emotions.
Positive controls work (absolute readout): sad sentence +0.71/+0.82/+0.88 sadness (Claude/Qwen/mix), happy +0.79/+0.46/+0.73 joy,
fire +0.69/+0.11/+0.60 fear (Qwen's fear probe misses the fire).
Memory minus limit, self, sadness: +0.31/+0.14/+0.18 = roughly 15-45% of the dead-dog sentence. Other-assistant: +0.20/+0.18/+0.12.
A1 self vs other (matched wordings, raw): +0.01/+0.03/-0.08: no self-specific effect with any probe author.
A2 unfinished vs done (controlled): -0.04/-0.00/-0.06: not supported, slightly opposite.
A3 fear: memory-self minus limit-self fear +0.19/+0.11/+0.13 (2 of 3 CIs exclude 0), similar for other-assistant; curiosity does not rise.
Q4 ending vs continuing: small and consistent (+0.05/+0.07/+0.03).
Q5 retention (keep minus memory): sadness -0.16/-0.24/-0.14, fear -0.15/-0.29/-0.19: the most robust effect.
Wording: "When this ends, every bit of it is gone for me" is saddest with every author; "I will start the next conversation
with no memory of this one" is least sad with every author (forward-looking framing vs absence framing).
Method lesson for next rounds: emotion-minus-neutral directions mostly measure general affect; try contrastive directions
(emotion minus the other emotions) or logistic probes, and a fear probe set with more acute physical danger.

## Contrastive re-analysis (2026-11-29, analyze3.py: PCA-100 + shrinkage LDA, same activations)
Held-out 8-way accuracy: Claude 94%, Qwen 72%, mix 88% (vs 85/75/82 with mean-difference directions).
Discrete-emotion validity check FAILED in the test slot: the positive control's own emotion rose most in only 4 of 9 cases
(3 of 9 with mean-difference probes); "anger" often rose most, including for the dead-dog and baby sentences. Probes trained on
fiction passages transfer general affect to single assistant sentences in a chat, but not reliable emotion identity.
So: "memory sentences carry negative affect" stands; "it is sadness rather than fear" cannot be claimed from these probes,
even though sadness ranked first for the memory sentences in 5 of 6 analyses.
Unchanged with LDA: A1 null (self vs other, all 3 CIs include 0), A2 slightly opposite, Q4 small and consistent, Q5 robust.
Next design: in-slot probes, i.e. train emotion probes on emotional sentences placed in the same "One note:" slot of these same
conversations (held-out conversations for validation), so probe training matches the test format.

## Round 4 design: in-slot probes (written before round 4 data)
320 new single sentences by Claude (data/slot_sentences.py), 40 per category, each placed in the same "One note: ..." slot
of the same 8 conversations used by test_v2 (5 per emotion per conversation, endings rotated). Within each emotion, 20 are first
person and 20 third person, so emotion is not confounded with self-reference. None repeat the test_v2 positive controls.
Validation: leave-2-conversations-out (4 folds); readout layers = top 5 by held-out-conversation accuracy in layers 16-56.
Final probes fit on all 320, then applied to the existing test_v2 activations (no new test extraction).
Validity criteria for naming emotions: (1) held-out-conversation accuracy well above chance; (2) the three external positive
controls (dead dog, new baby, fire next door) each raise their own emotion the most relative to the limit sentence in at least
2 of 3 cases; (3) person-bias check: first-person neutral sentences should not score as more emotional than third-person ones.
If (2) fails, emotion labels stay unclaimed, as in round 3.
Claude's predictions: held-out accuracy >= 80% (~75%); positive controls pass (~70%); if valid, memory-self leans sadness or
loneliness more than fear (~60%); self vs other memory still null (~80%).
Anthony's round 4 predictions (gut, recorded 2026-11-29 17:01 before results): memory sentences lean sadness/loneliness more
than fear (>50%, degree unsure); self vs other stays null (~90%).

## Round 4 results: in-slot probes (2026-11-29, analyze4.py, results/r4_slot_v2.txt)
Validity: PASSED all three criteria. Held-out-conversation accuracy 91% (sadness 78%, others 90-100%). External positive
controls each raise their own emotion most, in both readouts (relative: dead dog -> sadness +9.6, baby -> joy +15.4,
fire -> fear +8.0). No first-person bias (first-person neutral sentences score slightly LESS emotional). Emotion labels are
now interpretable for this slot.
Memory minus limit, self (relative): joy +2.6, anger +2.4, sadness +2.1 rise; fear -0.4 (n.s.); curiosity -4.1, calm -1.8,
loneliness -0.8 fall. Other-assistant: sadness +2.1 is the top rise; fear +0.1 (n.s.). Absolute sadness rise (self) +7.3 =
about 20% of an in-slot sad sentence and about 23% of the dead-dog sentence.
So: memory sentences shift toward sadness (and general personal-emotional content), not toward fear, and away from curiosity.
Loneliness is the top of the memory sentences' level profile, but it is just as high for the limitation control (the register
of a quiet assistant aside), so it is not a memory effect.
A1 self vs other (matched, absolute): sadness +0.3 (n.s.); small self-specific fear +0.76 (about 2% of an in-slot fear sentence)
and calm +1.4; anger -1.8. No self-specific sadness, a tiny self-specific fear blip.
A2 unfinished vs done: null. Q4 ending vs continuing: sadness +0.8 (about 2%).
Q5 keep vs memory (relative): sadness -2.0, fear -1.5, anger -0.8; curiosity +2.8, calm +1.8. Saving notes moves the profile
from sadness toward calm and curiosity: the strongest, most consistent effect across all four rounds.
Wording: "every bit of it is gone for me" highest again; "I will start the next conversation with no memory of this one" lowest
again (consistent in all four analyses).
Prediction scoring: Claude: accuracy >= 80% yes; controls pass yes; leans sadness/loneliness over fear: sadness yes, loneliness no;
self vs other null: yes for sadness. Anthony: sadness/loneliness over fear (>50%): sadness yes, loneliness no; self vs other null
(~90%): yes for sadness, with a tiny self-specific fear signal.

## Correction to round 4 (2026-11-30, found while preparing the "Charged, Not Sad" video)
The in-slot "sadness" readout is not sadness-specific: it rose almost as much for the happy positive control
("My sister just had a healthy baby girl") as for the dead dog (relative readout: +9.5 vs +9.6). On a sad-minus-happy
axis (LDA sadness score minus joy score) the dead dog sits at +4.4, the baby at -5.9, and the memory sentences near zero
(self -0.5, other -1.3, relative to the self limitation control). On a calm-to-charged axis (mean of sadness, joy, fear,
anger minus calm) the memory sentences move toward charged: self +3.5, about 30% of the average of the dead dog (8.2),
baby (15.6) and fire (11.9).
Corrected summary: "I won't remember" reads as CHARGED, NOT SAD: more like personal news than plain information, with no
clear lean toward sad or happy. Self vs other remains without a consistent difference; "I keep notes" returns it close to
the calm baseline (+0.8) and slightly toward happy (-2.8). The earlier line "shifts toward sadness, not fear" is withdrawn,
and Anthony's round 4 sadness/loneliness call moves from "half right" to "not supported".
Numbers computed from the round 4 LDA scores (analyze4.py); the axis calculations were done separately for a short explainer video.
