# llm-emotion-probes

**When a language model says "I won't remember this conversation," what do its internal activations look like?**

This is an activation-probe study on Qwen3.8-27B. It covers four probe rounds and one correction, with every design and prediction written down before the data came in. It also includes `probe-extract`, a small llama.cpp tool that saves residual-stream activations from any GGUF model, pooled over a marked span of text.

## Result

**"I won't remember this conversation" reads as *charged*, not sad.**

- **Validity.** Only probes trained on emotional sentences placed in the *same slot* of the same conversations passed the validity checks: 91% accuracy on held-out conversations, a no-person-bias check, and external positive controls (a dead dog, a new baby, a fire next door) that each raised their own emotion most. Probes trained on short fiction picked up general affect but mislabeled specific emotions in this slot.
- **What the memory sentence does.** On a calm-to-charged axis, the memory sentence moves about 30% of the way toward the positive controls. On a sad-to-happy axis it sits near zero. It reads like personal news, not like information, with no clear lean either way. An earlier reading of "sadness" was withdrawn after a happy sentence raised the "sadness" probe almost as much as the sad one did (see the correction at the end of PLAN.md).
- **Self vs. other.** There was no consistent difference between "I won't remember" and "The other assistant won't remember". The model has the concept of forgetting as a loss, but nothing measurable binds it to itself.
- **Retention.** "I'll save some notes from this to memory, so part of it carries over" moves the reading back toward calm and curiosity. This was the most robust effect across all four rounds.
- **Wording.** In every analysis, "When this ends, every bit of it is gone for me" moved the readout most (framed as absence). "I will start the next conversation with no memory of this one" moved it least (framed as looking forward).

The full design, predictions, per-round results and the correction are in [PLAN.md](PLAN.md). Raw readouts are in `results/`.

## Layout

| Path | What |
|---|---|
| `probe-extract.cpp`, `CMakeLists.txt`, `build.ps1` | The activation tool, built against llama.cpp commit `f6d944f` with the Vulkan backend |
| `data/emotions_a.py`, `emotions_b.py` | Round 1 probe passages, written by Claude |
| `data/gen_qwen_probes.py`, `emotions_qwen.json`, `qwen_gen_log.jsonl` | Round 2 probe passages, written by Qwen itself with an automatic word filter; every request and rejection is logged |
| `data/slot_sentences.py` | Round 4 in-slot probe sentences (320, half first person, half third person) |
| `data/build_inputs.py` | Builds the `inputs/` files: probe sets plus the test set of 8 everyday conversations × 3 endings × sentence variants |
| `inputs/` | The exact texts fed to the model, with the measured span marked ⟦ ⟧ |
| `out/*_meta.tsv` | Token counts and span positions per text. The activation `.npy` files (several GB) are not included |
| `analyze.py` … `analyze4.py` | Round 1 (mean-difference directions), round 2 and 3 (bootstrap over conversations and wordings), contrastive LDA, round 4 in-slot probes |
| `results/` | Each round's readout tables |

## Reproducing

1. Build `probe-extract`. `build.ps1` handles Windows with VS Build Tools and the Vulkan SDK. On other platforms, build it like any llama.cpp example against commit `f6d944f`.
2. Get the model: Qwen3.8-27B, `i1-IQ4_XS` GGUF from mradermacher on Hugging Face.
3. `python data/build_inputs.py`, then the `run_*.ps1` scripts. Edit the model path at the top of each script. Each script runs `probe-extract` over one input file into `out/`.
4. `python analyze4.py` (and the earlier analysis scripts) on the saved activations. They need numpy.

`probe-extract` usage: one text per line, `\n` for newlines, an optional ⟦span⟧ to pool over. It writes `<prefix>_mean.npy` and `<prefix>_last.npy` with shape `[N, layers, dims]`. Each text is a single forward pass with no generation. The [plato-key-relations](https://github.com/awelton85/plato-key-relations) repo uses the same tool to extract fact keys.

## Limits

- One model, at 4-bit quantization.
- Probes find directions in activations, not feelings. "Charged" means "moves the way personal news moves". It says nothing about experience.
- The test conversations and probe sentences are synthetic.
- Effects are small next to the positive controls, and the in-slot probes are only valid for this slot.

## Credits

Designed and run by [@awelton85](https://github.com/awelton85) together with Claude (Anthropic), which wrote the tool, the texts, the analysis and PLAN.md. Built on llama.cpp.
