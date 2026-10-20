# Tests

Offline, CPU-only tests of the pieces of `code/` whose bugs would silently corrupt results. Every model is a tiny
random `Olmo2ForCausalLM` (vocab 300, hidden 64, 4 layers, 4 heads) built from a config, and the tokenizer is a
300-token byte-level BPE trained in memory with the OLMo-2 chat template. Nothing is downloaded; the suite runs in
about 10 seconds.

## Run

```
pip install torch "transformers>=4.57" numpy pytest matplotlib
python -m pytest tests -v
```

(`matplotlib` is only needed for the `analyze_all.py` test, which is skipped without it.) Run from the repository
root; `conftest.py` puts `code/` and `scripts/` on `sys.path`.

## What is tested

| file | covers |
|---|---|
| `test_run_valence.py` | steering hook adds exactly d·ρ·R·v̂ at the masked positions and nothing elsewhere; hook inert on chunks of another length (label scoring through the KV cache); `choice_margin` (cached prefix + teacher forcing, multi-token labels of unequal length) equals one full-sequence forward within 1e-4, with and without steering; `crop_to`; `fp32_forward` against a manual fp32 head, hooks still firing, the bf16 margin being exactly a difference of two bf16 logits; `head_forward` dispatch; `passage_means` batched = unbatched (padding excluded); `build_vectors`: neutral PCs projected out (U10·v ≈ 0, PCs match an independent eigendecomposition), R recomputed from `hidden_states`, random directions orthonormal, unit norm (norm-matched to v̂) and seeded |
| `test_phase1_ablation.py` | `install_ablation` removes the refusal component from the embedding and every layer output and from `output_hidden_states`, including when `output_hidden_states=True` was requested before installation (the transformers 5 capture-hook bug); a control showing an appended hook is invisible to `hidden_states` there; ablation off, or along a direction the residual stream never uses, leaves logits unchanged; ablation runs before the steering hook; the probes block's choice readout equals `choice_margin` at every dose |
| `test_skeletons.py` | `assistant_spans` / `build_session_ids_generic` spans decode exactly to the passages (OLMo-2 template and a template with a default system prompt); non-prefix-stable templates are rejected; `--template generic` dispatch; `build_session_ids_olmo` piecewise layout and spans; `finalize_record` |
| `test_summarize.py` | `run_valence.summarize`, `analyze_all.panel_from_rows`/`odd_summary` and `scripts/reproduce_numbers.py` on a hand-built results.jsonl against hand-computed slope, s.e., t, odd/even parts, RMS ratio, wins and Spearman (including ties) |

The tests were checked for sensitivity by mutating the code (e.g. `prepend=False`, dropping the hook's length
guard, scoring labels one position off, cropping the cache one short, skipping the PCA projection, partial
ablation, a missing newline in the piecewise builder): each mutation makes at least one test fail.

## Versions used

Python 3.13.16, torch 2.14.1 (CPU execution), transformers 5.20.2, tokenizers 0.23.3, numpy 2.5.3, pytest 9.1.1,
matplotlib 3.11.2 (Linux). The experiments themselves ran with transformers 5.20.1. Output of the last run:
`tests/test_output.txt` (29 passed).
