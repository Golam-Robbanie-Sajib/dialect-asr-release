# Trained parts

This release contains code and result files only. The trained parts listed here are not included; the training scripts produce them. The list shows which checkpoint the paper uses for each run.

Adapters are PyTorch files with only the LoRA tensors (`encoder.layers.N.self_attn.<projection>.lora_A` and `lora_B`, scaling alpha / r = 2). They need the frozen base model `omniASR_CTC_300M_v2` or `omniASR_CTC_1B_v2`. A residual adapter also needs its shared adapter underneath.

The scripts expect an adapter in `work/runs/<run>/`, next to its `eval_<run>.json`.

## Trained on Ben-10 only

| File | Rank | Goes on top of |
|---|---|---|
| `adapter_pool_15k_step_15000.pt` (shared) | 40 | base 300M |
| `adapter_residual_ctg_step_1000.pt` | 8 | `pool_15k` |
| `adapter_residual_syl_step_800.pt` | 8 | `pool_15k` |
| `adapter_residual_hbj_step_1000.pt` | 8 | `pool_15k` |
| `adapter_residual_sdp_step_1000.pt` | 8 | `pool_15k` |
| `adapter_residual_bsl_step_1000.pt` | 8 | `pool_15k` |
| `adapter_pool_3k_step_3000.pt` | 40 | base 300M |
| `adapter_expert_ctg_step_2500.pt`, `adapter_expert_{syl,hbj,sdp,bsl}_step_3000.pt` | 8 | base 300M |
| `gate_ben10.pt` (layer 4, the gate that does not transfer) | | base 300M |
| `{ctg,syl,hbj,sdp,bsl,pool}_char_o6.bin` (character 6-grams) | | |

## Trained on Ben-10 and RegSpeech12

| File | Rank | Goes on top of |
|---|---|---|
| `adapter_matched_pool_step_4500.pt` (shared; started from `pool_15k`) | 40 | base 300M |
| `adapter_matched_residual_{ctg,syl,hbj,sdp,bsl}_step_1000.pt` | 8 | `matched_pool` |
| `adapter_matched_pool_1b_step_4500.pt` (shared) | 40 | base 1B |
| `adapter_matched_residual_{ctg,syl,sdp}_1b_step_5000.pt`, `adapter_matched_residual_{hbj,bsl}_1b_step_4500.pt` | 8 | `matched_pool_1b` |
| `adapter_add_kgj_step_1000.pt` (Kishoreganj) | 8 | `pool_15k` |
| `adapter_continue_kgj_step_1000.pt` (forgetting experiment) | 40 | base 300M |
| `gate.pt` (five classes, layer 16), `gate_six_classes.pt` (also trained on FLEURS dev) | | base 300M |

## Terms of the sources

| Source | Terms found on 27 December 2026 |
|---|---|
| [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr), code and models | Apache 2.0 |
| [Ben-10](https://huggingface.co/datasets/bengaliAI/Ben-10) | CC0 1.0 |
| [RegSpeech12](https://www.kaggle.com/datasets/mdrezuwanhassan/regspeech12) | the Kaggle page gives the licence as "Unknown" |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | CC BY 4.0 |
| [cykyy/bn-regional-asr-300m](https://huggingface.co/cykyy/bn-regional-asr-300m), not included | MIT |

No audio and no transcripts are part of this repository.
