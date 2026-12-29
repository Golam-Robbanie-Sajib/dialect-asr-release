# Shared and dialect-specific low-rank adapters with a variety gate for Bangla regional speech recognition

Code and result files of the paper. The system keeps Omnilingual ASR CTC (300M or 1B) frozen and adds one shared LoRA adapter, a small residual adapter per dialect, a linear gate that recognises the variety, and a character language model per dialect.

`results/` holds the output of the original runs. This prints every result table of the paper from it, and one extra table with all systems per region, with no GPU and no data:

    pip install numpy matplotlib
    python paper/make_tables.py
    python paper/make_figures.py

## Folders

| Folder | Contents |
|---|---|
| `setup/` | installs the training environment and KenLM |
| `configs/` | every training run (`runs.yaml`) and every scoring pass (`eval_families.yaml`) |
| `training/` | trains one run and scores its checkpoints |
| `scripts/` | data preparation (01 to 03), scoring (10 to 17), analyses (20 to 25), in the order to run them |
| `dialect_asr/` | the functions these scripts share |
| `paper/` | tables and figures from the result files |
| `results/` | numbers of the original runs |
| `tests/` | quick checks without a GPU or data: `python -m pytest tests` |
| `MODELS.md` | which adapters, gates and language models the paper uses (not included here) |

Everything a script writes goes to `work/`, or to the folder in `DIALECT_ASR_WORK`.

## Running it from the start

Training and the scripts marked GPU used one NVIDIA L4. One 300M residual adapter takes about 35 minutes there and one 1B adapter about 6 hours.

    bash setup/training_env.sh && source work/tools/venv/bin/activate
    bash setup/kenlm.sh

1. Data. Ben-10 downloads by itself. Get RegSpeech12 from Kaggle and FLEURS (`bn_in`) from Hugging Face under their own terms.

        python scripts/01_prepare_ben10.py
        python scripts/02_prepare_regspeech12.py --regspeech12 DIR
        python scripts/03_build_training_sets.py

2. Training. A run needs the runs named under `shared` and `init` in `configs/runs.yaml` first, so follow the order of that file.

        python training/train.py --run pool_15k

3. Scoring.

        python scripts/10_cache_independent_experts.py                          # GPU
        python scripts/11_tune_and_score.py --family ben10_experts              # CPU
        python scripts/12_fit_gate_and_cache_residuals.py                       # GPU
        python scripts/11_tune_and_score.py --family ben10_soft
        python scripts/11_tune_and_score.py --family ben10_residual
        python scripts/13_cache_matched_family.py --size 300m                   # GPU
        python scripts/13_cache_matched_family.py --size 1b                     # GPU
        python scripts/11_tune_and_score.py --family matched_300m
        python scripts/11_tune_and_score.py --family matched_1b_cer
        python scripts/11_tune_and_score.py --family matched_1b_wer
        python scripts/14_unseen_and_all_regions.py --family matched_1b_cer     # also ben10_residual, matched_300m
        python scripts/15_mixed_standard_and_dialect.py --fleurs DIR            # GPU
        python scripts/16_standard_bangla_retention.py --fleurs DIR             # GPU
        python scripts/17_real_time_factor.py                                   # GPU

4. Analyses: scripts 20 to 25. The first lines of each file give its command.

`python paper/make_tables.py --results work/eval` prints the tables from your own runs.

The rows "public reference model" need the checkpoint of [cykyy/bn-regional-asr-300m](https://huggingface.co/cykyy/bn-regional-asr-300m), passed as `--public-model` to scripts 12, 15 and 16. Scripts 11, 13 and 14 leave those rows out when it is missing.

## Where each table and figure comes from

| Paper | Made by | Result file in `results/` |
|---|---|---|
| Table 1, Figures 1 and 2 | written or drawn by hand | none |
| Table 2 | 01, 02 | `data/` |
| Table 3 | 10, 11, 12 | `ben10_experts`, `ben10_soft`, `ben10_residual`: `systems.json` |
| Table 4 | `training/`, 11, 13 | `training_runs/eval_*.json`; `systems.json` of `ben10_residual`, `matched_300m`, `matched_1b_cer` |
| Table 5 | 15 | `mixed_traffic/mixed_traffic.json` |
| Table 6 | 11, 12, 15 | `ben10_experts/router.json`, `ben10_residual/gate_comparison.json`, `mixed_traffic/mixed_traffic.json` |
| Table 7 | `training/` (`add_kgj`, `continue_kgj`), 14 | `training_runs/`, `ben10_residual/unseen_results.json` |
| Table 8 | 24 | `speaker_overlap/results.json` |
| Table 9 | 20 | `error_analysis.json` |
| Table 10 | 11, 14, 15 | `systems.json`, `all12_results.json`, `unseen_results.json`, `mixed_traffic.json` |
| Extra table, all systems per region (not in the paper) | 11 | `systems.json` of the four families |
| Figure 3 | `training/` | `training_runs/curve_*.json` |
| Figure 4 | 11 | `matched_1b_cer/cross_dialect.json` |
| Figures 5 and 6 | 15 | `mixed_traffic/mixed_traffic.json` |
| Confidence intervals in the text | 11, 14, 25 | `bootstrap_test.json`, `unseen_results.json`, `compare_1b_300m/` |
| Standard Bangla after adaptation | 16 | `retention/retain_fleurs.json` |
| Real-time factor | 17 | `rtf.json` |
| Why WER stays high; decoding variants | 21, 22 | `word_error_sources_ben10_experts.json`, `decoding_variants.json` |
| Overlap between training and test clips | 23 | `data/leak_check.log` |

## Names inside the result files

The original scripts used short names, and the result files keep them.

| Name | Meaning |
|---|---|
| `ctg`, `syl`, `hbj`, `sdp`, `bsl` | Chittagong, Sylhet, Habiganj, Sandwip, Barishal; as a model name, the independent expert |
| `rgp`, `nkl`, `nrl`, `kgj`, `cml`, `tgl`, `nsd` | Rangpur, Noakhali, Narail, Kishoreganj, Comilla, Tangail, Narsingdi |
| `pool5`, `pool5_15k` | shared adapter after 3,000 and 15,000 steps on Ben-10. In the `matched_*` families `pool5_15k` is that family's own shared adapter |
| `ss_ctg`, ... | shared + residual adapter of that dialect |
| `experts` | the dialect models of the family: independent experts in `ben10_experts` and `ben10_soft`, shared + residual elsewhere |
| `ORACLE`, `LEARNED` | true dialect, or the gate's decision |
| `L1`, `L2` | pooled language model, dialect language model |
| `rs12full` | the public reference model |
| `dCER_lo`, `dCER_hi` | 95 % interval of the CER difference between systems A and B |

## How the numbers are computed

- References are normalised when the data is prepared (`dialect_asr/text.py`). The systems' outputs are scored as they come out, without that step. There are two exceptions, and both change the overall scores slightly. Scripts 15 and 16 merge repeated spaces in the outputs (Table 5). Script 24 normalises references and outputs (Table 8).
- Language models are trained on Ben-10 training transcripts only, for every family. Sentences that occur in a dev or test set are left out.
- The language-model weights of `ben10_experts` and of the 1B systems were tuned on their own dev outputs. `ben10_soft`, `ben10_residual` and `matched_300m` reuse the weights tuned for `ben10_experts` (`frozen` in `configs/eval_families.yaml`).
- `LEARNED` rows use the gate's decision for every clip. Only the `CONFIDENCE-GATED` rows apply the confidence threshold.
- Six test clips with the same text as a Ben-10 clip were removed before scoring, which leaves 1,281 (`results/data/ben10_and_test_counts.json`).

## What was checked, and what to know before comparing numbers

- The original experiments ran as Colab and Kaggle notebooks. This repository is a rewrite of that code. On a small artificial dataset with a stand-in model, the original and the rewritten code gave the same data files, training settings, gate decisions, transcripts, scores and confidence intervals.
- On the real data, scripts 11, 14, 20 and 21 were run again on CPU from the saved outputs of the speech models, for `ben10_experts`, `ben10_residual` and `matched_1b_cer` (script 14 for the last two). All 2,585 numbers compared in `systems.json`, `bootstrap_test.json`, `cross_dialect.json`, `unseen_results.json` and the twelve-region table of `matched_1b_cer` are identical to the original ones. The twelve-region table of `ben10_residual` differs, as explained below. In this check the language-model weights of the two Ben-10 families were taken from the original run, not searched again.
- After these checks the code was reformatted and a few helpers were merged. On the artificial dataset, the scripts for data preparation, scoring and analysis (01 to 03, 10 to 17, 20, 21 and 23 to 25) gave identical files before and after, apart from the measured times.
- Not run again on the real data: data preparation, training, scoring on the GPU, and the families `ben10_soft`, `matched_300m` and `matched_1b_wer`.
- The numbers in `results/` come from the original code.
- Known problem in one original file: in `ben10_residual/all12_results.json`, the rows with `"run": "ss"` combine the shared + residual system on the five training regions with a different system on the seven unseen regions (the independent experts, or a gate whose threshold was tuned again and always falls back to the shared adapter). Script 14 uses the same system and threshold on all twelve regions. With dialect language models, the gated system then gets 36.85 CER / 70.51 WER instead of 36.92 / 70.43. The five-region and unseen-region results are not affected.
- The weights of the paper's two gates at layer 16 were not saved. Scripts 12 and 15 fit them again with a fixed procedure and save them. Fitting on another GPU can move single decisions.
- The gate for the 1B system is the one fitted on the 300M encoder.
- `results/` holds no transcripts or audio. Files that contain transcripts (`*_hyps.jsonl`, the caches) are excluded by `.gitignore`.

## Licence

The code is under the Apache License 2.0 (`LICENSE`), the licence of [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr), on which it builds. Data and models have their own terms, listed in `MODELS.md`.
