# Recalling a model

Any model the paper reports can be rebuilt from its record and checked against it: by rerunning it, or, for the
paper's eleven speaker-specific records, by loading its saved weights.

## What a run keeps

Every run folder, `artifacts/runs/<sweep>/<config>_<fold>_seed<seed>/`, holds:

| File | What it holds |
| --- | --- |
| `spec.json` | every setting of the run (data, features, augmentation, model, training), its fold and seed, and the configuration hash |
| `provenance.json` | the code's SHA-256 and the code archive it came from, the package versions, the GPU, the data manifest's SHA-256 and the folds' hash |
| `metrics_val.json` | the validation scores, and per epoch the training loss and the validation scores |
| `predictions_val.csv`, `predictions_test.csv` | every utterance's label, prediction and class probabilities |
| `metrics_test.json` | the test scores, recall per class and the confusion matrix |
| `efficiency.json` | the number of trained parameters, the training and test times, the epochs run and the peak GPU memory |
| `log.txt` | the run's log |
| `weights.pt`, `weights.json` | only when the settings say `train.save_weights` `final` (from 2026-11-17): the weights behind the run's validation and test predictions, and the file's SHA-256 |

Each record of the paper is a sweep of refit runs, one configuration in the ten speaker-specific folds on five seeds
(the SVMs: one run per fold); [models.md](models.md) names each one. Its validation runs, which set the refit's
length, are in the sweep of the same name with a final `v`. Earlier records are named in
`artifacts/selections/<name>/selection.json`, with the sweep, the configuration hash, the folds and the seeds of a
chosen model, and why it was chosen. No result is in this repository (`artifacts/` stays out of git).

## The code of the paper's records

`code_sha256` is computed by `affect.hashing.code_hash` over every Python file of `src/affect` (their sorted paths and
contents), so a commit holds a run's code exactly when its `src/affect` gives the same hash. Plain Python computes it:

```
git checkout <commit>
PYTHONPATH=src python -c "from pathlib import Path; from affect.hashing import code_hash; print(code_hash(Path('src/affect')))"
```

The records in [models.md](models.md) came from five code versions:

| Code (first 12) | Archive of | Commit | Records |
| --- | --- | --- | --- |
| `5a342b8ed933` | 2026-11-20 | `8d2ae259` (week 34) | the random-weight control (`w34_randpool_spk4` and its `_s16`, `w34_randsvm_l0`) and the reruns with weights saved (`w34_save_<model>_spk4`) |
| `02ea27cc1bec` | 2026-11-16 | `98dabbff` (week 33) | EmoBox's head on layers 31 and 32 (`w33_lin_h256_lr1e3_spk4`, `w34_lin32_h256_lr1e3_spk4`) and the recipe control (`w34_baserecipe_spk4`), with their `_s16` |
| `3d2f81ac654a` | 2026-11-10 | none | the six networks and the four heads of my own (`w33_<model>_spk4`) |
| `18e7415de458` | 2026-11-12 | none | the same ten records on seeds 16 to 20 (`w33_<model>_spk4_s16`) |
| `395adf7017f1` | 2026-11-03 | none | the SVM on layer 31 (`classical_spk32_whisper`) |

The paper's other runs (the checks in other folds, the improvised-only and script controls, Whisper's spectrogram and
the films) name their code in the same way. The reruns with weights saved (below) used the week 34 commit's code, and
ten of the eleven records they reran repeat byte for byte, so that commit rebuilds those ten exactly on the same
machine. The SVM and the runs of seeds 16 to 20 were not rerun.

## Rerunning a record

1. Take the record's sweep file, `artifacts/sweeps/<sweep>/sweep_file.json`. It holds the exact settings, folds and
   seeds of every job.
2. Check out the commit that holds the runs' code (above), or the week 34 commit.
3. Copy the sweep file, give the copy a new `sweep_id`, and run its jobs: `python -m affect.cli enqueue --sweep-file
   <copy>`, then `python -m affect.cli worker` (on the GPU node, `scripts/smoke_enqueue.sh` and `scripts/worker.sh`).
4. Compare the new runs with the old ones:
   `python -m affect.cli compare-runs --sweep <new sweep_id> --differences-shown 3`. It compares each run with every
   copy of the same configuration, fold and seed: the validation predictions byte for byte, the validation metrics
   exactly, and the two test files by SHA-256. It ends SAME, DIFFERENT or INCOMPLETE.

## Repeats on the same machine

The paper's eleven speaker-specific records were rerun on seeds 11 to 15 with their weights saved (rule
`RULE_week34_R5.txt`; sweeps `w34_save_<model>_spk4`, 550 runs), with the week 34 commit's code on the same machine.
Ten records repeat byte for byte: every one of their 50 runs has validation and test files identical to the record's
run of the same fold and seed. They are the baseline CNN, the tuned CNN, the CNN + Transformer, the three-block CNN,
the CNN + LIF, the CNN + LSTM, and the pooling, recurrent, LIF and EmoBox (layer 31) heads. The Transformer head on
Whisper large-v3 repeats none of its 50 runs: the largest difference in test macro accuracy between a rerun and its
record's run is 8.12 points. The reason was not investigated, so that head cannot be recalled exactly by rerunning it.
Its saved weights do reproduce their own predictions (below).

## Saved weights

From 2026-11-17 a run whose settings say `train.save_weights` `final` also holds `weights.pt`, the weights behind its
validation and test predictions (taken before any external test or warm start), and `weights.json` with the file's
SHA-256. The field was added with its earlier value `none`, so every configuration without it keeps its hash. The
command

```
python -m affect.cli check-weights --run artifacts/runs/<sweep>/<run> --device cuda --tolerance 0.001
```

(on the GPU node, `bash scripts/affect.sh check-weights ...`) rebuilds the run's model as training built it, loads the
saved weights, predicts the run's validation and test utterances again and compares them with the run's own files. It
exits 0 when every predicted class is the same and no probability differs by more than the tolerance, reports whether
the text is identical too, and writes its report to `artifacts/checks/check_weights_<run>_<utc>/`. All 550 runs of the
reruns above pass, with both prediction files identical text for text.

## The released model

The pooling head's ten seed-11 runs of `w34_save_wpool_spk4`, one for each test speaker and each passing
`check-weights`, are the released classifier of the companion repository
[whisper-ser](https://github.com/basinhopping/whisper-ser) (`weights/whisper-ser-iemocap-seed11`). Its
`tools/convert_runs.py` built that folder from those runs, and its `tools/check_release.py` checked the folder against
them. Its README describes both checks and how to use the classifier.
