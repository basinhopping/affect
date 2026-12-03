# affect

Speech emotion recognition on IEMOCAP: a model hears one utterance and names its emotion. This is the code of my
F26 Affective Computing project. Every model reads a spectrogram. Pretrained encoders stay frozen, and small heads I designed and tuned are trained on their frames.

## Where things are

| Page | What it holds |
| --- | --- |
| [docs/protocol.md](docs/protocol.md) | the data, folds, seeds, choosing, refit, scores and statistics every run follows, with the hashes that check them |
| [docs/models.md](docs/models.md) | every reported model: its encoder and layer, its head's settings and its number of parameters |
| [docs/recall.md](docs/recall.md) | how any model is rebuilt from its record and checked, and how the final models are saved |
| [notebooks/](notebooks/) | notebooks that walk a model from its settings to its results |
| the rest of this README | the layout of the code and every command |

## The data

IEMOCAP is licensed and is not in this repository. Request it from its owners at USC SAIL
(https://sail.usc.edu/iemocap/), then build the project's copy with `python -m affect.cli ingest` and
`python -m affect.cli assemble` (Commands below). No audio, label or transcript of IEMOCAP is in this repository,
and no result folder either (`artifacts/` stays out of git).

## Layout

```
affect/
  README.md  HANDOFF.md  VERIFICATION_LOG.md  findings.csv  requirements.in
  docs/                protocol.md, models.md, recall.md (2026-12-02): the protocol, every reported model,
                       and how any model is rebuilt from its record
  src/affect/          all code (the package)
    __init__.py        the node's CUDA MPS fix, applied on import
    settings.py        settings: frozen dataclasses, no defaults, checked both ways, hashed
    registry.py        @register_dataset / @register_feature / @register_model
    catalog.py         one import line per component module
    data/              iemocap.py, iemocap_splits.py (the split schemes), splits.py, ingest.py,
                       assemble.py, transfer.py, walk.py, manifest.py, audio.py, base.py; emofilm.py
                       (2026-10-20): EmoFilm's happiness, anger and sadness clips, a test corpus, and from
                       2026-11-10 also a training corpus in five film folds (split film_5fold; film_5fold_strat,
                       2026-11-13, every class in every fold; film_5fold_whole, 2026-11-14, the same over whole
                       films: the corpus spells 13 films' titles in two to four ways, so its 55 film IDs are 37 films)
    eval/              metrics.py (UA, WA, F1), stats.py (t intervals, paired bootstrap, P(A>B), Holm)
    runs/              store.py (output folders), provenance.py
    env.py             environment and GPU checks
    cli.py             python -m affect.cli ...
    features/logmel.py, frames.py (2026-10-26: a pretrained encoder's frames), whisper_logmel.py (2026-11-10:
                       Whisper's own log-mel, 128 bands, for the networks; tests/test_whisper_logmel.py compares it
                       with the extractor)
    augment/           settings.py (every augmentation setting), specaugment.py, speed.py (speed
                       perturbation), mixup.py
    models/            cnn.py (the CNN and the shared convolutional front end: normalization layer
                       and activation are settings), cnn_transformer.py, cnn_lif.py (the CNN front end
                       with LIF layers, the hybrid), snn.py (fully spiking), lif.py (the spiking
                       layers), lif_reference.py (the neuron in numpy, for the tests), heads.py (the
                       gender head, the valence and activation head, and the projection head of the
                       contrastive loss), cnn_rnn.py (2026-10-24: the CNN front end with a GRU or LSTM)
    train/             settings.py, data.py (audio in memory, crops, speed-perturbed crops,
                       evaluation segments), loop.py (one job; train.loop.Step is one training step)
    runs/spec.py       a job's five settings sections, validated and hashed
    classical/         openSMILE functionals with an SVM or a TPOT search (own environment):
                       settings.py, functionals.py, methods.py, runner.py, selftest.py; pretrained.py
                       (2026-10-19): pretrained encoders' layers (WavLM, HuBERT and wav2vec 2.0, Base and Large; from
                       2026-10-29 also Whisper large-v3's encoder and AST, which read spectrograms, from 2026-11-02
                       w2v-BERT 2.0, which reads a mel filterbank, from 2026-11-05 Whisper Small's encoder, and
                       from 2026-11-07 BUD-E-Whisper's and Whisper medium's) as
                       feature sets <model>_l<k>, the mean of each
                       layer's frame vectors per utterance, and every frame of a layer for the heads; coldtest.py
                       (2026-10-20): a record's SVMs fitted again, checked against its runs, scored on EmoFilm
    sweep/             design.py (expand a sweep file), enqueue.py, queue.py, worker.py,
                       status.py, smoke.py; week32.py (2026-11-02): week 32's automatic stages and the new encoders'
                       sweeps (python -m affect.sweep.week32 advance, status, choose-layers, encoder-sweeps,
                       check-frames), from validation files only; from 2026-11-05 also Whisper Small's chain, the
                       films of the final records (heads and networks) and check-frames --dataset emofilm; from
                       2026-11-07 BUD-E-Whisper's and Whisper medium's chains (letters b and m)
    analysis/          validation.py: a finished sweep's configurations against its baseline (analyze);
                       groups.py: results by speaker gender and kind, the gender-routed system;
                       selection.py: select a configuration, then read its test results (test-report);
                       architectures.py (2026-10-26): each finalist's and screen base's exact architecture, built
                       as training builds it and printed layer by layer with shapes and parameter counts (node:
                       python -m affect.analysis.architectures, writes artifacts/architectures/)
  tests/               python -m unittest discover -s tests -t .
  scripts/             node: common.sh setup_env.sh check.sh unpack.sh pack.sh worker.sh affect.sh
                             smoke_enqueue.sh (smoke-test, then enqueue, sweeps in order) and
                             gpu_schedule.sh (the weekend schedule of 2026-10-03 to 10-05), both 2026-10-03;
                             smoke_enqueue_files.sh (the same for sweep files given by path, taken out of a pushed
                             archive while workers run, so ~/affect stays as installed), 2026-10-18;
                             pretrained.sh (download-pretrained and extract-pretrained with transformers from
                             ~/venvs/affect_pretrained) and pretrained_night.sh (extract on one GPU, then classical
                             sweeps in parallel), 2026-10-19; coldtest_night.sh (EmoFilm's features, then the cold
                             tests), 2026-10-20; pooling_night.sh (mean and SD pooling and the layer average,
                             then their sweeps), 2026-10-20; night22.sh (the valence and arousal probes and
                             the EmoFilm fine-tuning on CPUs), 2026-10-21; swap_and_restart.sh (stop the workers,
                             install a code archive into ~/affect and check its tree digest, start them again, then
                             smoke-test and enqueue sweeps; run from ~/affect_next), 2026-10-24; order_sweeps.sh
                             (sweeps of equal priority run one after another in the order given, not job by job in
                             turn, by renaming their pending files; run once they are enqueued), 2026-10-29;
                             gpu_week.sh (a week of GPU runs that starts and stops by itself: workers on every free
                             GPU in the nights, GPUs 2 and 3 on weekend days, stop files at 08:00 on weekdays, the
                             automatic stages every 15 minutes; run from a copy outside ~/affect), advance_week.sh
                             (one pass of week 32's automatic stages: python -m affect.sweep.week32 advance, then smoke
                             tests and enqueue)
                             and enc32.sh (AST's and w2v-BERT 2.0's frames, probes and head screens), 2026-11-02;
                             enc32s.sh (EmoFilm's frames for the heads' films, then Whisper Small's probes, layers,
                             frames and head screens), 2026-11-05; enc32x.sh (BUD-E-Whisper's and Whisper medium's
                             probes, layers, frames, EmoFilm's frames and head screens, each step only with room above
                             the workers' 10 GB stop), 2026-11-07
                       PC:   push.ps1 (-Data -Dataset emofilm sends EmoFilm's assembly, 2026-10-20) pull.ps1 (the
                             node's login is read from node.local.txt beside README.md, not in git)
  sweeps/              sweep files (JSON): base configuration, folds, stages
  notebooks/           cnn_3block.ipynb: settings, check, sweep and results of the 3-block CNN
  data/                not synced as code; see data/README.md
    iemocap/raw/         verified copies of the received folders, never edited
    iemocap/manifests/   one manifest per raw folder (path, bytes, SHA-256)
    iemocap/assembled/   what training reads, with MANIFEST.csv and ASSEMBLY.json
    emofilm/assembled/   EmoFilm's 726 clips at 16 kHz (2026-10-20), with MANIFEST.csv, FILMS.csv, SPEAKERS.csv
                         and ASSEMBLY.json
  artifacts/           results, written on the node and pulled back
```

Rules the code enforces (plan 6.1): no .py file outside `src/` and `tests/`; no setting has a
default; one job writes one folder and nothing overwrites anything; no code picks its own output
path; results record the code hash and the data manifest hash that produced them.

Settings added after runs exist (from 2026-09-26). A settings class lists such fields in
`ADDED_FIELDS` with the value that does what the code did before the field existed. A settings
dict must hold every field, or exactly the fields of an earlier date (then the listed values are
used); anything in between is refused, so a new sweep file cannot forget a new field. The hash
leaves an added field out while it holds its earlier value (`affect.settings.canonical_plain`), so
every configuration that ran before keeps its hash and run IDs, whichever form it is written in,
and the jobs still pending in the queue stay valid. Added so far: speed perturbation and mixup
(augment), the normalization layer and activation (model cnn), the gender head and evaluation
segments (train, 2026-09-26), the training-set evaluation after each epoch (train.eval_train,
2026-10-03), the supervised contrastive loss (train.contrastive, 2026-10-15), the external test
(train.external_test, 2026-10-20), the valence and activation head (train.aux_va, aux_va_weight and
aux_va_loss, 2026-10-24: IEMOCAP's two ratings, standardized on the training sessions, as a second target with a
CCC or MSE loss; the run folder then also holds predictions_va_val.csv and predictions_va_test.csv, and the metrics
the concordance correlations), the refit (train.refit and refit_epochs, 2026-10-29: training and validation sessions
together for a fixed number of epochs, the last weights tested; metrics_val.json then says its validation numbers are
not held out) and the warm start on the films (train.warm_start, warm_start_folds, warm_start_epochs and
warm_start_lr, 2026-10-29: after the cold external test, the chosen weights adapted on the other film folds' clips,
each fold scored by a model that never saw its film IDs, into metrics_emofilm_warm.json and predictions_emofilm_warm.csv;
a film with two to four IDs can have clips on both sides, see film_5fold_whole).
Since 2026-11-05 the external test and the warm start also run after a refit (its last weights) and with the heads on
a pretrained encoder's frames, which then read EmoFilm's frames of the same encoder and layer
(artifacts/features/emofilm/<model>_l<k>_frames, extract-frames --dataset emofilm). Since 2026-11-10 the other way
too: a job trained on EmoFilm's film folds scores IEMOCAP's three classes (train.external_test iemocap) and adapts to
IEMOCAP speaker by speaker, each speaker scored by a model adapted on the other nine (train.warm_start iemocap,
warm_start_folds 10), into metrics_iemocap.json, predictions_iemocap.csv and their _warm versions. Since 2026-11-15
train.warm_start emofilm_whole is the films' warm start on folds of whole films (each film ID that spells a film
another way counted as that film, once FILMS.csv passes the check of film_5fold_whole), so no film has clips on both
sides; and the frames' features.normalization frame standardizes each frame over its own dimensions (a layer
normalization without a learned scale or shift, as EmoBox normalizes its frames).

## Commands

On the PC, from the Cowork session or any shell with Python 3.10 or newer, in this folder:

```
PYTHONPATH=src python -m unittest discover -s tests -t .
PYTHONPATH=src python -m affect.cli ingest --dataset iemocap --name <name> --source <folder> --max-seconds 150
PYTHONPATH=src python -m affect.cli assemble --dataset iemocap \
    --source IEMOCAP_full_release=<folder> --source collaborator_wav=<folder> \
    --source phase0_audit=<folder> --max-seconds 150
PYTHONPATH=src python -m affect.cli verify-data --dataset iemocap
PYTHONPATH=src python -m affect.cli data-summary --dataset iemocap
```

`ingest` and `assemble` stop at `--max-seconds` and continue where they stopped when run again;
repeat until they print `"phase": "finalized"`.

Sending to the node (PC, PowerShell), then installing there:

```
powershell -ExecutionPolicy Bypass -File "C:\Affective Computing\affect\scripts\push.ps1" -Data
ssh <user>@<node>                         # the login in node.local.txt
bash ~/affect_incoming/unpack.sh affect_code_<utc>.tar.gz
bash ~/affect_incoming/unpack.sh affect_data_iemocap_<utc>.tar
bash ~/affect/scripts/setup_env.sh        # once: builds ~/venvs/affect
bash ~/affect/scripts/check.sh            # tests, verify-data, env-check on 4 GPUs
```

unpack.sh moves the old code aside into `~/affect_incoming/replaced/` instead of deleting it (since 2026-10-26: the
node's home is NFS, where a file a running process holds open cannot be deleted, and the install of 2026-10-24
stopped half way on one), and deletes those copies at the next install where nothing holds them. Code is installed
into `~/affect` only while no session of ours runs from it.

Results back to the PC: `bash ~/affect/scripts/pack.sh <path under artifacts/>` on the node,
then `pull.ps1 <name it prints>` on the PC. Several folders go in one archive (one pull, one
password prompt): `cd ~/affect/artifacts && bash ~/affect/scripts/pack.sh runs/<a> runs/<b> sweeps/<a> sweeps/<b>`;
include each sweep's `sweeps/<id>` record, which `analyze` needs. A sweep pulled before it
finished (a filler stage still pending) gets the rest later with
`bash ~/affect/scripts/pack.sh --after <name of the earlier archive> runs/<id>`: only files that
archive did not hold are packed (pull.ps1 refuses to overwrite), and a file it holds with other
content stops the pack. The earlier archive must still be in `~/affect_outgoing`. A sweep pulled in
more than two parts (the LIF screens, which run over several nights) needs every earlier archive of
it: `--after` may be given once per archive, `pack.sh --after <first> --after <second> runs/<id>`.

Checking that two copies of the code are the same (the "tree digest" quoted in HANDOFF.md and
VERIFICATION_LOG.md): run in the copy's root folder

```
find . \( -path ./data -o -path ./artifacts -o -path ./queue -o -path ./logs -o -path ./CODE_VERSIONS.log -o -name __pycache__ \) -prune -o -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | cut -c1-16,65- | sha256sum | cut -c1-64
```

`LC_ALL=C` matters: the node's shell sorts file names in English order, which gives a different
digest for identical files (VERIFICATION_LOG entry 15). In `~/affect_next` also prune
`-path ./artifacts_preflight`, the 2026-09-26 pre-flight's own results (entry 22). CODE_VERSIONS.log exists only on the node
(unpack.sh writes it) and is left out.

## Running a sweep on the node

A sweep is a file in `sweeps/` (JSON): the complete base configuration, the folds, and stages
of configurations to try (plan 5.2). Every command below runs on the node, from any folder.

```
CUDA_VISIBLE_DEVICES=0 bash ~/affect/scripts/affect.sh smoke --sweep-file sweeps/cnn_screen_2.json --expected-gpus 1
bash ~/affect/scripts/affect.sh enqueue --sweep-file sweeps/cnn_confirm_1.json
bash ~/affect/scripts/affect.sh enqueue --sweep-file sweeps/cnn_screen_2.json
tmux new -d -s gpu0 "bash ~/affect/scripts/worker.sh 0 3"
tmux new -d -s gpu1 "bash ~/affect/scripts/worker.sh 1 3"
tmux new -d -s gpu2 "bash ~/affect/scripts/worker.sh 2 3"
tmux new -d -s gpu3 "bash ~/affect/scripts/worker.sh 3 3"
bash ~/affect/scripts/affect.sh status --sweep cnn_confirm_1 --top 20
bash ~/affect/scripts/affect.sh analyze --sweep cnn_confirm_1 --confidence 0.95 --n-boot 2000 --seed 20260926 --top 20
bash ~/affect/scripts/affect.sh select --sweep cnn_confirm_1 --config <first 12 characters of the chosen hash> --name cnn_final_1 --reason "<one sentence>"
bash ~/affect/scripts/affect.sh test-report --selection cnn_final_1 --confidence 0.95
```

From night 7 the workers start at night with the 10 am stop timer (see "Nights only" below): the line
is `artifacts/analyses/night7_prep_20260930/lines/8_evening_start.txt`, which also puts back any job a
dead worker left in `queue/running`.

`compare-runs` checks that the code reproduces earlier runs:
`bash ~/affect/scripts/affect.sh compare-runs --sweep cnn_regression_1 --differences-shown 3`
compares every finished run of the sweep with every folder of the same run ID in the other sweeps
(same configuration, fold and seed): validation predictions byte for byte, validation metrics
exactly without the per-epoch wall-clock times, and the two test files by SHA-256 only, never
parsed. It ends SAME (exit 0; every run identical to every copy, each with a copy made by other
code), DIFFERENT (exit 1) or INCOMPLETE (exit 3: runs still to finish, run it again later), and
saves `artifacts/checks/compare_runs_<sweep>_<utc>/` unless the verdict is INCOMPLETE. A sweep that
repeats only some earlier runs ends DIFFERENT by design: cnn_confirm_3's base repeats cnn_confirm_2's
25 runs of the same configuration, and its 19 candidates' 475 runs are new. There the table's rows are
what count: line 6 of `artifacts/analyses/night7_prep_20260930/lines` prints how many runs have a copy,
how many of those are the base's, and how many are identical to a copy made by other code, and
`base_repeat_check.py` in `night7_prep_20260930` checks the saved report run by run. Such a sweep is
DIFFERENT, and so saved, as soon as one new run exists: the report to check is the one made after all
of its runs finished (the check fails on any other).

From 2026-11-17 a run whose settings say `train.save_weights` `final` (a field added with its earlier value `none`,
so every configuration without it keeps its hash) also holds `weights.pt`, the weights behind its validation and
test predictions (taken before any external test or warm start), and `weights.json` with the file's SHA-256.
`bash ~/affect/scripts/affect.sh check-weights --run artifacts/runs/<sweep>/<run> --device cuda --tolerance 0.001`
rebuilds the run's model as training built it, loads the saved weights, predicts its validation and test utterances
again and compares them with the run's own files (exit 0 when every predicted class is the same and no probability
differs by more than the tolerance; whether the text is identical is reported too); the report goes to
`artifacts/checks/check_weights_<run>_<utc>/`, never into the run folder.

`select` records the chosen configuration in `artifacts/selections/<name>/` and refuses unless a
finished `analyze` report of the sweep exists; a selection is never overwritten. `test-report`
then reads the test files of that configuration's runs only (test UA, WA, macro-F1 with t
intervals over seeds, per-class recall, UA by gender and kind) and saves
`artifacts/test_reports/<name>_<utc>/`. Nothing else in the code reads a test file's values
(`compare-runs` only hashes them).

Data protocols. The data section of a configuration names the label set (`four_merged`,
`four_without_excited`, `five`, `six`, `seven`), the subset (`all`, `impro`, `script`) and the split;
`src/affect/data/iemocap_splits.py` lists the 21 splits and what each holds out (twelve for
night 2, nine more from the literature review for night 4: random validation from the
training sessions, test session as validation (a labeled measurement, never a result), Session 5
as test, a quarter and three quarters of the training data, a script held out and its control,
within-speaker folds, and speaker enrollment). A sweep holds
one data protocol and lists exactly that split's folds (enqueue refuses anything else), so every
comparison inside a sweep is on the same validation sets. The baseline under every other protocol
is in `sweeps/cnn_protocol_*.json`, `sweeps/cnn_classes_*.json` and `sweeps/cnn_subset_*.json`
(600 jobs, priority 90). To smoke-test and enqueue all of them, stopping at the first problem:

```
cd ~/affect && for f in sweeps/cnn_protocol_*.json sweeps/cnn_classes_*.json sweeps/cnn_subset_*.json; do CUDA_VISIBLE_DEVICES=0 bash ~/affect/scripts/affect.sh smoke --sweep-file "$f" --expected-gpus 1 && bash ~/affect/scripts/affect.sh enqueue --sweep-file "$f" || { echo "STOPPED AT $f"; break; }; done
```

`analyze`, once a sweep has finished, compares every configuration with the same sweep's baseline
on the seeds they share: t intervals over seeds, a paired bootstrap that resamples seeds and
validation utterances, P(better), and Holm's correction across the comparisons. It reads
validation files only and saves `artifacts/analysis/<sweep_id>_<utc>/` (report.json, report.txt,
provenance.json). It compares within one sweep, and it needs scipy, so it runs on the node or in
the Cowork container, not in the PC's Python.

Night 1 (2026-09-25) ran `cnn_screen_1`, `cnn_screen_1_seeds` and `cnn_screen_1_random2`, 1,755
jobs. Night 2 (2026-09-25, 7:17 pm, to 10:26 am the next day) ran, highest priority first: `cnn_confirm_1`, the
baseline under every new data protocol, `cnn_grid_1`, the planned part of `cnn_screen_2`, the two
tuning-transfer sweeps, and the 200 extra configurations of `cnn_screen_2` as filler (HANDOFF.md
has the numbers). Screening uses 3 seeds per configuration from night 2 on. Night 3 (2026-09-26, 1:33 pm, to 3:40 pm the next day)
ran `cnn_confirm_2` on new seeds, the two confirmed finalists under every protocol (`cnn_tuned_*`),
`cnn_grid_2` and `cnn_screen_3`; HANDOFF.md has the numbers. Night 4 needs the night-4 code (written 2026-09-26 while night 3 ran):
`cnn_regression_1` first (configurations that ran before, which must give identical results), the
normalization-layer and activation study, augmentation and evaluation segments, the gender head,
the nine literature splits, more mel bands, and the first CNN + Transformer screen; the classical
sweeps run beside it on CPUs. Night 5 needs no new code, only sweep files: `cnn_transformer_screen_2`
(priority 100), `cnn_norm_final_2` (99), and the three night-3 finalists under every other split,
class set and subset (`cnn_tuned2_*`, priorities 98 to 72, one priority per sweep so that each
finishes before the next starts; the script-held-out pair lists only its 14 folds whose test set
holds a sad utterance). The 2,896 extras queued since nights 3 and 4 (priority 20) come after them.

The queue is meant to hold more than a night's work, most important first: workers always take
the highest-priority pending job, so a sweep enqueued later at a higher priority runs next without
stopping anything, as long as it needs no new code. Jobs of equal priority take turns across their sweeps (job 0
of each sweep, then job 1 of each), so a night that ends early leaves every one of those sweeps without its last jobs;
`scripts/order_sweeps.sh <sweep id> ...` (2026-10-29) renames their pending files so that they run one sweep after
another, in the order given, instead. In the morning, either let the rest run or
`touch ~/affect/queue/STOP` (from night 7 the stop timer does this at 10 am): each worker finishes
its current job and exits, and the pending jobs wait. Before pushing new code, stop every worker that way and wait until `tmux ls` lists no gpu
session (a running worker keeps the code it started with). Then `rm ~/affect/queue/STOP` before
starting workers again, because a worker exits at once while that file exists.

Nights only (from night 7, 2026-09-30, at Harrison's request): the line that starts the workers also
starts a timer, the tmux session `stopat10`, which sleeps until 10 am Pacific, touches
`~/affect/queue/STOP` and closes itself. The workers finish their current jobs and exit; the pending
jobs wait for the next evening, when the same line removes STOP, starts the workers and sets the next
timer (`artifacts/analyses/night7_prep_20260930/lines/8_evening_start.txt`). The timer is a
one-shot sleep, not a daemon: `tmux kill-session -t stopat10` cancels it. When the queue empties
before 10 am the workers exit on their own; the morning check (line 6) then sets STOP and cancels the
timer itself.

A week that runs by itself (from 2026-11-02): `scripts/gpu_week.sh`, started once from a copy outside `~/affect` with
the week's end as `WEEK_END` (epoch seconds), looks every 5 minutes and starts 3 workers on each GPU that may run and
that no other user is on, whenever jobs are pending: weekday nights from 18:00 (or the hour in `NIGHT_START`; week 32
runs from 21:00) to 08:00 (or the hour in `NIGHT_END`), weekend days GPUs 2 and 3 (none with `WEEKEND=nights`, which
gives Saturday and Sunday the weekday hours), weekend nights every free GPU; from 2026-11-13 week 33 runs every free
GPU from 20:00 to 10:00 with weekends nights only. At a weekday night's end it writes each GPU's stop file, and at the
end `queue/STOP`.
Every 15 minutes it also starts `scripts/advance_week.sh` in its own tmux session (if
`artifacts/advance_week32/ENABLED` exists): `python -m affect.sweep.week32 advance` writes each next stage's sweep file from
validation files only (a screen's two best configurations confirmed on new seeds, then the record's refit, speaker
folds, script splits and other setups; from 2026-11-05 also each final record's films, the refit with EmoFilm scored
cold and then warm on its film folds), and each new file is smoke-tested and queued. The decisions and the files go
to `artifacts/advance_week32/`; `affect_python -m affect.sweep.week32 status` shows every chain. Removing the ENABLED file pauses
the stages; `tmux kill-session -t week32` ends the week's run early. A GPU is left alone while anything but our affect
runs is on it, and can be reserved for other work with `queue/RESERVED_gpu<g>`: it gets no workers until an hour passes
with nothing else on it (the file is then removed), or until the file is removed by hand. A GPU whose workers stopped
after 5 failed jobs in a row, or for lack of disk, is held (`queue/HELD_gpu<g>`, with the reason) until the file is
removed.

`smoke` tries every configuration of the sweep for one training step, runs a short real job (also
one for the first global- and the first speaker-normalized configuration, whose statistics a real
job computes itself), and times the base configuration; it must end with SMOKE OK before anything is enqueued.
`worker.sh <gpu> <processes>` pins its processes to one card with CUDA_VISIBLE_DEVICES; each
takes jobs until the queue is empty, and every job ends with a line starting JOB DONE or
JOB FAILED in `logs/worker_gpu<g>_<n>_<utc>.log`. `touch ~/affect/queue/STOP` makes every worker
exit after its current job. A worker also stops by itself after 5 failed jobs in a row, so a
problem that fails every job leaves the rest of the queue pending; once it is fixed,
`bash ~/affect/scripts/affect.sh requeue-failed --sweep cnn_screen_1` puts the failed jobs back.
Each job writes `artifacts/runs/<sweep_id>/<run_id>/`: spec, validation and test metrics, per-utterance predictions, timing, provenance and its log. `status` reads only
validation results.

Classical baselines (from 2026-09-26; `src/affect/classical/`). openSMILE functionals with an
SVM or a TPOT search run on CPUs in their own environment, `~/venvs/classical`, so the training
environment never changes. Once: `bash ~/affect/scripts/setup_classical_env.sh`, then
`bash ~/affect/scripts/classical.sh classical-selftest --dataset iemocap --label-set four_merged --subset all --n-jobs 4`
(must end with CLASSICAL SELFTEST OK). Then, once per feature set,
`bash ~/affect/scripts/classical.sh extract-functionals --dataset iemocap --label-set seven --subset all --feature-set eGeMAPSv02 --workers 16`
(into `artifacts/features/`), and a classical sweep file (`sweeps/classical_*.json`) runs in its own
tmux session with `bash ~/affect/scripts/classical.sh classical --sweep-file sweeps/classical_svm_1.json --max-consecutive-failures 3`.
It records the sweep and writes run folders like the GPU jobs, so `status`, `analyze`, `select` and
`test-report` read it; running the same file again resumes it. `enqueue` and `smoke` refuse
classical files.

Pretrained encoders (from 2026-10-19; `src/affect/classical/pretrained.py`). WavLM Base+, HuBERT Base and wav2vec
2.0 Base, and WavLM Large, HuBERT Large and wav2vec 2.0 Large, pretrained on unlabeled speech and frozen, give each
utterance one vector per hidden layer (the mean of the layer's frame vectors), and each layer is a feature set of the
classical pipeline, `<model>_l0` to `<model>_l12` (Base) or `<model>_l24` (Large); `pretrained_night.sh
--label-set four_merged` extracts the utterances of four_merged (which hold three_no_neutral's) instead of those
of all seven classes. From 2026-10-29, `whisper_large_v3` (openai/whisper-large-v3's encoder, 33 hidden states of
1280) and `ast_audioset` (MIT/ast-finetuned-audioset-10-10-0.4593, 13 of 768) read the log-mel spectrogram their own
feature extractors make; an utterance longer than the model's window is cut into the fewest equal pieces that fit,
and only the outputs that cover its samples are pooled (`affect.classical.pretrained.load_spectrogram_encoder`). From
2026-11-02, `w2v_bert_2` (facebook/w2v-bert-2.0, a Conformer pretrained without labels, 25 hidden states of 1024)
reads the 80-band mel filterbank its feature extractor makes, the whole utterance at once, and only the frames its
attention mask marks real are kept. From 2026-11-05, `whisper_small` (openai/whisper-small's encoder, 13 hidden states
of 768, 80 mel bands) is read exactly as large-v3 is, and from 2026-11-07 `bud_e_whisper` (laion/BUD-E-Whisper, Whisper
Small fine-tuned to caption emotional speech, the same shape) and `whisper_medium` (openai/whisper-medium, 25 hidden
states of 1024) too. From 2026-11-17, `whisper_large_v3_random` is the random-weight control: Whisper large-v3 built
from its own snapshot's configuration with the weights the library draws for a new model under a fixed seed
(`affect.classical.pretrained.RANDOM_SEEDS`), never trained and never reading the checkpoint; everything else is
whisper_large_v3's, and its records hold the random weights' SHA-256 where a checkpoint's file hash stands for the
others. `extract-frames` writes every frame of chosen layers for the heads
(`affect.features.frames`): the waveform encoders' and Whisper's frames at 50 a second, w2v-BERT 2.0's at 50, and AST's
at 10 (each time column's patch tokens averaged over the frequency rows); an utterance's frames average to its probe
vector of the same layer. transformers and huggingface_hub live in their own folder, `~/venvs/affect_pretrained`
(`pip install --target ... --no-deps` with the versions pip's dry run listed), so `~/venvs/affect` is not changed;
`scripts/pretrained.sh` runs `download-pretrained` (into `~/cache/huggingface`) and `extract-pretrained` with it,
and `scripts/pretrained_night.sh` extracts the models on one GPU, then runs the classical sweeps
(`sweeps/classical_pretrained_<model>_<setup>_1.json`) at once. From 2026-10-20, `extract-pretrained` takes
`--pooling mean` (the layers' mean vectors, as before) or `--pooling mean_sd` (`<model>_l<k>_msd`: each layer's mean
and SD over its frames, side by side), and `derive-pretrained --kind layer_average` writes `<model>_lavg`, the mean of
every layer's mean vector; `scripts/pooling_night.sh` makes both and runs their sweeps
(`sweeps/classical_pooling_<model>_<setup>_1.json`), after checking that 8 GiB are free on the disk of `artifacts/`.

EmoFilm cold test (from 2026-10-20; `src/affect/data/emofilm.py`, `src/affect/classical/coldtest.py`). EmoFilm
(Parada-Cabaleiro et al. 2018) is a test corpus here: its happiness, anger and sadness clips (726 of 1,115; fear and
disgust left out, and it has no neutral) as IEMOCAP's hap+exc, ang and sad, assembled on the PC by
`artifacts/analyses/night20_prep_20261020/assemble_emofilm.py` (ffmpeg to 16 kHz) and sent with `push.ps1 -Data
-Dataset emofilm`. `extract-pretrained` and `extract-functionals` take `--dataset emofilm --label-set
three_no_neutral --subset all`, and `bash ~/affect/scripts/classical.sh cold-test --selections <record> [...]
--target emofilm --label-set three_no_neutral --subset all` fits each record's SVMs again on IEMOCAP, one per fold,
checks each against its run (validation UA, and every validation and test prediction), and scores EmoFilm with
EmoFilm's features z-scored per language and gender, and over the whole corpus, into `artifacts/coldtests/`.
`scripts/coldtest_night.sh` does the extractions and the cold tests in one tmux session. The trained models score
EmoFilm when their sweep sets `train.external_test` to `emofilm` (added 2026-10-20; three-class jobs whose
normalization is not by speaker, and from 2026-10-24 four-class ones too): after the IEMOCAP test set, the chosen
epoch's model scores EmoFilm's clips into `metrics_emofilm.json` and `predictions_emofilm.csv` of the run folder, and
changes no IEMOCAP number. A four-class model gives each clip the most probable of EmoFilm's three classes (its neu
output left out); `metrics_emofilm.json`'s `strict` part scores its own choice over the four, neu an error.
From 2026-10-21, `classical.sh emofilm-finetune --selections <record> [...] --film-folds 5`
(`src/affect/classical/finetune.py`) fits a record's SVMs again the same way, then, with EmoFilm's films in film
folds (each held out in turn), scores the held-out films three ways: the IEMOCAP models as they are (cold), each
fitted again with the other films' clips added (adapted), and an SVM on the other films alone, into
`artifacts/finetune/`.

Valence, activation and dominance (from 2026-10-21; `src/affect/classical/va.py`). `classical.sh va-probe --models
<model> [...] --dataset iemocap --label-set four_merged --subset all --split leave_one_session_out` fits ridge
regressions of each utterance's evaluators' mean ratings (1 to 5, IEMOCAP's EmoEvaluation files) on every layer of an
encoder, z-scored per speaker; the penalty and the layer are chosen on validation by the concordance correlation
coefficient (CCC), and only the chosen layers predict their test utterances, into `artifacts/va/`.
`scripts/night22.sh` runs both splits of the probes and the fine-tuning of WavLM Large's two three-class records.

Nothing in this project uses `/scratch` on the node. The environment is `~/venvs/affect`, model
weights go to `~/cache/huggingface`, and the data to `~/affect/data/iemocap/assembled` (and
`~/affect/data/emofilm/assembled`).
