# Protocol and controls

Every run of the project follows the rules on this page, and the paper (its version of 2026-11-23) reports runs made
under them. They are also the controls my project partner uses, so that the same data, folds and seeds give the same
splits and the same random draws on any machine. Each control can be checked by a hash that every run records in its
`provenance.json`.

## Data

IEMOCAP: five sessions of improvised and scripted dialogs, each recorded by one woman and one man. IEMOCAP is licensed
and is not in this repository: request it from its owners at USC SAIL (https://sail.usc.edu/iemocap/), then build the
project's copy with `python -m affect.cli ingest` and `python -m affect.cli assemble` (see the README). A model hears
only the audio of one utterance, at 16 kHz, and no transcript is used.

| Class set | Classes | Utterances |
| --- | --- | --- |
| Four classes (the main set) | neutral 1,708; happy with excited 1,636; angry 1,103; sad 1,084 | 5,531 (2,943 improvised, 2,588 scripted) |
| Three classes (for the cross-corpus films) | happy with excited, angry, sad | 3,823 |

Each label is IEMOCAP's own majority label, with excited merged into happy. The assembled copy's manifest has SHA-256
`d6c6aefc...`, recorded in every run as `data_manifest_sha256`.

EmoFilm holds 1,115 clips cut from films in their original English versions and their Spanish and Italian dubbings. It
has no neutral class, so only the three classes it shares with IEMOCAP are used: 726 clips. Its file list spells some
films' titles in several ways, so the 55 film IDs of these clips are 37 films. `SAME_FILM` in
`src/affect/data/emofilm.py` maps the spellings as reviewed by hand, and the code checks the corpus's `FILMS.csv`
against that review before it deals any fold. EmoFilm is not in this repository either.

## Folds

The split schemes are in `src/affect/data/iemocap_splits.py` and `src/affect/data/emofilm.py`. Each run records the
hash of its split's folds as `folds_hash`. The main evaluation uses the speaker-specific folds; the others are checks
and controls.

| Folds (split) | Folds | What they hold out | Folds hash | Use |
| --- | --- | --- | --- | --- |
| Speaker-specific (`leave_one_speaker_out`) | 10 | one speaker tests, the other speaker of that session validates, the eight speakers of the other sessions train; the refit trains on the nine speakers other than the test speaker | `28d0bbb5` four classes, `d83e3b70` three | the main evaluation |
| Session-specific (`leave_one_session_out`) | 5 | fold k tests session k, validates on session k + 1 (session 1 for fold 5), trains on the other three, so the test speaker's dialog partner is also out of training | `13d21ab6` four classes, `a2f6dd38` three | the search, the layer probe and a check |
| Speaker-agnostic (`utterance_5fold`) | 5 | utterances dealt into five groups by session, speaker and class, so every test speaker is also heard in training | `7da94e15` four classes, `95f824d3` three | a check |
| Speaker-specific, improvised only (`leave_one_speaker_out_train_impro`, from 2026-11-10) | 10 | as speaker-specific, but training and validation use improvised utterances only; the whole held-out speaker is tested, so its scripted utterances test scripts no training utterance holds | `1d395a67` | the improvised-only comparisons (families I33 and R33) |
| Script held out (`leave_one_session_out_script_held_out`) | 15 | each fold tests one session's utterances of one script and keeps that script out of training and validation | `755edb5b` | the script control (family X32) |
| Other script held out (`leave_one_session_out_other_script_held_out`) | 15 | the same test utterances, with another script kept out instead | `cd188ae7` | the script control (family X32) |
| EmoFilm's whole films (`film_5fold_whole`, from 2026-11-14) | 5 | the 37 films dealt into five folds that each hold all three classes: first the films with a sad clip, then those with an angry clip, then the rest, each run in order of name, the k-th film to fold k mod 5; a fold tests one, validates on the next and trains on the other three | `368e6ba9` | the cross-corpus evaluation |

One script fold, session 5 script 3, holds no sad utterance, so macro accuracy is not defined on it and the script
comparisons read the other 14 folds.

## Cross-corpus evaluation

From IEMOCAP to EmoFilm, each refitted model labels every one of the 726 clips with the most probable of the three
shared classes, without further training (zero-shot). In the adapted condition, the model first trains for 10 more
epochs, a number fixed in advance, at a tenth of its learning rate on four of the five whole-film folds, then labels
the fifth, so no clip is labeled by a model trained on its film. The dubbing actors voice several films, so 231 of the
726 clips have a speaker who also appears in the adaptation folds. From EmoFilm to IEMOCAP, each model trains on the
clips in the five whole-film folds and labels IEMOCAP's 3,823 three-class utterances, zero-shot and after the same
adaptation on the nine other speakers.

## Seeds

A seed fixes the first weights, the training crops and the batch order; it is in each run's `spec.json` and in its run
ID. Screens use seeds 1, 2 and 3, and confirmations seeds 6 to 10, in session-specific folds. Speaker-specific folds
became the main setup after an earlier round had tested the same configurations in them on seeds 6 to 10, so every
record of a network or head in speaker-specific folds that the paper reports is a new run, on seeds 11 to 15. Each of
them was run again on seeds 16 to 20 (the record's name with `_s16`), as was every record on EmoFilm, and every tested
comparison was repeated on these seeds under the same rule: of the 129 comparisons that are not between two SVMs, 123
reach the same verdict. The SVMs are deterministic and have one run per fold. Smoke tests use seed 1.

## Choosing and the refit

Every setting, encoder layer and training length is chosen on validation data, and no test file informs a choice. The
heads' settings were chosen from 31 configurations (a base and 30 drawn at random), run on validation in
session-specific folds on seeds 1 to 3; the best two were confirmed on seeds 6 to 10, and the better of the two is the
record. The networks were searched more widely and less evenly: the search record holds 1,106 distinct configurations
of the CNN, 286 of the three-block CNN, 287 of the CNN + Transformer, 296 of the CNN + LIF and 21 of the CNN with a
recurrent layer. Whisper large-v3's layer 31 was chosen by an SVM probe of every layer on validation in
session-specific folds. EmoBox's head chooses its hidden width (128 or 256) and learning rate (0.001 or 0.0001) on
validation; it chose 256 and 0.001 on both layers it was run on.

A record is then refitted: retrained on training plus validation (the nine speakers other than the test speaker, or
four sessions) for a fixed number of epochs, the median, rounded half up, of the best epochs of its validation runs,
and tested once. Only refits are reported. An SVM keeps the C and kernel width it chose on validation. The refit is
recorded in `spec.json` as `train.refit` and `refit_epochs`.

## Pre-specified analysis plan

Before any run, a rule file fixed which runs are made, which test files are read and which comparisons are tested.
Each rule's SHA-256 and UTC time were recorded when it was fixed, and a revision made before any run is recorded in
its `.sha256` file with what it changed. The rule files are kept with the results under `artifacts/analyses/`
(`week32_prep_20261102`, `week33_prep_20261109` and `week34_prep_20261117`), outside git. Four families of comparisons
(LH33, LH34, RA34 and RW34) were added after earlier results had been read, to answer questions those results raised.

| Rule file | SHA-256 (first 16) | Fixed (UTC) | What it governs |
| --- | --- | --- | --- |
| `RULE_week32.txt` | `6728d0207623160c` | 2026-11-03T04:38:39Z | the heads' searches and confirmations, session-specific refits, speaker-agnostic heads, K32, X32 |
| `RULE_week33.txt` | `b0e43f13a5ea1a1e` | 2026-11-10T04:58:38Z | week 33: speaker-specific folds, three classes, speaker-agnostic networks; families H33, P33, N33, L33, B33 and their c versions |
| `RULE_week33_addendum1.txt` to `addendum9` | in their `.sha256` files | 2026-11-10T06:04:59Z to 2026-11-15T09:38:26Z; revised before any run: addendum 8 at 2026-11-14T06:23:31Z | improvised-only folds, the films, Whisper's spectrogram, seeds 16 to 20, the schedule (1, 4, 5, 7, 8, 9: runs; 2, 3, 6: hours) |
| `RULE_week33_addendum10.txt` | `a31b120f4261886d` | 2026-11-15T23:52:56Z | the speaker-specific models on the films (FW33, FC33, FA33) and EmoBox's head on layer 31 (LH33) |
| `RULE_week34_R1.txt` | `6743e0fd5d65e172` | 2026-11-17T08:36:34Z | week 33's other families on seeds 16 to 20 |
| `RULE_week34_R2.txt` | `de848f5ed251cc65` | 2026-11-17T10:58:20Z; revised before any run at 2026-11-18T08:26:26Z, 2026-11-18T09:03:02Z, 2026-11-20T22:33:11Z | the random-weight encoder (RW34) |
| `RULE_week34_R3.txt` | `3a00cfbe50165fc9` | 2026-11-17T09:34:29Z; revised before any run at 2026-11-17T09:41:47Z | EmoBox's head on layer 32 (LH34) |
| `RULE_week34_R4.txt` | `c8b8c2a973e572e6` | 2026-11-17T09:34:29Z; revised before any run at 2026-11-17T09:41:47Z | the recipe control (RA34) |
| `RULE_week34_R5.txt` | `e5c0d553d67a544b` | 2026-11-17T10:27:28Z; revised before any run at 2026-11-18T09:03:02Z, 2026-11-20T21:02:33Z, 2026-11-20T22:33:11Z | the reruns with weights saved |

## Scores

Macro accuracy, the mean of the per-class recalls (called UA in the code and in older records), is the main score.
Macro-F1, accuracy (WA), the recall of each class and the score of every test speaker are reported beside it. A
record's score is the mean over its seeds of the mean over its folds. Every number is recomputed from a run's
`predictions_test.csv` and checked against its `metrics_test.json`, then rounded half up (macro accuracy to 4
decimals, differences to 2 decimals of a point).

## Statistics

Two records are compared with a paired bootstrap of 2,000 resamples: the test utterances of each fold are resampled
with replacement, with the same resample for both records, and the seeds of each record are resampled independently.
The result is the difference in macro accuracy with its 95% percentile interval and a two-sided p value, twice the
smaller share of resamples on either side of zero (at least 0.0005). Holm's method corrects the p values within each
family of comparisons fixed in advance; each family has a short name, such as N33 for the designed networks against
the baseline. A difference is called detectable only when Holm's p is below 0.05; otherwise it is reported as no
detectable difference. Two records are called equivalent only when the whole interval lies within 2 points. Because
the utterances of one dialog are not independent, every comparison is repeated with whole dialogs resampled together
(whole films for the cross-corpus families). Post hoc checks, made on test files that had already been read, inform no
choice.

## Code and machine

Each run records the SHA-256 of its code (`code_sha256`, over the Python files of `src/affect`) and the code archive
it came from (`pushed_code_version`); [recall.md](recall.md) shows which commit of this repository holds the code of
the records in [models.md](models.md). Every network and head was trained with AdamW in bfloat16 mixed precision on
one NVIDIA H100 NVL GPU with torch 2.14.0. On the same code and machine a run repeats exactly, except the Transformer
head on Whisper large-v3 ([recall.md](recall.md)). On another machine small numerical differences are possible, so
shared runs are compared prediction by prediction against an agreed tolerance.
