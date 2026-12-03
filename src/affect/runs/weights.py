"""A run's saved weights checked against its own predictions (added 2026-11-17, week 34's R5).

A run trained with train.save_weights final holds weights.pt and weights.json (affect.train.loop.saved_weights): the
weights behind its predictions_val.csv and predictions_test.csv. check() reads weights.pt and checks its SHA-256 and
size against weights.json; rebuilds the run's data, fold, features, normalizer and model from its spec.json exactly
as affect.train.loop.train_job builds them (the same functions, called the same way); loads the saved weights into
the model, strictly (every tensor named, every shape equal), and, where the normalizer keeps statistics (global or
speaker), compares the saved ones with those rebuilt from the data; predicts the validation and the test utterances
as train_job's last pass does; and compares what it writes, predictions_csv's text, with the run's own files. The
weights pass when, for both files, the utterances and labels are the same and every predicted class is the same, with
no probability more than the tolerance given away (the files print six decimals; 0.001 for R5); whether the text is
identical is reported too. It never writes into the run folder: the command check-weights saves its report under
artifacts/checks/.

    python -m affect.cli check-weights --run artifacts/runs/<sweep_id>/<run_id> --device cuda --tolerance 0.001
"""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np



def _rows(text: str) -> list:
    return list(csv.DictReader(io.StringIO(text)))


def compare_predictions(recorded: str, again: str, tolerance: float) -> dict:
    """The run's predictions file against the one made again: the same utterances, labels and predicted classes,
    and the largest difference between their probabilities."""
    a, b = _rows(recorded), _rows(again)
    same_rows = ([r["utt_id"] for r in a] == [r["utt_id"] for r in b]
                 and [r["label"] for r in a] == [r["label"] for r in b])
    columns = [c for c in (a[0].keys() if a else []) if c.startswith("prob_")]
    if not same_rows or columns != [c for c in (b[0].keys() if b else []) if c.startswith("prob_")]:
        return {"utterances": len(a), "same_utterances": False, "ok": False}
    pa = np.array([[float(r[c]) for c in columns] for r in a])
    pb = np.array([[float(r[c]) for c in columns] for r in b])
    same_pred = int(sum(x["pred"] == y["pred"] for x, y in zip(a, b)))
    largest = float(np.abs(pa - pb).max()) if len(a) else 0.0
    return {"utterances": len(a), "same_utterances": True, "same_predicted_class": same_pred,
            "largest_probability_difference": largest, "identical_text": recorded == again,
            "ok": same_pred == len(a) and largest <= tolerance}


def check(run_dir: Path, device, tolerance: float, log=print) -> dict:
    import torch

    from affect.data.splits import assign
    from affect.registry import FEATURES, MODELS
    from affect.runs.spec import check_job, config_hash, input_width, validate_job
    from affect.train.data import job_source, prepare
    from affect.train.loop import (make_aux_head, make_normalizer, make_va_head, predict, predictions_csv,
                                   segment_samples)

    run_dir = Path(run_dir)
    spec = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "weights.json").read_text(encoding="utf-8"))
    blob = (run_dir / "weights.pt").read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    if sha != meta["sha256"] or len(blob) != meta["bytes"]:
        raise ValueError(f"{run_dir}/weights.pt: SHA-256 {sha} and {len(blob)} bytes, weights.json says "
                         f"{meta['sha256']} and {meta['bytes']}")
    job = validate_job(spec["settings"])
    if config_hash(job) != spec["config_hash"]:
        raise ValueError(f"{run_dir}: the settings do not hash to the run's config_hash")
    ts = job.train
    if ts.save_weights != "final":
        raise ValueError(f"{run_dir}: train.save_weights is {ts.save_weights!r}, not final")
    prepared = prepare(job.data_name, job.data)
    check_job(job, prepared.sample_rate)
    fold = next((f for f in prepared.folds if f.name == spec["fold"]), None)
    if fold is None:
        raise ValueError(f"no fold {spec['fold']!r}")
    roles = assign(prepared.utterances, fold)
    train_rows = np.array([prepared.position[u] for u in roles["train"]], dtype=np.int64)
    val_rows = np.array([prepared.position[u] for u in roles["val"]], dtype=np.int64)
    test_rows = np.array([prepared.position[u] for u in roles["test"]], dtype=np.int64)
    if ts.refit == "train_and_val":
        train_rows = np.concatenate([train_rows, val_rows])
    features = FEATURES.get(job.features_name).target(job.features, prepared.sample_rate, device)
    source, rate = job_source(job, prepared)
    stats_rows = np.arange(len(prepared.utterances)) if job.features.normalization == "speaker" else train_rows
    normalizer = make_normalizer(job.features.normalization, features, prepared, stats_rows, ts.eval_batch_size, device,
                                 source)
    model = MODELS.get(job.model_name).target(job.model, input_width(job), len(prepared.class_names)).to(device)
    aux_head = make_aux_head(ts, model, device)
    va_head = make_va_head(ts, model, device)
    payload = torch.load(io.BytesIO(blob), map_location=device, weights_only=True)
    model.load_state_dict(payload["model"], strict=True)
    for name, head in (("aux_head", aux_head), ("va_head", va_head)):
        if (head is None) != (name not in payload):
            raise ValueError(f"{run_dir}: the job's {name} and weights.pt do not match")
        if head is not None:
            head.load_state_dict(payload[name], strict=True)
    norm = payload["normalizer"]
    if norm["mode"] != normalizer.mode:
        raise ValueError(f"{run_dir}: weights.pt's normalizer is {norm['mode']!r}, the job's {normalizer.mode!r}")
    stats = None
    if normalizer.mean is not None:
        stats = max(float((norm["mean"].to(device) - normalizer.mean).abs().max()),
                    float((norm["std"].to(device) - normalizer.std).abs().max()))
    segment = segment_samples(ts, rate)
    spiking = hasattr(model, "spike_report")
    if spiking:
        model.record(True)
    val_pred = predict(model, features, normalizer, source, val_rows, ts.eval_batch_size, device, ts.precision,
                       segment, aux_head, va_head)
    if spiking:
        model.record(False)
    test_pred = predict(model, features, normalizer, source, test_rows, ts.eval_batch_size, device, ts.precision,
                        segment, aux_head, va_head)
    out = {"run": str(run_dir), "sweep_id": spec["sweep_id"], "run_id": spec["run_id"], "weights_sha256": sha,
           "weights_bytes": len(blob), "device": str(device), "tolerance": tolerance,
           "normalizer_statistics_largest_difference": stats}
    for name, rows, pred in (("predictions_val.csv", val_rows, val_pred), ("predictions_test.csv", test_rows,
                                                                            test_pred)):
        recorded = (run_dir / name).read_text(encoding="utf-8")
        out[name] = compare_predictions(recorded, predictions_csv(prepared, rows, pred.probs), tolerance)
    out["ok"] = (out["predictions_val.csv"]["ok"] and out["predictions_test.csv"]["ok"]
                 and (stats is None or stats <= 1e-5))
    t = out["predictions_test.csv"]
    log(f"{'WEIGHTS OK' if out['ok'] else 'WEIGHTS DIFFER'}: {spec['run_id']} ({spec['sweep_id']}), weights.pt "
        f"{sha[:16]}; test: {t.get('same_predicted_class')} of {t['utterances']} classes the same, largest probability "
        f"difference {t.get('largest_probability_difference')}, text identical {t.get('identical_text')}; validation: "
        f"{out['predictions_val.csv'].get('same_predicted_class')} of {out['predictions_val.csv']['utterances']}")
    return out
