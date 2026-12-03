"""Saved weights (added 2026-11-17, week 34's R5): train.save_weights, a field added with its earlier value none, so
every configuration without it keeps its hash; the run folder's binary file; affect.runs.weights' comparison of a
predictions file with one made again; and, with torch, a whole job on the EmoFilm stand-in: saving changes nothing in
training (the same predictions as without it), weights.pt's SHA-256 is weights.json's, check() loads the saved weights
into the rebuilt model and writes the run's validation and test predictions again, text for text, and a changed
weights.pt is refused."""
import json
import tempfile
import unittest
from pathlib import Path

from affect import catalog
from tests.support import REPO, needs_module

catalog.load_all()

PREDICTIONS = ("utt_id,speaker,kind,label,pred,prob_a,prob_b\n"
               "u1,s1,impro,a,a,0.900000,0.100000\n"
               "u2,s1,script,b,b,0.200000,0.800000\n")


class TestSettings(unittest.TestCase):
    def test_hashes(self):
        from affect.runs.spec import config_hash, plain, validate_job

        for name in ("cnn_screen_1.json", "spk32_cnn.json"):
            base = json.loads((REPO / "sweeps" / name).read_text())["base"]
            self.assertNotIn("save_weights", base["train"])
            job = validate_job(base)
            self.assertEqual(job.train.save_weights, "none")
            settings = plain(job)
            self.assertEqual(settings["train"]["save_weights"], "none")
            self.assertEqual(config_hash(validate_job(settings)), config_hash(job), "none hashes as before")
            settings["train"]["save_weights"] = "final"
            self.assertNotEqual(config_hash(validate_job(settings)), config_hash(job))
            settings["train"]["save_weights"] = "best"
            with self.assertRaises(ValueError):
                validate_job(settings)


class TestFiles(unittest.TestCase):
    def test_write_bytes(self):
        from affect.runs.store import OutputFolder

        with tempfile.TemporaryDirectory() as tmp:
            folder = OutputFolder(Path(tmp), "run").begin()
            folder.write_bytes("weights.pt", b"\x00\x01\xff")
            with self.assertRaises(FileExistsError):
                folder.write_bytes("weights.pt", b"again")
            done = folder.complete()
            self.assertEqual((done / "weights.pt").read_bytes(), b"\x00\x01\xff")

    def test_compare_predictions(self):
        from affect.runs.weights import compare_predictions

        tol = 1e-3

        same = compare_predictions(PREDICTIONS, PREDICTIONS, tol)
        self.assertTrue(same["ok"] and same["identical_text"])
        self.assertEqual((same["utterances"], same["same_predicted_class"], same["largest_probability_difference"]),
                         (2, 2, 0.0))
        close = compare_predictions(PREDICTIONS, PREDICTIONS.replace("0.900000,0.100000", "0.900400,0.099600"), tol)
        self.assertTrue(close["ok"])
        self.assertFalse(close["identical_text"])
        self.assertAlmostEqual(close["largest_probability_difference"], 0.0004, places=9)
        far = compare_predictions(PREDICTIONS, PREDICTIONS.replace("0.900000,0.100000",
                                                                   f"{0.9 - 2 * tol:.6f},{0.1 + 2 * tol:.6f}"), tol)
        self.assertFalse(far["ok"])
        flipped = compare_predictions(PREDICTIONS, PREDICTIONS.replace("u2,s1,script,b,b", "u2,s1,script,b,a"), tol)
        self.assertFalse(flipped["ok"])
        self.assertEqual(flipped["same_predicted_class"], 1)
        other = compare_predictions(PREDICTIONS, PREDICTIONS.replace("u2,", "u3,"), tol)
        self.assertFalse(other["ok"] or other["same_utterances"])


@needs_module("torch")
class TestTorch(unittest.TestCase):
    def test_save_and_check(self):
        import torch

        from affect.runs.spec import config_hash, plain, run_id, validate_job
        from affect.runs.store import OutputFolder
        from affect.runs.weights import check
        from affect.train import data as train_data
        from affect.train.loop import train_job
        from tests.test_emofilm import TempEmoFilm
        from tests.test_films33 import film_settings

        def spec_of(save):
            settings = film_settings(batch_size=4, crop_s=0.1, eval_batch_size=8, precision="fp32",
                                     max_batches_per_epoch=None, epochs=3, warmup_epochs=0, early_stopping_patience=1,
                                     refit_epochs=2, external_test="none", warm_start="none", warm_start_folds=None,
                                     warm_start_epochs=None, warm_start_lr=None, save_weights=save)
            settings["model"].update({"channels": [8, 16]})
            settings["features"].update({"normalization": "global"})        # a normalizer with statistics
            job = validate_job(settings)
            return {"sweep_id": "test_weights", "stage": "refit", "label": "base", "config_hash": config_hash(job),
                    "run_id": run_id(job, "test_F1", 3), "fold": "test_F1", "seed": 3, "settings": plain(job)}

        cpu = torch.device("cpu")
        with TempEmoFilm(per_cell=3, films=12), tempfile.TemporaryDirectory() as tmp:
            train_data._PREPARED.clear()
            try:
                plain_files = train_job(spec_of("none"), cpu, lambda m: None)
                spec = spec_of("final")
                files = train_job(json.loads(json.dumps(spec)), cpu, lambda m: None)
                self.assertNotIn("weights.pt", plain_files)
                for name in ("predictions_val.csv", "predictions_test.csv"):
                    self.assertEqual(files[name], plain_files[name], f"saving changes nothing: {name}")
                blob, meta = files["weights.pt"], files["weights.json"]
                import hashlib
                self.assertEqual((meta["sha256"], meta["bytes"]), (hashlib.sha256(blob).hexdigest(), len(blob)))
                self.assertEqual(meta["parts"]["normalizer"]["mode"], "global")
                folder = OutputFolder(Path(tmp), spec["run_id"]).begin()     # as the worker writes a run
                folder.write_json("spec.json", spec)
                for name, content in files.items():
                    if isinstance(content, (bytes, bytearray)):
                        folder.write_bytes(name, bytes(content))
                    elif name.endswith(".json"):
                        folder.write_json(name, content)
                    else:
                        folder.write_text(name, content)
                run = folder.complete()
                report = check(run, cpu, 1e-3, lambda m: None)
                self.assertTrue(report["ok"], report)
                for name in ("predictions_val.csv", "predictions_test.csv"):
                    self.assertTrue(report[name]["identical_text"], name)
                self.assertEqual(report["normalizer_statistics_largest_difference"], 0.0)
                data = bytearray((run / "weights.pt").read_bytes())
                data[len(data) // 2] ^= 0xFF
                (run / "weights.pt").write_bytes(bytes(data))
                with self.assertRaises(ValueError):
                    check(run, cpu, 1e-3, lambda m: None)
            finally:
                train_data._PREPARED.clear()


if __name__ == "__main__":
    unittest.main()
