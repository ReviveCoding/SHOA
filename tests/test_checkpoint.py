"""Checkpoint and feature tests run offline with a small synthetic fit."""

import io
import unittest
from zipfile import ZipFile

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Install torch to run the checkpoint tests")
class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import shoa.checkpoint as ck

        cls.ck = ck
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(32)
        cls.model = ck.Adapter.synthetic(C=2, task="support", arm="TwoHopShift")
        cls.frozen = {}
        from shoa.model import _LAST_LAYER

        for stem in _LAST_LAYER:
            for part in ("weight", "bias"):
                key = stem + "." + part
                cls.frozen[key] = getattr(cls.model, "frozen_" + key.replace(".", "_"))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def fixture(self, **updates):
        data = {k: v.numpy() for k, v in self.model.state_dict().items()}
        data.update(protocol=self.ck.PROTOCOL, policy=np.array(self.ck.policy.GRID[2], "f"),
                    risk=np.zeros(13), order="0" * 64, threshold=1.25)
        data.update(updates)
        stream = io.BytesIO()
        np.savez(stream, **data)
        return stream.getvalue()

    def test_restores_rule_threshold_and_outputs(self):
        from shoa import synthetic_inputs

        before = torch.random.get_rng_state()
        fit = self.ck._restore(self.fixture(), self.frozen, "support", "TwoHopShift")
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertFalse(fit.model.training)
        inputs = synthetic_inputs(4)
        with torch.no_grad():
            expected = self.model(inputs)[0][:, 2].numpy()
        predicted, logits, mix = fit.predict(inputs)
        np.testing.assert_array_equal(logits, expected)
        np.testing.assert_array_equal(predicted, (expected[:, 1] - expected[:, 0]) >= 1.25)
        np.testing.assert_array_equal(mix, np.tile([0, 0, 1], (4, 1)))

    def test_rejects_wrong_operator_or_corrupt_metadata(self):
        for changes in ({"threshold": np.nan}, {"protocol": "unknown"}, {"policy": np.zeros(5)},
                        {"extra": 0}, {"local.weight": np.zeros((1, 1), "f")}):
            with self.assertRaises(ValueError):
                self.ck._restore(self.fixture(**changes), self.frozen, "support", "TwoHopShift")
        with self.assertRaises(ValueError):
            self.ck._restore(self.fixture(), self.frozen, "support", "SHOA")

    def test_rejects_replaced_archive_or_member(self):
        with ZipFile(io.BytesIO(), "w") as archive:
            archive.writestr("SHA256SUMS", "unknown")
            archive.writestr("test.npz", b"corrupt")
            with self.assertRaisesRegex(ValueError, "index"):
                self.ck._index(archive)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.ck._checked(archive, {"test.npz": "0" * 64}, "test.npz")


@unittest.skipIf(torch is None, "Install torch to run text feature checks")
class FeatureTests(unittest.TestCase):
    def test_windows_groups_and_truncation(self):
        from shoa import features as f

        class Tokenizer:
            def encode(self, text, add_special_tokens):
                self.ids = [10 + i for i in range(len(text.split()))]
                return self

        self.assertEqual(len(f.RAMS), 65)
        item = f.sentence_pair("Jo did not see the boat", "Jo saw the boat")
        self.assertEqual(item[2], ["Jo", "did not see the", "not see the boat", "Jo saw the boat"])
        token, group, role, obs = f.prepare(Tokenizer(), "nli", *item)
        self.assertEqual(token[0], 0)
        self.assertEqual(token[-1], 1)
        self.assertEqual(set(group), set(range(5)))
        self.assertTrue((group[token == 1] == 0).all())
        np.testing.assert_array_equal(role[:, 12:], np.eye(4))
        self.assertEqual(obs[0, 4], 1)
        self.assertFalse(f.prepare(Tokenizer(), "contract", *item)[3].any())
        long = ("test " * 250, "test " * 250, ["part " * 30] * 4)
        ids, group, _, _ = f.prepare(Tokenizer(), "nli", *long)
        self.assertEqual(len(ids), 112)
        np.testing.assert_array_equal(ids[group == 4], [10, 11, 12, 13, 36, 37, 38, 39])
        self.assertEqual(f._cut([1, 2, 3], 0), [])

    def test_span_conventions(self):
        from shoa import features as f

        w = "Ari sent the letter".split()
        self.assertEqual(f.rams(w, (1, 1), (2, 3))[2][:2], ["sent", "the letter"])
        self.assertEqual(f.scirex(w, [(i, i + 1) for i in range(4)])[2], w)
        cases = f.events("Lee has been thanked by Pat. Pat has not been thanked by Lee.",
                         "Lee has thanked Pat.", site="garage")
        self.assertEqual(cases[2], ["Pat thanked Lee", "Lee not thanked Pat",
                                    "Lee thanked Pat", "garage"])
        paragraphs = [{"title": "Trees", "paragraph_text": "Some text."},
                      {"title": "Foxes", "paragraph_text": "An example."}]
        self.assertEqual(f.musique(paragraphs, "Foxes")[2][0], "Foxes . An example.")
        self.assertEqual(f.support(paragraphs[1], "Which?")[2][2], "")
