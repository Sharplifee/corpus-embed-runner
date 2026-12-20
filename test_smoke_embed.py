"""Local smoke test: tokenizer + ONNX gte-small init/encode (no network API / secrets)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np


class GteEmbedSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from huggingface_hub import hf_hub_download

        env_dir = os.environ.get("MODEL_DIR")
        if env_dir and os.path.isfile(os.path.join(env_dir, "tokenizer.json")):
            cls.model_dir = env_dir
        else:
            cls.model_dir = tempfile.mkdtemp(prefix="gte-smoke-")
            for name in ("tokenizer.json", "onnx/model.onnx"):
                hf_hub_download("Supabase/gte-small", name, local_dir=cls.model_dir)

        # Import after deps are present; avoid running worker.main.
        import worker

        cls.worker = worker
        cls.tok = worker.load_tokenizer(os.path.join(cls.model_dir, "tokenizer.json"))
        cls.sess, cls.names = worker.load_session(os.path.join(cls.model_dir, "onnx", "model.onnx"))

    def test_tokenizer_pads_batch_and_truncates(self):
        texts = ["hi", "hello world", "a " * 600]
        enc = self.tok.encode_batch(texts)
        lengths = [len(e.ids) for e in enc]
        self.assertEqual(len(set(lengths)), 1, f"batch should be padded to one length, got {lengths}")
        self.assertLessEqual(lengths[0], self.worker.MAX_LEN)
        # Long input must be truncated (not exceed MAX_LEN)
        self.assertEqual(lengths[0], self.worker.MAX_LEN)
        self.assertTrue(hasattr(enc[0], "attention_mask"))

    def test_embed_shape_and_l2_norm(self):
        texts = ["gte-small smoke test", "another short sentence"]
        vecs = self.worker.embed(texts, self.tok, self.sess, self.names)
        self.assertEqual(vecs.shape[0], 2)
        self.assertGreaterEqual(vecs.shape[1], 32)  # gte-small is 384-d
        norms = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, np.ones_like(norms), rtol=1e-4, atol=1e-4)

    def test_no_enable_truncation_required(self):
        # Guard against regressing to the 0.x-only API on Tokenizer.
        from tokenizers import Tokenizer

        self.assertFalse(hasattr(Tokenizer, "enable_truncation"))
        self.assertTrue(hasattr(self.tok, "encode_batch"))


if __name__ == "__main__":
    # Fail fast with a clear message if tokenizers is still on 0.x.
    import tokenizers

    if tuple(int(x) for x in tokenizers.__version__.split(".")[:2]) < (1, 0):
        print(f"Need tokenizers>=1.0.0, got {tokenizers.__version__}", file=sys.stderr)
        sys.exit(2)
    unittest.main()
