# Corpus HQ free embeddings worker (Supabase/gte-small, same model as the Supabase edge runtime). Runs on GitHub Actions.
import os, time, requests, numpy as np, onnxruntime as ort
from tokenizers import Tokenizer, Truncation, Padding

API = "https://lbvaosyfikkpvcwksiph.supabase.co/functions/v1/embed-free"
MAX_LEN = 512


def load_tokenizer(path="model/tokenizer.json"):
    """Load gte-small tokenizer and compile with v1 Truncation/Padding (tokenizers>=1.0)."""
    tok = Tokenizer.from_file(path)
    pad = tok.padding or Padding(pad_id=0, pad_token="[PAD]")
    # Match prior 0.x: enable_truncation(512) + enable_padding() (pad to batch longest).
    tok.truncation = Truncation(max_length=MAX_LEN)
    tok.padding = Padding(
        direction=pad.direction,
        pad_id=pad.pad_id,
        pad_type_id=pad.pad_type_id,
        pad_token=pad.pad_token,
        length=None,
    )
    return tok.compile()


def load_session(path="model/onnx/model.onnx"):
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 2
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return sess, [i.name for i in sess.get_inputs()]


def embed(texts, tok=None, sess=None, names=None):
    if tok is None or sess is None or names is None:
        raise TypeError("embed() requires tok, sess, and names (pass load_tokenizer/load_session results)")
    enc = tok.encode_batch(texts)
    ids = np.array([e.ids for e in enc], dtype=np.int64)
    mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
    feed = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in names:
        feed["token_type_ids"] = np.zeros_like(ids)
    out = sess.run(None, feed)[0]
    m = mask[..., None].astype(np.float32)
    v = (out * m).sum(1) / m.sum(1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def call(body, headers):
    for a in range(40):
        try:
            r = requests.post(API, headers=headers, json=body, timeout=120)
            if r.ok:
                return r.json()
        except Exception:
            pass
        time.sleep(min(120, 10 * (a + 1)))
    raise RuntimeError("api failed")


def main():
    headers = {"x-gte-secret": os.environ["GTE_SECRET"], "Content-Type": "application/json"}
    shard = int(os.environ["SHARD"])
    shards = int(os.environ["SHARDS"])
    stop = time.time() + float(os.environ.get("MAX_SECONDS", "19800"))

    tok = load_tokenizer()
    sess, names = load_session()

    done = 0
    t0 = time.time()
    empty = 0
    while time.time() < stop:
        table = "chunks"
        rows = call({"mode": "claim", "table": "chunks", "limit": 64, "shard": shard, "shards": shards}, headers)["rows"]
        if not rows:
            table = "wiki"
            rows = call({"mode": "claim", "table": "wiki", "limit": 64, "shard": shard, "shards": shards}, headers)["rows"]
        if not rows:
            empty += 1
            if empty >= 3:
                break
            time.sleep(30)
            continue
        empty = 0
        out = []
        for i in range(0, len(rows), 16):
            part = rows[i : i + 16]
            vs = embed([r["txt"] or " " for r in part], tok, sess, names)
            out += [{"id": r["id"], "v": [round(float(x), 6) for x in v]} for r, v in zip(part, vs)]
        call({"mode": "write", "table": table, "rows": out}, headers)
        done += len(out)
        time.sleep(3)
        if done % 1024 < 64:
            print(f"shard {shard}: {done} done, {done / (time.time() - t0):.1f}/s", flush=True)
    print(f"shard {shard} finished: {done} vectors", flush=True)


if __name__ == "__main__":
    main()
