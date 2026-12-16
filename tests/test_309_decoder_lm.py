"""A character language model in kraken's decoder, switchable per request (#309).

Three parts, each against the real thing as far as it runs without kraken:

* the decoder itself, built from ``ctc_lm.cpp`` and compared with a search that
  simply tries every path — small enough to enumerate, so nothing is assumed;
* the engine: who decodes, and that kraken's own decoder is back afterwards;
* the gateway: the switch, and that a reading never claims or hides the model.

Reading real pages, and the same text as in the measurement, is checked on
asteraix (docs in ``engines/kraken_svc/README.md``).
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import itertools
import math
import os
import random
import shutil
import subprocess
import types
from array import array
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from kraken_svc.lm import decoder as dec
from kraken_svc.lm import textfile
from pydantic import ValidationError

from atr_serving.api.schemas import Line, RecognitionResult
from atr_serving.app import create_app
from atr_serving.clients import EngineError, KrakenEngineClient
from atr_serving.config import Settings
from atr_serving.contracts import DecoderLm, DecoderLmUsed
from atr_serving.registry import ModelSpec, Registry

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["", "a", "b", "c"]


# ── the decoder ─────────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def built():
    if shutil.which(os.environ.get("CXX", "g++")) is None:
        if os.environ.get("CI"):
            pytest.fail("no g++ in CI: the decoder would go untested")
        pytest.skip("no g++ here")
    subprocess.run(["bash", str(ROOT / "scripts/build_kraken_decoder.sh")], check=True)


@pytest.fixture(autouse=True)
def no_kept_models():
    dec._models.clear()
    yield
    dec._models.clear()


def codec(classes=CLASSES):
    return types.SimpleNamespace(c2l={c: [i] for i, c in enumerate(classes) if i})


def lm_file(path: Path, lines, classes=CLASSES, order=3, weight=1.0) -> dict:
    tokens, missing = textfile.encode(lines, classes)
    assert not missing
    return {"path": str(path), "sha256": textfile.write(path, classes, tokens),
            "order": order, "weight": weight}


def config(*sources, alpha=0.5, beta=0.5, beam=500) -> DecoderLm:
    return DecoderLm(sources=list(sources), alpha=alpha, beta=beta, beam=beam)


def matrix(frames):
    """Frames (one list of class probabilities each) as kraken's (1, C, W) float32."""
    flat = array("f", [f[c] for c in range(len(frames[0])) for f in frames])
    return memoryview(bytearray(flat.tobytes())).cast("f", (1, len(frames[0]), len(frames)))


def noise(rng, steps, classes=4):
    out = []
    for _ in range(steps):
        x = [rng.random() ** 2 + 0.01 for _ in range(classes)]
        out.append([v / sum(x) for v in x])
    return out


def collapse(path):
    return tuple(c for c, _ in itertools.groupby(path) if c)


def every_text(frames):
    """P(image) of every text, by trying every path."""
    out: dict[tuple, float] = {}
    for path in itertools.product(range(len(frames[0])), repeat=len(frames)):
        p = math.prod(f[c] for f, c in zip(frames, path, strict=True))
        out[collapse(path)] = out.get(collapse(path), 0.0) + p
    return out


def witten_bell(lines, order, classes):
    """The n-gram as it is defined, in plain Python: the C++ must agree with it."""
    seq = textfile.encode(lines, classes)[0]
    count: dict = {}
    for i in range(1, len(seq)):
        for o in range(order):
            if o > i:
                break
            count.setdefault(tuple(seq[i - o:i]), []).append(seq[i])
            if o and seq[i - o] == 0:
                break

    def p(context, w):
        r = 1 / len(classes)
        for o in range(order):
            if o > len(context):
                break
            seen = count.get(tuple(context[len(context) - o:]))
            if seen is None:
                break
            r = (seen.count(w) + len(set(seen)) * r) / (len(seen) + len(set(seen)))
            if o and context[len(context) - o] == 0:
                break
        return r
    return p


LINES = ["abc", "abba", "cab", "ab", "bca", "aab"]
OTHER = ["ccc", "cc", "acc", "cbc"]


@pytest.mark.parametrize("seed", range(12))
def test_it_finds_the_best_text_there_is(built, tmp_path, seed):
    """Image, language model and length together, against every possible text."""
    frames = noise(random.Random(seed), 6)
    c = config(lm_file(tmp_path / "a.lm", LINES, weight=0.7),
               lm_file(tmp_path / "b.lm", OTHER, order=2, weight=0.3), alpha=0.8, beta=0.6)
    p, q = witten_bell(LINES, 3, CLASSES), witten_bell(OTHER, 2, CLASSES)

    def score(text, image):
        s = math.log(image) + 0.6 * len(text)
        for i, w in enumerate((*text, 0)):
            ctx = (0, *text[:i])
            s += 0.8 * math.log(0.7 * p(ctx, w) + 0.3 * q(ctx, w))
        return s
    texts = every_text(frames)
    best = max(texts, key=lambda t: score(t, texts[t]))
    got = dec.LmDecoder(c, codec())(matrix(frames), None)[0]
    assert tuple(x[0] for x in got) == best


def test_the_n_gram_is_the_one_defined(built, tmp_path):
    lm = dec.CharLm(textfile.LmText(CLASSES, textfile.encode(LINES, CLASSES)[0], {}), 3)
    p = witten_bell(LINES, 3, CLASSES)
    for ctx in ([0], [0, 1], [0, 1, 2], [0, 3, 3, 1], [2, 2]):
        assert sum(math.exp(lm.log_prob(ctx, w)) for w in range(4)) == pytest.approx(1)
        for w in range(4):
            assert math.exp(lm.log_prob(ctx, w)) == pytest.approx(p(ctx, w))


@pytest.mark.parametrize("seed", range(12))
def test_the_positions_are_the_best_path_for_the_text(built, tmp_path, seed):
    frames = noise(random.Random(100 + seed), 7)
    got = dec.LmDecoder(config(lm_file(tmp_path / "a.lm", LINES)), codec())(matrix(frames))[0]
    text = tuple(x[0] for x in got)
    assert text
    path = max((p for p in itertools.product(range(4), repeat=7) if collapse(p) == text),
               key=lambda p: math.prod(f[c] for f, c in zip(frames, p, strict=True)))
    want, t = [], 0
    for c, group in itertools.groupby(path):
        n = len(list(group))
        if c:
            want.append((c, t, t + n - 1, max(frames[x][c] for x in range(t, t + n))))
        t += n
    assert [x[:3] for x in got] == [x[:3] for x in want]
    assert [x[3] for x in got] == pytest.approx([x[3] for x in want])


def test_the_text_decides_where_the_image_does_not(built, tmp_path):
    sure = lambda c: [0.97 if k == c else 0.01 for k in range(4)]  # noqa: E731
    unsure = [0.02, 0.02, 0.47, 0.49]                              # b or c, c a little ahead
    frames = matrix([sure(1), sure(0), unsure, sure(0)])
    read = lambda lines: [x[0] for x in dec.LmDecoder(            # noqa: E731
        config(lm_file(tmp_path / "x.lm", lines)), codec())(frames)[0]]
    assert read(["ab"] * 20) == [1, 2]
    assert read(["ac"] * 20) == [1, 3]


def test_a_doubled_letter_and_an_empty_line(built, tmp_path):
    d = dec.LmDecoder(config(lm_file(tmp_path / "a.lm", LINES)), codec())
    sure = lambda c: [0.97 if k == c else 0.01 for k in range(4)]  # noqa: E731
    assert [x[:3] for x in d(matrix([sure(1), sure(1), sure(0), sure(1)]))[0]] == [(1, 0, 1), (1, 3, 3)]
    blank = [0.99997, 0.00001, 0.00001, 0.00001]
    assert d(matrix([blank] * 5)) == [[]]


def test_two_equal_letters_keep_the_gap_between_them(built, tmp_path):
    """CTC tells "aa" from a long "a" by the blank between; the cuts must show it,
    also where the blank is the less likely class on that step."""
    d = dec.LmDecoder(config(lm_file(tmp_path / "a.lm", ["aa"] * 20)), codec())
    a, weak = [0.01, 0.97, 0.01, 0.01], [0.30, 0.68, 0.01, 0.01]
    assert [x[:3] for x in d(matrix([a, weak, a]))[0]] == [(1, 0, 0), (1, 2, 2)]


def test_lines_of_a_batch_are_cut_to_their_length(built, tmp_path):
    d = dec.LmDecoder(config(lm_file(tmp_path / "a.lm", LINES)), codec())
    one, two = noise(random.Random(1), 6), noise(random.Random(2), 6)
    both = array("f", [f[c] for x in (one, two) for c in range(4) for f in x])
    batch = memoryview(bytearray(both.tobytes())).cast("f", (2, 4, 6))
    assert d(batch, [6, 4]) == [d(matrix(one))[0], d(matrix(two[:4]))[0]]
    with pytest.raises(ValueError, match="seq_lens"):
        d(batch)


# ── what is refused ─────────────────────────────────────────────────────────
def test_a_model_for_another_recogniser_is_refused(built, tmp_path):
    c = config(lm_file(tmp_path / "a.lm", LINES))
    with pytest.raises(dec.DecoderLmError, match="another recogniser"):
        dec.LmDecoder(c, codec(["", "b", "a", "c"]))        # same size, other characters
    with pytest.raises(dec.DecoderLmError, match="classes"):
        dec.LmDecoder(c, types.SimpleNamespace(c2l={"a": [1], "bc": [2, 3]}))


def test_a_changed_or_missing_file_is_refused(built, tmp_path):
    source = lm_file(tmp_path / "a.lm", LINES)
    lm_file(tmp_path / "a.lm", OTHER)
    with pytest.raises(dec.DecoderLmError, match="not the registered one"):
        dec.LmDecoder(config(source), codec())
    (tmp_path / "a.lm").unlink()
    with pytest.raises(dec.DecoderLmError, match="does not exist"):
        dec.LmDecoder(config(source), codec())
    (tmp_path / "a.lm").write_text("no model")
    bad = source | {"sha256": hashlib.sha256(b"no model").hexdigest()}
    with pytest.raises(dec.DecoderLmError, match="cannot be read"):
        dec.LmDecoder(config(bad), codec())


def test_a_library_from_other_source_is_refused(built, tmp_path, monkeypatch):
    monkeypatch.setattr(dec, "_library", None)
    monkeypatch.setattr(dec, "source_hash", lambda: "0" * 16)
    with pytest.raises(dec.DecoderLmError, match="other source.*build_kraken_decoder"):
        dec._load_library()
    monkeypatch.setattr(dec, "LIBRARY", tmp_path / "none.so")
    with pytest.raises(dec.DecoderLmError, match="not built"):
        dec._load_library()


def test_the_file_is_reproducible_and_names_what_it_left_out(tmp_path):
    tokens, missing = textfile.encode(["ab", " ", "axb"], CLASSES)
    assert list(tokens) == [0, 1, 2, 0, 1, 2, 0] and missing == {"x": 1}
    a, b = (textfile.write(tmp_path / n, CLASSES, tokens, {"from": "test"}) for n in ("a", "b"))
    assert a == b == textfile.sha256_of(tmp_path / "a")
    back = textfile.read(tmp_path / "a")
    assert (back.classes, back.tokens, back.about) == (CLASSES, tokens, {"from": "test"})


SOURCE = {"path": "/x.lm", "sha256": "a" * 64, "order": 8}
LM = {"sources": [SOURCE], "alpha": 0.4, "beta": 1.5, "beam": 64}


def test_the_registry_entry_is_checked():
    spec = {"id": "m", "engine": "kraken", "local_path": "/m"}
    assert ModelSpec(**spec).decoder_lm is None
    assert ModelSpec(**spec, decoder_lm=LM).decoder_lm.beam == 64
    with pytest.raises(ValidationError, match="only served for engine kraken"):
        ModelSpec(**spec | {"engine": "trocr"}, decoder_lm=LM)
    with pytest.raises(ValidationError, match="add up to 1.5"):
        DecoderLm(**LM | {"sources": [SOURCE, SOURCE | {"weight": 0.5}]})


# ── the engine ──────────────────────────────────────────────────────────────
def _event_loop_fixtures():
    """``kraken_svc.app`` against stubs, as test_kraken_svc_event_loop.py builds it."""
    spec = importlib.util.spec_from_file_location(
        "_kraken_stubs", ROOT / "tests/test_kraken_svc_event_loop.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_stubs = _event_loop_fixtures()
kraken_svc = _stubs.kraken_svc


class Net:
    def __init__(self):
        self.decoder = self.own = object()
        self.codec = codec()


@pytest.fixture
def engine(kraken_svc, monkeypatch):
    """The engine with one net; ``used`` is the decoder each reading saw."""
    net, used = Net(), []
    monkeypatch.setattr(kraken_svc, "load_recognition_model", lambda path, device: net)

    def recognition(n, img, seg):
        used.append(n.decoder)
        return []
    monkeypatch.setattr(kraken_svc, "_run_recognition", recognition)

    def post(**form):
        async def go():
            async with _stubs._client(kraken_svc) as client:
                return await client.post("/recognize", data={"model": "m", **form},
                                         files={"image": ("p.png", _stubs._png(), "image/png")})
        return asyncio.run(go())
    return types.SimpleNamespace(app=kraken_svc, net=net, used=used, post=post)


def test_without_the_switch_krakens_decoder_reads(engine, monkeypatch):
    monkeypatch.setattr(engine.app, "LmDecoder",
                        lambda *_: pytest.fail("the language model was touched"))
    r = engine.post()
    assert r.status_code == 200 and r.json()["decoder_lm"] is None
    assert engine.used == [engine.net.own]


def test_with_the_switch_the_page_is_read_with_it_and_only_that_page(built, engine, tmp_path):
    c = config(lm_file(tmp_path / "a.lm", LINES), beam=16)
    r = engine.post(decoder_lm=c.model_dump_json())
    assert r.status_code == 200, r.text
    assert DecoderLmUsed(**r.json()["decoder_lm"]) == DecoderLmUsed.of(c)
    engine.post()
    assert isinstance(engine.used[0], dec.LmDecoder) and engine.used[1] is engine.net.own


def test_krakens_decoder_is_back_after_a_failure(built, engine, tmp_path, monkeypatch):
    def broken(*_):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(engine.app, "_run_recognition", broken)
    r = engine.post(decoder_lm=config(lm_file(tmp_path / "a.lm", LINES)).model_dump_json())
    assert r.status_code == 500 and engine.net.decoder is engine.net.own


def test_an_unusable_model_is_an_error_and_not_a_reading_without(built, engine, tmp_path):
    source = lm_file(tmp_path / "a.lm", LINES)
    (tmp_path / "a.lm").unlink()
    r = engine.post(decoder_lm=config(source).model_dump_json())
    assert r.status_code == 500 and "does not exist" in r.text and not engine.used
    assert engine.post(decoder_lm="{}").status_code == 400


# ── the gateway ─────────────────────────────────────────────────────────────
HEADERS = {"X-API-Key": "test-key"}
IMG = ("image", b"\x89PNG\r\n\x1a\n-fake", "image/png")
WITH, WITHOUT = "with-lm", "without-lm"


class FakeKraken:
    def __init__(self):
        self.calls = []

    async def recognize(self, image, filename, content_type, model, lines=None, **kw):
        self.calls.append(kw)
        lm = kw.get("decoder_lm")
        return RecognitionResult(model=model, engine="kraken", text="x", lines=[Line(order=0, text="x")],
                                 version="7", decoder_lm=DecoderLmUsed.of(lm) if lm else None)


@pytest.fixture
def gateway():
    app = create_app(Settings(api_key="test-key", require_auth=True, party_second_opinion=False))
    app.state.kraken_client = fake = FakeKraken()
    app.state.registry = Registry([
        ModelSpec(id=i, engine="kraken", local_path="/m", decoder_lm=lm)
        for i, lm in ((WITH, LM), (WITHOUT, None))])
    client = TestClient(app)

    def post(path, model, **form):
        return client.post(path, headers=HEADERS, files={"image": IMG}, data={"model": model, **form})
    return types.SimpleNamespace(post=post, fake=fake, client=client)


@pytest.mark.parametrize("path", ["/recognize", "/ocr"])
def test_the_switch(gateway, path):
    used = DecoderLmUsed.of(DecoderLm(**LM)).model_dump()
    assert gateway.post(path, WITH, decoder="lm").json()["decoder_lm"] == used
    assert gateway.fake.calls == [{"decoder_lm": DecoderLm(**LM)}]
    for form in ({}, {"decoder": ""}, {"decoder": "greedy"}):
        r = gateway.post(path, WITH, **form)                # registered is not switched on
        assert r.status_code == 200 and r.json().get("decoder_lm") is None
    assert gateway.fake.calls[1:] == [{}, {}, {}]


def test_ocr_without_it_is_the_response_it_was(gateway):
    assert set(gateway.post("/ocr", WITH).json()) == {"text", "confidence", "model", "version", "lines"}


@pytest.mark.parametrize("path", ["/recognize", "/ocr"])
def test_asking_for_what_is_not_there_is_a_422(gateway, path):
    r = gateway.post(path, WITHOUT, decoder="lm")
    assert r.status_code == 422 and WITHOUT in r.text
    assert gateway.post(path, "10.5281/zenodo.7516057", decoder="lm").status_code == 422
    assert gateway.post(path, WITH, decoder="beam").status_code == 422
    assert not gateway.fake.calls


def test_the_client_sends_it_and_notices_an_engine_that_ignores_it(monkeypatch):
    seen, answer = {}, {"model": "m", "engine": "kraken", "text": "x", "version": "7"}

    async def post(self, path, files, data):
        seen.update(data)
        return answer
    monkeypatch.setattr(KrakenEngineClient, "_apost", post)
    client, lm = KrakenEngineClient("http://x"), DecoderLm(**LM)
    ask = lambda **kw: asyncio.run(client.recognize(b"", "p", "image/png", "m", **kw))  # noqa: E731
    with pytest.raises(EngineError, match="without the language model"):
        ask(decoder_lm=lm)
    assert DecoderLm.model_validate_json(seen["decoder_lm"]) == lm
    answer["decoder_lm"] = DecoderLmUsed.of(lm).model_dump()
    assert ask(decoder_lm=lm).decoder_lm == DecoderLmUsed.of(lm)
    seen.clear()
    del answer["decoder_lm"]
    ask()
    assert "decoder_lm" not in seen
