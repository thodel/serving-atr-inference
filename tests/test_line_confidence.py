"""Line readings carry the model's own confidence (escriptorium#32).

Only kraken used to give a number per line. TrOCR's engine answered a fixed
0.95, which the gateway dropped, and a line VLM's reading came back as bare
text. eScriptorium's combination then had nothing to compare but kraken's.

Now each line from TrOCR or a line VLM carries the **mean probability of the
tokens the model generated** for it, and the page the mean over its lines. The
number is the model's own; whether it says anything about the line's error is
the calibration in escriptorium#32 point 3, not something these tests claim.

Offline. Run from the repo root:
    pytest tests/test_line_confidence.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from atr_serving.clients import VllmClient  # noqa: E402
from atr_serving.pipeline import mean_token_probability, recognize_lines  # noqa: E402

ENGINE = ROOT / "engines" / "trocr_svc" / "app.py"


# --- the number -------------------------------------------------------------

def test_mean_token_probability_is_the_mean_of_the_probabilities():
    assert mean_token_probability([math.log(0.5), math.log(1.0)]) == pytest.approx(0.75)


def test_no_tokens_is_no_number_not_zero():
    assert mean_token_probability([]) is None
    assert mean_token_probability([None, float("-inf")]) is None


def test_tokens_without_a_finite_logprob_are_left_out():
    assert mean_token_probability([math.log(0.9), None, float("-inf")]) == pytest.approx(0.9)


# --- the line pipeline ---------------------------------------------------------

class _Seg:
    def __init__(self, n):
        self.n = n

    async def segment(self, image, filename, content_type, mode="baseline"):
        lines = [SimpleNamespace(order=i, bbox=(0, i * 10, 100, i * 10 + 9),
                                 baseline=[(0, i * 10), (100, i * 10)])
                 for i in range(self.n)]
        return SimpleNamespace(lines=lines, segmented_by="stub")


@pytest.fixture(autouse=True)
def _no_real_image(monkeypatch):
    import atr_serving.pipeline as P
    monkeypatch.setattr(P, "decode_image", lambda b: object())
    monkeypatch.setattr(P, "crop_line", lambda pil, ln: ln)
    monkeypatch.setattr(P, "_png_bytes", lambda crop: f"L{crop.order}".encode())


def _read(line_fn, n=3):
    return asyncio.run(recognize_lines(
        b"img", "p.jpg", "image/jpeg", "m", "trocr", _Seg(n), line_fn))


def test_each_line_keeps_its_own_confidence():
    conf = {b"L0": 0.9, b"L1": 0.5, b"L2": None}

    async def line(png, ct):
        return png.decode(), conf[png]

    res = _read(line)
    assert [ln.confidence for ln in res.lines] == [0.9, 0.5, None]
    # the page: the mean over the lines that have one, as kraken gives it
    assert res.confidence == pytest.approx(0.7)


def test_a_backend_that_gives_only_text_gives_no_confidence():
    async def line(png, ct):
        return png.decode()

    res = _read(line)
    assert [ln.text for ln in res.lines] == ["L0", "L1", "L2"]
    assert all(ln.confidence is None for ln in res.lines)
    assert res.confidence is None


# --- the vLLM call -------------------------------------------------------------

def _scored(monkeypatch, answer):
    client = VllmClient(8210)
    sent = {}

    async def chat(payload):
        sent.update(payload)
        return answer

    monkeypatch.setattr(client, "chat", chat)
    text, conf = asyncio.run(client.transcribe_image_scored(
        "m", b"png", "image/png", "Transcribe.", 512))
    return sent, text, conf


def test_vllm_is_asked_for_logprobs_and_their_mean_comes_back(monkeypatch):
    answer = {"choices": [{"message": {"content": "Bern"},
                           "finish_reason": "stop",
                           "logprobs": {"content": [{"token": "Be", "logprob": math.log(0.8)},
                                                    {"token": "rn", "logprob": math.log(0.6)}]}}]}
    sent, text, conf = _scored(monkeypatch, answer)
    assert sent["logprobs"] is True
    assert sent["max_tokens"] == 512
    assert text == "Bern"
    assert conf == pytest.approx(0.7)


def test_a_server_without_logprobs_still_gives_the_text(monkeypatch):
    answer = {"choices": [{"message": {"content": "Bern"}, "finish_reason": "stop"}]}
    _sent, text, conf = _scored(monkeypatch, answer)
    assert (text, conf) == ("Bern", None)


# --- the TrOCR engine ------------------------------------------------------------

@pytest.fixture
def trocr(monkeypatch):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    transformers = types.ModuleType("transformers")
    transformers.VisionEncoderDecoderModel = type("VisionEncoderDecoderModel", (), {})
    transformers.TrOCRProcessor = type("TrOCRProcessor", (), {})
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    spec = importlib.util.spec_from_file_location("trocr_svc_confidence", ENGINE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


START, END, PAD = 0, 2, 1


class _T:
    """Just enough of a 2-D tensor: ``t[0]``, ``t[0, a:b]`` and ``.tolist()``."""

    def __init__(self, rows):
        self.rows = [list(r) for r in rows]

    def __getitem__(self, key):
        if isinstance(key, tuple):
            row, cols = key
            return _T([self.rows[row][cols]])._row()
        return _T([self.rows[key]])._row()

    def _row(self):
        return SimpleNamespace(tolist=lambda: list(self.rows[0]))


class _Model:
    """Hands back given transition scores and records how it was asked."""

    def __init__(self, row):
        self.row = row
        self.asked = {}

    def compute_transition_scores(self, sequences, scores, beam_indices, normalize_logits):
        self.asked = {"beams": beam_indices, "normalize": normalize_logits}
        return _T([self.row])


_processor = SimpleNamespace(tokenizer=SimpleNamespace(all_special_ids=[START, PAD, END]))


def test_trocr_confidence_leaves_out_the_end_and_padding(trocr):
    # start, two text tokens, end, padding; the scores cover what follows start
    sequences = _T([[START, 50, 60, END, PAD]])
    model = _Model([math.log(0.9), math.log(0.7), math.log(0.01), 0.0])
    beams = _T([[0, 0, 0, -1]])
    out = SimpleNamespace(sequences=sequences, scores=("s",) * 4, beam_indices=beams)
    assert trocr._confidence(model, _processor, out) == pytest.approx(0.8)
    # beam scores are log-probabilities already
    assert model.asked["normalize"] is False and model.asked["beams"] is beams


def test_trocr_greedy_scores_are_normalised(trocr):
    model = _Model([math.log(0.5), math.log(0.5)])
    out = SimpleNamespace(sequences=_T([[START, 50, END]]), scores=("s",) * 2)
    assert trocr._confidence(model, _processor, out) == pytest.approx(0.5)
    assert model.asked == {"beams": None, "normalize": True}


def test_trocr_without_a_number_keeps_the_line(trocr):
    class Broken:
        def compute_transition_scores(self, *a, **k):
            raise RuntimeError("no scores")

    out = SimpleNamespace(sequences=_T([[START, 50, END]]), scores=())
    assert trocr._confidence(Broken(), _processor, out) is None

