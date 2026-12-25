"""Data-path wording and request settings for benchmarks/bakeoff-r6-nemotron.ipynb. Offline: httpx is replaced by the
recorder from test_r6_probe, so no network and no paid call.

The provider restriction (provider.only, data_collection "deny", allow_fallbacks False) is sent on the Nemotron route
only. The Opus route carries a price limit and nothing else. These tests pin both requests and check that the
notebook's own wording says the same thing.
"""
import ast, io, json, pathlib, re, sys, tokenize, unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import test_r6_probe as r6  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
NB_PATH = ROOT / r6.NB
RESTRICTION_KEYS = ("only", "data_collection", "allow_fallbacks")
UNRESTRICTED_PHRASE = "The Opus route has no provider restriction"
WARNING_PHRASE = "Do not put confidential or client material into prompts sent on the Opus route"
# A quantified subject ("every call", "each request", "both routes", "any of the calls") near one of the restriction
# settings, before or after it, is a false claim unless the subject is limited to the Nemotron route.
QUANTIFIED = re.compile(r"\b(every|all|each|both|any)\s+((?:[\w`.-]+\s+){0,3}?)(calls?|requests?|routes?|models?)\b", re.I)
RESTRICTION_WORDS = re.compile(r"data_collection|allow_fallbacks|provider\.only|\brestrict", re.I)
# Sentences in the notebook that name every, each or both calls near a restriction setting and are true as written.
# They are taken out before the scan, word for word, so editing one puts it back under the check.
REVIEWED = ("The run records which provider actually served each call so you can verify after the fact rather than trust "
            "the config.",
            "The run cell refuses to start unless both probe calls succeeded and the Nemotron probe named a provider on "
            "that allowlist.")
NEAR = 400   # characters looked at on each side of the subject


def _flat(text):
    """text with every run of whitespace as one space, so a line break never decides a match."""
    return " ".join(text.split())


def false_claims(text):
    """The quantified subjects in text that sit near a restriction setting and are not limited to Nemotron."""
    text, bad = _flat(text), []
    for sentence in REVIEWED:
        text = text.replace(sentence, "")
    for m in QUANTIFIED.finditer(text):
        if "nemotron" in m.group(2).lower():
            continue
        if RESTRICTION_WORDS.search(text[max(0, m.start() - NEAR):m.end() + NEAR]):
            bad.append(text[max(0, m.start() - 40):m.end() + 80])
    return bad


def _requests():
    ns, rec, exc, net, out = r6.execute(r6.BASE + r6.RUN)
    if exc is not None:
        raise AssertionError(f"run did not complete: {exc!r}\n{out}")
    return net


def _text_units():
    """Every markdown cell, every contiguous block of # comments, and every docstring in the code cells."""
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    units = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        if c["cell_type"] == "markdown":
            units.append((f"cell {i} markdown", src))
            continue
        if c["cell_type"] != "code":
            continue
        block, last = [], None
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                if block and last is not None and tok.start[0] != last + 1:
                    units.append((f"cell {i} comment", "\n".join(block)))
                    block = []
                block.append(tok.string.lstrip("#").strip())
                last = tok.start[0]
        if block:
            units.append((f"cell {i} comment", "\n".join(block)))
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
                doc = ast.get_docstring(node)
                if doc:
                    units.append((f"cell {i} docstring", doc))
    return units


class TestRequestSettings(unittest.TestCase):
    def test_nemotron_request_carries_the_provider_restriction(self):
        net = _requests()
        bodies = [b for b in net.posts if b[1]["model"] == r6.NEMO]
        self.assertEqual(len(bodies), 2)          # probe and run
        for _, b in bodies:
            prov = b["provider"]
            self.assertEqual(prov["only"], ["deepinfra", "baseten"])
            self.assertEqual(prov["data_collection"], "deny")
            self.assertIs(prov["allow_fallbacks"], False)

    def test_opus_request_carries_none_of_the_restriction_settings(self):
        net = _requests()
        bodies = [b for b in net.posts if b[1]["model"] == r6.OPUS]
        self.assertEqual(len(bodies), 2)          # probe and run
        for _, b in bodies:
            prov = b.get("provider") or {}
            for key in RESTRICTION_KEYS:
                self.assertNotIn(key, prov)
            self.assertEqual(set(prov), {"max_price"})


class TestDataPathWording(unittest.TestCase):
    def test_no_claim_that_every_or_all_calls_carry_the_restriction(self):
        bad = [f"{where}: {claim!r}" for where, text in _text_units() for claim in false_claims(text)]
        intro = _flat(_text_units()[0][1])
        for sentence in REVIEWED:
            self.assertIn(sentence, intro, "a reviewed sentence that is gone must leave the list")
        self.assertEqual(bad, [], "claims every or all calls carry the provider restriction")

    def test_the_check_catches_each_wording_in_both_directions_and_across_line_breaks(self):
        for text in ["Every call sends data_collection deny.", "All requests set allow_fallbacks to false.",
                     "Each call carries the provider restriction.", "Both routes are restricted to two providers.",
                     "Any request made here uses provider.only.", "Both of the\nmodels send\ndata_collection.",
                     "`data_collection: deny` is sent on each call.", "The restriction applies\nto both\nroutes.",
                     "allow_fallbacks is false for any call."]:
            with self.subTest(text=text):
                self.assertEqual(len(false_claims(text)), 1)
        for text in ["Every Nemotron call sends data_collection deny.", "The restriction is sent on each Nemotron request.",
                     "Both calls are reserved before they are sent."]:
            with self.subTest(text=text):
                self.assertEqual(false_claims(text), [])

    def test_notebook_says_the_opus_route_is_unrestricted(self):
        nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
        intro = _flat("".join(nb["cells"][0]["source"]))
        self.assertIn(UNRESTRICTED_PHRASE, intro)
        self.assertIn(WARNING_PHRASE, intro)


if __name__ == "__main__":
    unittest.main()
