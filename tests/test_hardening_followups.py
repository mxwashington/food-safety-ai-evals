"""Offline checks for the hardening follow-ups. Standard library only. No network, no paid calls.

DRB clone sites (real git, over a tiny local repository): an edited, hidden, broken or missing checkout is refused with a
clear message, and GIT_* variables from the caller cannot point the commands somewhere else. Then: the benchmark key is
never in a status URL, gpt-eval stages its files only after the RUN_ID check, the source run ids must name a listed run,
phase 4 holds out pairs that miss a judge grade, installs are pinned, and .gitignore covers local outputs.
"""
import ast, contextlib, io, json, os, pathlib, re, shutil, subprocess, sys, tempfile, unittest
from collections import Counter, defaultdict
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import nbharness  # noqa: E402
from public_copy_exclusions import skip_if_absent  # noqa: E402
from test_labs_hardening_part_a import DRB_SITES, DRB_URL, GRADING, NOTEBOOKS, _clone_block, _code_cells, _live  # noqa: E402

REPO = nbharness.REPO
QUERY = "data/prompt_data/query.jsonl"
STATUS_NOTEBOOKS = {"drb/drb-research-pro.ipynb": 1, "drb/drb-deep-investigation-part-2.ipynb": 3,
                    "drb/drb-6-research-pro-runner.ipynb": 1}
GPT_EVAL = "benchmarks/gpt-eval-9426.ipynb"


def _clean_env(home):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(HOME=str(home), GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com")
    return env


def _git(home, *args):
    return subprocess.run(["git", *map(str, args)], check=True, capture_output=True, text=True,
                          env=_clean_env(home)).stdout.strip()


def _cell_with(nb, text):
    hits = [src for src in nbharness.load_cells(nb)[0] if text in src]
    assert len(hits) == 1, (nb, text, len(hits))
    return hits[0]


class DrbCloneSites(unittest.TestCase):
    """Each clone site's own source, run with real git. The upstream URL and the pin are swapped for a local repository."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="drbclone_")
        self.top = pathlib.Path(os.path.realpath(self._tmp.name))
        self.up = self._repo("upstream/deep_research_bench", "q1")   # git clone names the folder after this
        self.other = self._repo("other", "other")
        self.pin = _git(self.top, "-C", self.up, "rev-parse", "HEAD")
        self.work = self.top / "work"
        self.work.mkdir()
        self.dir = self.work / "deep_research_bench"

    def tearDown(self):
        self._tmp.cleanup()

    def _repo(self, name, qid):
        d = self.top / name
        (d / QUERY).parent.mkdir(parents=True)
        (d / QUERY).write_text(json.dumps({"id": qid, "prompt": "p"}) + "\n")
        _git(self.top, "init", "-q", d)
        _git(self.top, "-C", d, "add", "-A")
        _git(self.top, "-C", d, "-c", "commit.gpgsign=false", "commit", "-q", "-m", name)
        return d

    def _run(self, site, env=None):
        nb, cell = site
        src = _clone_block(nb, cell)
        self.assertEqual(src.count(DRB_URL), 1)
        src = re.sub(r"_DRB_PIN = '[0-9a-f]{40}'", f"_DRB_PIN = '{self.pin}'", src).replace(DRB_URL, str(self.up))
        self.assertIn(self.pin, src)
        ns = {"os": os, "subprocess": subprocess, "Path": pathlib.Path}
        old = os.getcwd()
        try:
            os.chdir(self.work)
            with mock.patch.dict(os.environ, dict(_clean_env(self.top), **(env or {})), clear=True):
                exec(compile(src, f"{nb}[cell {cell}]", "exec"), ns)
        except RuntimeError as e:
            return e
        finally:
            os.chdir(old)
        return None

    def _each_site(self, check):
        for site in DRB_SITES:
            with self.subTest(nb=site[0], cell=site[1]):
                skip_if_absent(self, site[0])
                check(site)
            shutil.rmtree(self.dir, ignore_errors=True)

    def _clone(self):
        _git(self.top, "clone", "-q", self.up, self.dir)

    def test_fresh_clone_and_clean_checkout_pass(self):
        def check(site):
            self.assertIsNone(self._run(site), "fresh clone")
            (self.dir / "results").mkdir()
            (self.dir / "results" / "out.jsonl").write_text("{}\n")   # untracked output of a grading run is allowed
            self.assertIsNone(self._run(site), "existing checkout")

        self._each_site(check)

    def test_edited_or_deleted_tracked_file_is_refused(self):
        def check(site):
            self._clone()
            (self.dir / QUERY).write_text('{"id": "edited"}\n')
            e = self._run(site)
            self.assertIsInstance(e, RuntimeError)
            self.assertIn("1 tracked file(s) differ", str(e))
            self.assertEqual((self.dir / QUERY).read_text(), '{"id": "edited"}\n', "nothing is changed")
            (self.dir / QUERY).unlink()
            self.assertIn("1 tracked file(s) differ", str(self._run(site)))

        self._each_site(check)

    def test_edit_hidden_from_git_status_is_refused(self):
        def check(site):
            for flag in ("--assume-unchanged", "--skip-worktree"):
                self._clone()
                _git(self.top, "-C", self.dir, "update-index", flag, QUERY)
                (self.dir / QUERY).write_text('{"id": "edited"}\n')
                self.assertIn("hidden from git status", str(self._run(site)), flag)
                shutil.rmtree(self.dir)

        self._each_site(check)

    def test_broken_or_partial_clone_gives_a_clear_error(self):
        def empty():
            self.dir.mkdir()

        def no_commit():
            _git(self.top, "init", "-q", self.dir)

        def broken_git_dir():
            self._clone()
            (self.dir / ".git" / "HEAD").unlink()

        def plain_file():
            self.dir.write_text("x")

        _git(self.top, "init", "-q", self.work)   # a repository above, which git must not fall back to

        def check(site):
            for make in (empty, no_commit, broken_git_dir, plain_file):
                make()
                e = self._run(site)
                self.assertIsInstance(e, RuntimeError, make.__name__)
                self.assertIn("not a usable git checkout", str(e), make.__name__)
                self.assertIn("rerun this cell to clone it again", str(e))
                self.assertTrue(self.dir.exists(), "nothing is removed")
                self.dir.unlink() if self.dir.is_file() else shutil.rmtree(self.dir)

        self._each_site(check)

    def test_git_variables_from_the_caller_are_not_used(self):
        env = {"GIT_DIR": str(self.other / ".git"), "GIT_WORK_TREE": str(self.other),
               "GIT_INDEX_FILE": str(self.other / ".git" / "index")}
        before = _git(self.top, "-C", self.other, "rev-parse", "HEAD")

        def check(site):
            self.assertIsNone(self._run(site, env), "fresh clone")
            self.assertEqual(_git(self.top, "-C", self.dir, "rev-parse", "HEAD"), self.pin)
            self.assertIsNone(self._run(site, env), "existing checkout")

        self._each_site(check)
        self.assertEqual(_git(self.top, "-C", self.other, "rev-parse", "HEAD"), before)

    def test_grading_checkout_check_drops_git_variables_too(self):
        for nb in GRADING:
            with self.subTest(nb=nb):
                calls = [n for _, tree in _code_cells(nb) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                         and f.name in ("ensure_grader_checkout", "verify_grader_checkout")
                         for n in ast.walk(f) if isinstance(n, ast.Call) and ast.unparse(n.func) == "subprocess.run"]
                self.assertEqual(len(calls), 2)
                for c in calls:
                    self.assertEqual({k.arg: ast.unparse(k.value) for k in c.keywords}.get("env"), "env")


class StatusKeyPlacement(unittest.TestCase):
    def test_no_request_puts_the_key_in_its_url(self):
        for nb in NOTEBOOKS:
            for ci, tree in _code_cells(nb):
                for n in ast.walk(tree):
                    if isinstance(n, ast.keyword) and n.arg == "params":
                        with self.subTest(nb=nb, cell=ci, line=n.value.lineno):
                            self.assertNotRegex(ast.unparse(n.value), r"(?i)api_?key|token|secret")

    def test_every_status_poll_sends_the_key_in_a_header(self):
        for nb, want in STATUS_NOTEBOOKS.items():
            with self.subTest(nb=nb):
                skip_if_absent(self, nb)
                gets = [n for _, tree in _code_cells(nb) for n in ast.walk(tree)
                        if isinstance(n, ast.Call) and ast.unparse(n.func) == "requests.get"]
                self.assertEqual(len(gets), want)
                for g in gets:
                    kw = {k.arg: ast.unparse(k.value) for k in g.keywords}
                    self.assertEqual(kw["params"], "{'job_id': job_id}")
                    self.assertEqual(kw["headers"], "{'Authorization': f'Bearer {API_KEY}'}")

    def test_readme_says_how_the_key_is_sent(self):
        row = [l for l in (REPO / "README.md").read_text(encoding="utf-8").splitlines()
               if l.startswith("| `BENCHMARK_API_KEY`")]
        self.assertEqual(len(row), 1)
        self.assertIn("`Authorization: Bearer` header on status polls", row[0])


class GptEvalStaging(unittest.TestCase):
    """Cell 0 checks the four input files and writes nothing. The setup cell copies them, once per run of cell 0."""

    def _stage(self, ns):
        tail = _cell_with(GPT_EVAL, "# 5. stage the files").split("# 5. stage the files", 1)[1].split("\n", 1)[1]
        with contextlib.redirect_stdout(io.StringIO()):
            exec(tail, ns)

    def test_cell_0_writes_nothing_and_the_setup_cell_stages_once(self):
        cell0 = nbharness.load_cells(GPT_EVAL)[0][0]
        old = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            try:
                os.chdir(td)
                self.assertRaises(FileNotFoundError, exec, cell0, {})
                names = ["answer_key.json", "recalls_contestant.csv", "recalls_with_categories.csv", "recalls_raw.json"]
                for n in names:
                    pathlib.Path(n).write_text("new")
                ns = {}
                exec(cell0, ns)
                self.assertEqual(sorted(os.listdir(".")), sorted(names), "cell 0 makes no folder")
                data = pathlib.Path("local-data/data")
                data.mkdir(parents=True)          # the setup cell makes it after the RUN_ID check
                ns["VOL"] = pathlib.Path("local-data")
                self._stage(ns)
                self.assertEqual({p.name: p.read_text() for p in data.iterdir()}, dict.fromkeys(names, "new"))
                (data / "answer_key.json").write_text("patched by a later cell")
                self._stage(ns)
                self.assertEqual((data / "answer_key.json").read_text(), "patched by a later cell")
            finally:
                os.chdir(old)

    def test_staging_comes_after_the_run_id_check(self):
        src = _cell_with(GPT_EVAL, "# 5. stage the files")
        self.assertLess(src.index("\nRUN_ID = _checked_run_id(RUN_ID)"), src.index("shutil.copy("))


class SourceRunIds(unittest.TestCase):
    SITES = [("fsqa-pipeline/phase2-model-eval.ipynb", ["QUESTION_RUN_ID"]),
             ("fsqa-pipeline/phase2b-screen.ipynb", ["QUESTION_RUN_ID"]),
             ("fsqa-pipeline/phase2c-confirm.ipynb", ["QUESTION_RUN_ID", "SCREEN_RUN_ID"])]

    def test_only_none_or_a_listed_run_is_accepted(self):
        for nb, names in self.SITES:
            with self.subTest(nb=nb):
                defs = [s for _, t in _code_cells(nb) for s in t.body
                        if isinstance(s, ast.FunctionDef) and s.name == "_picked_run"]
                self.assertEqual(len(defs), 1)
                ns = {}
                exec(compile(ast.Module(body=defs, type_ignores=[]), nb, "exec"), ns)
                pick, runs = ns["_picked_run"], ["20260101", "20260102"]
                self.assertEqual(pick("X", None, runs), "20260102")
                self.assertEqual(pick("X", "20260101", runs), "20260101")
                for bad in ["", "  ", ".", "..", "../20260101", "/etc", "20260101/..", "missing", 0, False,
                            ["20260101"]]:
                    self.assertRaises(RuntimeError, pick, "X", bad, runs)
                self.assertRaises(RuntimeError, pick, "X", None, [])

    def test_each_name_is_used_only_through_the_check(self):
        for nb, names in self.SITES:
            for name in names:
                with self.subTest(nb=nb, name=name):
                    uses = [ast.unparse(s) for _, t in _code_cells(nb) for s in t.body
                            if any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
                                   for n in ast.walk(s))]
                    self.assertEqual(len(uses), 1, uses)
                    self.assertIn(f"_picked_run('{name}', {name}, ", uses[0])


class Phase4DropRule(unittest.TestCase):
    def test_a_pair_without_both_grades_is_held_out_of_the_training_set(self):
        src = _cell_with("fsqa-pipeline/phase4-training-pairs.ipynb", "kept, dropped, review_only")
        good = {"question_quality": 2, "answer_accuracy": 5, "pair_coherence": 1, "citation_valid": 1,
                "contradiction": False}
        pairs = [{"id": i, "domain": "d", "difficulty": "recall", "question": "q", "reference_answer": "a"}
                 for i in ("both", "one", "none", "low", "flag")]
        grades = [dict(good, pair_id=p, judge=j) for p in ("both", "low", "flag") for j in ("j1", "j2")]
        grades.append(dict(good, pair_id="one", judge="j1"))
        grades[2]["answer_accuracy"] = 1
        grades[4]["contradiction"] = True
        with tempfile.TemporaryDirectory() as td:
            from datetime import datetime, timezone
            import statistics
            ns = dict(defaultdict=defaultdict, Counter=Counter, json=json, os=os, statistics=statistics, datetime=datetime,
                      timezone=timezone, qa_ok=grades, DEDUPED=pairs, JUDGES={"j1": 1, "j2": 2}, VOLUME_MOUNT=td,
                      OUTPUT_SUBDIR="out", run_id="r", rid="p1", GENERATOR="g", TARGET_GROSS=5, total_sections=1,
                      total_chunks=1, SEEDS=[1], RAW=pairs, n_ev=0, n_int=0, QA_GRADES=grades, gen_cost=0.0,
                      gen_elapsed=0, qa_elapsed=0, gen_ckpt=mock.Mock(), qa_ckpt=mock.Mock(), ledger_summary=lambda: "")
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, "<phase4>", "exec"), ns)
            out = pathlib.Path(td, "out", "r")

            def ids(name):
                return [json.loads(l)["id"] for l in (out / name).read_text().splitlines()]
            self.assertEqual(ids("training_pairs.jsonl"), ["both", "flag"])
            self.assertEqual(len((out / "training_pairs_chat.jsonl").read_text().splitlines()), 2)
            self.assertEqual(ids("incomplete_grades.jsonl"), ["one", "none"])
            self.assertEqual(ids("dropped.jsonl"), ["low"])
            m = json.loads((out / "manifest.json").read_text())
            self.assertEqual((m["training_pairs"], m["dropped"], m["held_out_incomplete_grades"]), (2, 1, 2))


class PinnedInstalls(unittest.TestCase):
    PIN = re.compile(r"[A-Za-z0-9_.-]+==[0-9][0-9A-Za-z.]*")

    def test_every_notebook_install_is_pinned(self):
        # The only other form is the grader's own requirements file, read from the checkout at the pinned commit.
        seen = 0
        for nb in NOTEBOOKS:
            for i, src in enumerate(nbharness.load_cells(nb)[0]):
                self.assertNotRegex(src, r"(?m)^\s*[!%].*\bpip3?\s+install", f"{nb} cell {i}: shell installs are not checked")
                tree = ast.parse(_live(src))
                loops = {l.target.id: [ast.literal_eval(e) for e in l.iter.elts] for l in ast.walk(tree)
                         if isinstance(l, ast.For) and isinstance(l.target, ast.Name) and isinstance(l.iter, ast.List)
                         and all(isinstance(e, ast.Constant) for e in l.iter.elts)}
                for n in ast.walk(tree):
                    if not (isinstance(n, ast.List)
                            and any(isinstance(e, ast.Constant) and e.value == "install" for e in n.elts)):
                        continue
                    seen += 1
                    at = [isinstance(e, ast.Constant) and e.value == "install" for e in n.elts].index(True)
                    args = []
                    for e in n.elts[at + 1:]:
                        args += loops[e.id] if isinstance(e, ast.Name) else [ast.literal_eval(e)]
                    args = [a for a in args if a not in ("-q", "--quiet")]
                    with self.subTest(nb=nb, cell=i, args=args):
                        if args != ["-r", "deep_research_bench/requirements.txt"]:
                            self.assertTrue(args)
                            for a in args:
                                self.assertRegex(a, rf"^{self.PIN.pattern}$")
        self.assertGreaterEqual(seen, 10)


class GitIgnore(unittest.TestCase):
    def test_local_outputs_and_env_files_are_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            shutil.copy(REPO / ".gitignore", td)
            _git(td, "init", "-q", td)
            for path in [".env", ".env.local", ".env.production", "local-data/x.csv", "benchmarks/local-data/x.csv",
                         "spend_ledger/r/spend_ledger.jsonl"]:
                with self.subTest(path=path):
                    self.assertEqual(_git(td, "-C", td, "check-ignore", path), path)


if __name__ == "__main__":
    unittest.main()
