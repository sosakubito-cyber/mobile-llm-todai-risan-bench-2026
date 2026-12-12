"""Offline checks using public scores, synthetic questions and simulated local replies."""

import csv
import io
import json
import statistics
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import run_eval_harness as base
from scripts import run_eval_harness_v2_fast as fast

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "scripts/model_configs.json").read_text(encoding="utf-8"))
SPEC = CONFIG["models"][0]


def reply(content: str) -> io.BytesIO:
    choice = {"message": {"content": content}, "finish_reason": "stop"}
    return io.BytesIO(json.dumps({"choices": [choice]}).encode())


class BenchmarkTests(unittest.TestCase):
    def test_published_scores(self) -> None:
        data = json.loads((ROOT / "data/master_26models_summary.json").read_text(encoding="utf-8"))
        rows = data["master_26_scoreboard_ranked"]
        with (ROOT / "data/scoreboard_26models.csv").open(encoding="utf-8", newline="") as file:
            table = list(csv.DictReader(file))
        self.assertEqual(len(rows), 26)
        self.assertEqual([r["mobile_rank"] for r in rows], [None, *range(1, 26)])
        self.assertEqual([r["model_id"] for r in rows], [r["model_id"] for r in table])
        self.assertCountEqual([r["model_id"] for r in rows], [m["id"] for m in CONFIG["models"]])
        for row, record in zip(rows, table, strict=True):
            with self.subTest(model=row["model_id"]):
                questions = row["part_b_per_q"]
                self.assertEqual(len(questions), 17)
                self.assertEqual(sum(q["max_points"] for q in questions.values()), 440)
                for key, q in questions.items():
                    self.assertTrue(0 <= q["score"] <= q["max_points"])
                    self.assertEqual(q["score"], float(record[key]))
                second = sum(q["score"] for q in questions.values())
                self.assertEqual(second, row["todai_2nd_440"])
                self.assertEqual(row["kyotsu_total_items"], 52)
                first = round(row["kyotsu_1000"] * 110 / 1000, 2)
                self.assertEqual(first, row["todai_1st_110"])
                for subject, pct in row["kyotsu_by_subject"].items():
                    self.assertEqual(pct, float(record[subject + "_pct"]))
                self.assertEqual(round(first + second, 2), row["todai_risan_550"])
                self.assertEqual(round(first + second, 2), float(record["todai_risan_550"]))

    def test_answers(self) -> None:
        for kind, text, expected in [
            ("choice", "最終解答：③", "3"),
            ("number", "Answer: −１２", "-12"),
            ("hex4", "最終回答: a ２ f ０", "A2F0"),
            ("tuple", r"答え: \frac{-1}{2}、３", "-1/2,3"),
        ]:
            for module in (base, fast):
                extract = module.extract_part_a_answer
                self.assertEqual(extract(text, kind, expected), expected)
                self.assertEqual(extract("", kind, expected), "")
                self.assertEqual(extract("不明", kind, expected), "")
        self.assertEqual(base.extract_part_a_answer("解答: 1\n最終解答: 2", "choice", "1"), "2")
        self.assertEqual(base.extract_part_a_answer("解答: 1\n最終解答:\n②", "choice", "1"), "2")
        self.assertEqual(base.extract_part_a_answer("候補3\n最終解答: 不明", "choice", "3"), "")
        self.assertEqual(base.extract_part_a_answer("答え: 1,2\n最終解答: 2", "tuple", "2,2"), "2")

    def test_blind_grading(self) -> None:
        item = {"id": "T-ENG-2A", "prompt": "Write.", "max_points": 30}
        runs = {"model-one": {"part_b": {item["id"]: {"content": "<think>hidden</think>Don't re-use."}}},
                "model-two": {}}
        prompt, mapping = base.build_blind_grading_prompt(item, {}, runs)
        self.assertEqual((prompt, mapping), fast.build_blind_grading_prompt(item, {}, dict(reversed(runs.items()))))
        self.assertCountEqual(mapping.values(), runs)
        self.assertNotIn("model-", prompt)
        self.assertNotIn("hidden", prompt)
        self.assertIn("=2語", prompt)
        self.assertIn("白紙・無解答", prompt)
        self.assertIn("開始=YES", base.compute_length_meta("T-ENG-1A", "フロイトの著作（7字）"))
        self.assertIn("=2字", base.compute_length_meta("T-KOK-1", "（四）あ い（五）う"))

    def test_grading_rejects_missing_candidates_and_bad_scores(self) -> None:
        suite = {"part_b": [{"id": "B", "max_points": 2, "prompt": "Test"}]}
        rubrics = {"part_b_rubrics": {"B": {"max_points": 2}}}
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run") as judge:
            def grade(candidates: dict[str, object]) -> None:
                judge.return_value.stdout = json.dumps({"question_id": "B", "max_points": 2, "candidates": candidates})
                fast.run_parallel_part_b_grading(suite, rubrics, {"model": {}}, Path(tmp))

            invalid_results: list[dict[str, object]] = [
                {}, {"CAND_01": {"total_score": 3}}, {"CAND_01": {"total_score": False}},
            ]
            for invalid in invalid_results:
                with self.assertRaises(ValueError):
                    grade(invalid)
            result = Path(tmp) / "grades/B_sonnet.json"
            self.assertFalse(result.exists())
            grade({"CAND_01": {"total_score": 0}})
            self.assertTrue(judge.call_args.kwargs["check"])
            self.assertEqual(json.loads(result.read_text(encoding="utf-8"))["cid_to_mid"], {"CAND_01": "model"})

    def test_no_data_is_not_perfect_agreement(self) -> None:
        self.assertEqual(base.pearson_corr([1, 2, 3], [3, 2, 1]), -1.0)
        for values in ([], [1.0], [1.0, 1.0]):
            with self.assertRaises(statistics.StatisticsError):
                base.pearson_corr(values, values)

    def test_unknown_models_and_duplicate_questions_fail_before_inference(self) -> None:
        with patch("sys.argv", ["runner", "--models", "unknown"]), patch("sys.stderr", new_callable=io.StringIO):
            self.assertEqual(base.main(), 1)
            self.assertEqual(fast.main(), 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(json.dumps({"part_a": [{"id": "a"}] * 2, "part_b": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                base.load_suite(path)

    def test_reasoning_is_never_an_answer(self) -> None:
        for module in (base, fast):
            for retry, expected in [("", ""), ("答え: 4", "答え: 4")]:
                replies = [reply("<think>答え: 3"), reply(retry)]
                with patch("urllib.request.urlopen", side_effect=replies):
                    result = module.query_llama_one(SPEC, {}, "system", "question", 10, 1234)
                self.assertTrue(result["retried"])
                self.assertEqual(result["content"], expected)

    def test_transport_failure_saves_diagnostics_without_claiming_success(self) -> None:
        job = base.make_job("a", {"id": "A", "prompt": "Question"}, False)
        with patch("urllib.request.urlopen", side_effect=TimeoutError("offline")) as send, patch("time.sleep"):
            part_a, part_b = base.run_questions(SPEC, {}, [[job]], 1234, 1)
        self.assertEqual(send.call_count, 2)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "1/1 requests failed"):
                base.save_run(Path(tmp), SPEC, 1, part_a, part_b, 3)
            path = Path(tmp) / "runs" / f"{SPEC['id']}.json"
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["part_a"]["A"]["error"], "offline")

    def test_queue_and_packing(self) -> None:
        suite = {"part_a": [{"prompt": "a"}, {"prompt": "aa"}], "part_b": [{"prompt": "b"}]}
        jobs = fast.build_unified_ljf_queue(suite, True, 512)
        self.assertEqual([(j[1]["prompt"], j[3], j[4]) for j in jobs],
                         [("b", 6144, None), ("aa", 4608, 512), ("a", 4608, 512)])
        with tempfile.TemporaryDirectory() as tmp:
            plans = [fast.build_v2_server_plan(m, Path(tmp) / "missing", Path(tmp))
                     for m in CONFIG["models"] if m["backend"] != "ollama"]
            waves = fast.pack_models_into_waves(plans)
            self.assertEqual(len(plans), 23)
            self.assertCountEqual([p["spec"]["id"] for w in waves for p in w], [p["spec"]["id"] for p in plans])
            for wave in waves:
                self.assertLessEqual(len(wave), 2)
                self.assertLessEqual(sum(p["est_vram_gib"] for p in wave), 24)

    def test_gguf_guards(self) -> None:
        def string(text: bytes) -> bytes:
            return struct.pack("<Q", len(text)) + text

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "test.gguf"
            model.write_bytes(
                struct.pack("<4sIQQ", b"GGUF", 3, 0, 3)
                + string(b"general.architecture") + struct.pack("<I", 8) + string(b"phi3")
                + string(b"padding") + struct.pack("<IIQ", 9, 4, 65) + bytes(65 * 4)
                + string(b"phi3.attention.key_length") + struct.pack("<II", 4, 160)
            )
            plan = fast.build_v2_server_plan(SPEC, model, Path(tmp))
            args = plan["server_args"]
            self.assertEqual(args[args.index("-fa") + 1], "off")
            self.assertNotIn("-ctv", args)
            self.assertTrue(Path(args[args.index("--chat-template-file") + 1]).is_file())
            self.assertEqual(args.count("--reasoning-budget"), 1)

    def test_failed_boot_reaps_other_servers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.Popen") as start:
            plans = [fast.build_v2_server_plan(m, Path(tmp) / "missing", Path(tmp)) for m in CONFIG["models"][:2]]
            failed, healthy = Mock(), Mock()
            both_started = threading.Barrier(2, timeout=3)

            def boot(cmd: list[str], **kwargs: object) -> Mock:
                both_started.wait()
                return failed if "1234" in cmd else healthy

            failed.poll.return_value = 1
            healthy.poll.return_value = None
            start.side_effect = boot
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"status":"ok"}')), self.assertRaises(RuntimeError):
                fast.run_wave(plans, {}, {"part_a": [], "part_b": []}, "stock", "prism", 1234, Path(tmp))
            healthy.terminate.assert_called_once()
            healthy.wait.assert_called()


if __name__ == "__main__":
    unittest.main()
