import json
import re
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from lib import comfy
from lib.prompts import CAPTION_INSTR, blend_instruction
from steps.sheet_gen import scene_api


class _Response:
    def __init__(self, value):
        self.value = json.dumps(value).encode()

    def read(self):
        return self.value


class PipelineContractsTests(unittest.TestCase):
    def test_reference_description_instruction_is_gender_neutral(self):
        gendered_terms = re.compile(
            r"\b(she|her|hers|he|him|his|woman|women|man|men|girl|girls|boy|boys)\b",
            re.IGNORECASE,
        )

        self.assertIsNone(gendered_terms.search(CAPTION_INSTR))

    def test_scene_library_prompts_are_gender_neutral(self):
        gendered_terms = re.compile(
            r"\b(she|her|hers|he|him|his|woman|women|man|men|girl|girls|boy|boys)\b",
            re.IGNORECASE,
        )
        scenes = json.loads(
            (Path(__file__).resolve().parents[1] / "scenes" / "scene_library.json")
            .read_text(encoding="utf-8")
        )

        self.assertFalse([
            (scene["id"], term.group(0))
            for scene in scenes
            if (term := gendered_terms.search(scene["scene"]))
        ])

    def test_blend_instruction_formats_string_tags_as_tags(self):
        prompt = blend_instruction(
            "identity", "scene", {}, "full-body, dusk, wind")

        self.assertIn("SCENE TAGS: full-body, dusk, wind", prompt)
        self.assertNotIn("f, u, l, l", prompt)

    def test_blend_instruction_keeps_iterable_tags(self):
        prompt = blend_instruction("identity", "scene", {}, ["full-body", "dusk"])

        self.assertIn("SCENE TAGS: full-body, dusk", prompt)

    def test_scene_sampler_uses_distinct_positive_and_negative_outputs(self):
        graph = scene_api(1, "positive prompt", "negative prompt", 1,
                          "out", "reference.png", 2, 25)
        sampler = graph["12"]["inputs"]

        self.assertEqual(sampler["positive"], ["10", 0])
        self.assertEqual(sampler["negative"], ["10", 1])

    @patch("lib.comfy.time.sleep")
    @patch("lib.comfy.urllib.request.urlopen")
    def test_wait_returns_for_successful_job(self, urlopen, _sleep):
        urlopen.return_value = _Response({
            "job": {
                "status": {"status_str": "success", "messages": []},
                "outputs": {},
            },
        })
        job_ids = {"job"}

        comfy.wait(job_ids, timeout=1)

        self.assertEqual(job_ids, set())

    @patch("lib.comfy.time.sleep")
    @patch("lib.comfy.urllib.request.urlopen")
    def test_wait_raises_for_failed_job(self, urlopen, _sleep):
        urlopen.return_value = _Response({
            "job": {
                "status": {
                    "status_str": "error",
                    "messages": [["execution_error", {
                        "node_id": "4",
                        "node_type": "LoadImage",
                        "exception_message": "missing image",
                    }]],
                },
                "outputs": {},
            },
        })

        with self.assertRaisesRegex(RuntimeError, "missing image"):
            comfy.wait({"job"}, timeout=1)

    @patch("lib.comfy.time.sleep")
    @patch("lib.comfy.urllib.request.urlopen")
    def test_wait_raises_for_lost_job_history(self, urlopen, _sleep):
        urlopen.side_effect = urllib.error.HTTPError(
            "http://comfy/history/job", 404, "Not Found", None, None)

        with self.assertRaisesRegex(RuntimeError, "history missing"):
            comfy.wait({"job"}, timeout=1)

    def test_wait_raises_for_timeout_with_pending_job_ids(self):
        with self.assertRaisesRegex(TimeoutError, "still pending: job"):
            comfy.wait({"job"}, timeout=0)


if __name__ == "__main__":
    unittest.main()
