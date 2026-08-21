import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parent / ".agents/skills/subtitle-transcript-refiner/scripts/semantic_audit.py"


class SemanticAuditTests(unittest.TestCase):
    def write_srt(self, directory: Path, name: str, text: str) -> Path:
        path = directory / name
        path.write_text(text.strip() + "\n", encoding="utf-8")
        return path

    def test_flags_leading_word_omission_and_enforces_disposition(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            refined = self.write_srt(
                directory,
                "refined.srt",
                """
1
00:00:01,000 --> 00:00:03,000
- Så gerne.
""",
            )
            evidence = self.write_srt(
                directory,
                "evidence.srt",
                """
7
00:00:01,500 --> 00:00:02,500
Ja, så gerne.
""",
            )
            report = directory / "audit.json"

            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(refined), str(evidence), "--output", str(report), "--require-complete"],
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 2)
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(payload["pending_count"], 1)
            self.assertEqual(payload["candidates"][0]["evidence_only_spans"], ["ja"])

            payload["candidates"][0]["status"] = "excluded"
            report.write_text(json.dumps(payload), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(refined), str(evidence), "--output", str(report), "--require-complete"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0)
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(payload["candidates"][0]["status"], "excluded")
            self.assertNotIn("reason", payload["candidates"][0])
            self.assertNotIn("exclusion_category", payload["candidates"][0])
            self.assertNotIn("evidence_basis", payload["candidates"][0])
            self.assertNotIn("exclusion_error", payload["candidates"][0])

    def test_restored_word_removes_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            refined = self.write_srt(
                directory,
                "refined.srt",
                """
1
00:00:01,000 --> 00:00:03,000
- Ja, så gerne.
""",
            )
            evidence = self.write_srt(
                directory,
                "evidence.srt",
                """
7
00:00:01,500 --> 00:00:02,500
Ja, så gerne.
""",
            )
            report = directory / "audit.json"

            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(refined), str(evidence), "--output", str(report), "--require-complete"],
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0)
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(payload["candidate_count"], 0)

    def test_metadata_is_ignored_and_missing_spans_are_independent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            refined = self.write_srt(
                directory,
                "refined.srt",
                """
1
00:00:01,000 --> 00:00:03,000
Yes, you returned.
""",
            )
            evidence = self.write_srt(
                directory,
                "evidence.srt",
                """
7
00:00:01,500 --> 00:00:02,500
(unknown speaker) Well yes, you ret...
""",
            )
            report = directory / "audit.json"

            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(refined), str(evidence), "--output", str(report)],
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0)
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(
                [candidate["evidence_only_spans"] for candidate in payload["candidates"]],
                [["well"], ["ret"]],
            )


if __name__ == "__main__":
    unittest.main()
