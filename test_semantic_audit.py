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
            payload["candidates"][0]["reason"] = "Contradicted by direct audio review"
            report.write_text(json.dumps(payload), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(refined), str(evidence), "--output", str(report), "--require-complete"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0)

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


if __name__ == "__main__":
    unittest.main()
