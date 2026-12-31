"""The release checks must never accept another build or quietly substitute source."""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare_mac_preview as preview

REV = "a" * 40
BRANCH = "codex/mac-mlx-interactive"
RUN = {"databaseId": 123, "attempt": 2, "headBranch": BRANCH, "headSha": REV, "name": "Apple Silicon Preview",
       "event": "push"}


def artifacts(expired=False):
    return json.dumps({"artifacts": [
        {"name": "portrait-craft-mac-preview", "expired": expired},
        {"name": "apple-packaged-models-2", "expired": False},
    ]})


class TestSelection(unittest.TestCase):
    def select(self, runs, reports=None, branch=BRANCH):
        with (
            patch.object(Path, "read_text", return_value=REV),
            patch.object(preview, "output", side_effect=[json.dumps(runs), reports]),
            patch.object(preview.os, "environ", {"GITHUB_REPOSITORY": "user/project"}),
            patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(["git"], 0)),
        ):
            return preview.candidate(branch, allow_source=True)

    def test_verification_branch_reuses_only_the_pinned_interactive_build(self):
        branch = "codex/mac-mlx-verify"
        self.assertEqual(self.select([RUN], artifacts(), branch), (REV, 123, 2))
        with self.assertRaisesRegex(ValueError, "No verified package"):
            self.select([{**RUN, "headBranch": branch}], artifacts(), branch)

    def test_exact_successful_attempt(self):
        self.assertEqual(self.select([RUN], artifacts()), (REV, 123, 2))

    def test_pinned_does_not_fall_back_to_source(self):
        for bad in ([], [{**RUN, "headSha": "b" * 40}], [{**RUN, "headBranch": "another"}],
                    [{**RUN, "event": "pull_request"}], [{**RUN, "name": "Other workflow"}]):
            with self.assertRaisesRegex(ValueError, "No verified package"):
                self.select(bad)
        for reports in (artifacts(True), artifacts().replace("models-2", "models-1")):
            with self.assertRaisesRegex(ValueError, "missing or expired"):
                self.select([RUN], reports)

    def test_product_divergence_is_fatal_for_release_checks(self):
        changed = subprocess.CompletedProcess(["git", "diff"], 1)
        with (
            patch.object(Path, "read_text", return_value=REV),
            patch.object(preview, "output", return_value=REV),
            patch.object(subprocess, "run", return_value=changed),
        ):
            for branch in preview.PINNED:
                with self.assertRaises(subprocess.CalledProcessError):
                    preview.candidate(branch, allow_source=True)
            self.assertIsNone(preview.candidate("codex/mac-model-lab", allow_source=True))
            with self.assertRaises(subprocess.CalledProcessError):
                preview.candidate("codex/mac-model-lab", allow_source=False)

    def test_main_uses_only_the_exact_workflow_checkout_and_preview_run(self):
        run = {**RUN, "headBranch": "main", "event": "workflow_dispatch"}
        env = {"GITHUB_REPOSITORY": "user/project", "GITHUB_SHA": REV}
        with (
            patch.object(preview.os, "environ", env),
            patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(["git"], 0)),
            patch.object(preview, "output") as output,
        ):
            output.side_effect = [REV, json.dumps([run]), artifacts()]
            self.assertEqual(preview.candidate("main", allow_source=False), (REV, 123, 2))
            self.assertIn("mac-preview.yml", output.call_args_list[1].args)
            for bad in (RUN, {**run, "headSha": "f" * 40}, {**run, "event": "pull_request"}):
                output.side_effect = [REV, json.dumps([bad])]
                with self.assertRaisesRegex(ValueError, "No verified package"):
                    preview.candidate("main", allow_source=False)
            output.side_effect = [REV, "[]"]
            self.assertIsNone(preview.candidate("main", allow_source=True))
            output.side_effect = ["f" * 40]
            with self.assertRaisesRegex(ValueError, "Checkout does not match"):
                preview.candidate("main", allow_source=True)

    def test_verify_both_digests_and_revision(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "package").mkdir()
            (root / "reference").mkdir()
            image = root / "package/Portrait-Craft-Preview-0.4.2-beta.2-metal-aaaaaaaa-arm64.dmg"
            image.write_bytes(b"test image")
            checksum = hashlib.sha256(image.read_bytes()).hexdigest()
            manifest = image.parent / "SHA256SUMS.txt"
            manifest.write_text(f"{checksum}  {image.name}\n")
            report = root / "reference/packaged-builtin.json"
            for rev, engine in (("b" * 40, "c" * 64), (REV, "invalid"), (REV, "c" * 64)):
                report.write_text(json.dumps({"build": {"revision": rev, "engine_sha256": engine}}))
                if rev == REV and len(engine) == 64:
                    self.assertEqual(preview.verify_image(root, REV), (image, engine))
                else:
                    with self.assertRaises(ValueError):
                        preview.verify_image(root, REV)
            image.write_bytes(b"other image")
            with self.assertRaisesRegex(ValueError, "digest"):
                preview.verify_image(root, REV)


if __name__ == "__main__":
    unittest.main()
