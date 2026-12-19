import unittest

from commit_pipeline import next_versions


class CommitPipelineTests(unittest.TestCase):
    def test_next_versions(self) -> None:
        self.assertEqual(
            next_versions("0.1.9"),
            ("0.1.10", "0.2.0", "1.0.0"),
        )

    def test_next_versions_rejects_invalid_semver(self) -> None:
        with self.assertRaises(ValueError):
            next_versions("1.2")


if __name__ == "__main__":
    unittest.main()
