from pathlib import Path
import unittest


class TestCourseCodeOwners(unittest.TestCase):
    def test_default_owner(self):
        root = Path(__file__).resolve().parents[1]
        owners = root / ".github" / "CODEOWNERS"
        lines = owners.read_text(encoding="utf-8").splitlines()
        rules = [line.split() for line in lines]
        self.assertIn(["*", "@cwlia"], rules)


if __name__ == "__main__":
    unittest.main()