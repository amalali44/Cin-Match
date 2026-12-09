"""CLI grid validation must run before optional Spark startup."""

import io
import unittest
from contextlib import redirect_stderr

from recsys.cli import main


class ExperimentCommandTests(unittest.TestCase):
    def test_cli_rejects_grid_before_optional_runtime_startup(self):
        with redirect_stderr(io.StringIO()) as error:
            result = main(["experiment", "--data", "unused", "--output", "unused", "--engine", "als", "--ranks", "0"])
        self.assertEqual(result, 2)
        self.assertIn("ranks", error.getvalue())
