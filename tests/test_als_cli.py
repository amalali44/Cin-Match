"""CLI validation stays independent of the optional Spark runtime."""

import io
import unittest
from contextlib import redirect_stderr

from recsys.cli import main


class ALSCommandTests(unittest.TestCase):
    def test_cli_rejects_bad_config_before_starting_spark(self):
        # Invalid hyperparameters should produce a concise CLI error before any
        # JVM startup or filesystem scan, even on a lightweight installation.
        with redirect_stderr(io.StringIO()) as error:
            result = main(["als-train", "--data", "missing", "--output", "unused", "--rank", "0"])
        self.assertEqual(result, 2)
        self.assertIn("rank", error.getvalue())
