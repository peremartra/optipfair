"""Tests ensuring importing optipfair does not configure root logging."""

import subprocess
import sys
import unittest


class TestLibraryLogging(unittest.TestCase):
    """Verify optipfair follows Python library logging best practices."""

    def test_import_does_not_configure_root_logger(self):
        """Importing optipfair must not attach handlers or change the root logger level."""
        code = (
            "import logging\n"
            "assert logging.root.handlers == [], f'Unexpected pre-existing handlers: {logging.root.handlers}'\n"
            "initial_level = logging.root.level\n"
            "import optipfair\n"
            "assert logging.root.handlers == [], f'optipfair added root handlers: {logging.root.handlers}'\n"
            "assert logging.root.level == initial_level, (\n"
            "    f'optipfair changed root level from {initial_level} to {logging.root.level}'\n"
            ")\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"Subprocess failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )

    def test_downstream_basic_config_takes_effect_after_import(self):
        """A downstream application's logging.basicConfig() must work after importing optipfair."""
        code = (
            "import logging\n"
            "import optipfair\n"
            "logging.basicConfig(level=logging.DEBUG, format='CUSTOM:%(levelname)s:%(message)s')\n"
            "assert logging.root.level == logging.DEBUG\n"
            "assert len(logging.root.handlers) == 1\n"
            "assert logging.root.handlers[0].formatter._fmt == 'CUSTOM:%(levelname)s:%(message)s'\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"Subprocess failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )

    def test_cli_quiet_sets_warning_level_in_fresh_process(self):
        """Importing CLI and invoking prune --quiet must configure WARNING level."""
        code = (
            "import logging\n"
            "from unittest.mock import MagicMock, patch\n"
            "from click.testing import CliRunner\n"
            "from optipfair.cli.commands import prune\n"
            "runner = CliRunner()\n"
            "stats = {\n"
            "    'original_parameters': 100,\n"
            "    'pruned_parameters': 80,\n"
            "    'reduction': 20,\n"
            "    'percentage_reduction': 20.0,\n"
            "    'expansion_rate': 300.0,\n"
            "}\n"
            "with patch('optipfair.cli.commands.AutoModelForCausalLM'), \\\n"
            "     patch('optipfair.cli.commands.AutoTokenizer'), \\\n"
            "     patch('optipfair.cli.commands.prune_model', return_value=(MagicMock(), stats)), \\\n"
            "     patch('os.makedirs'):\n"
            "    res = runner.invoke(prune, [\n"
            "        '--model-path', 'm', '--output-path', './out',\n"
            "        '--device', 'cpu', '--quiet'\n"
            "    ])\n"
            "assert res.exit_code == 0, res.output\n"
            "assert logging.root.level == logging.WARNING, f'Expected WARNING, got {logging.root.level}'\n"
            "assert logging.root.handlers[0].formatter._fmt == '%(message)s'\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"Subprocess failed.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
