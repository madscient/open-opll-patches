"""台ごとの経路の値（modelhead.BOARD）を、道具が読むことの試験。"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE = ("import json, sys; sys.path[:0] = ['estimate', 'analysis', 'harness']; import modelhead as mh, headfit; "
         "print(json.dumps([list(mh.COUPLING), mh.PAIR_GAIN, headfit.GAIN]))")


def read_with(board):
    env = dict(os.environ, OPLL_BOARD=str(board))
    return json.loads(subprocess.run([sys.executable, "-c", PROBE], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout)


class BoardTest(unittest.TestCase):
    def test_the_tools_read_the_board_file(self):
        with tempfile.TemporaryDirectory() as d:
            board = Path(d) / "board.json"
            board.write_text(json.dumps({"coupling": [40, 60], "gain": 0.8}), encoding="utf-8")
            self.assertEqual(read_with(board), [[40.0, 60.0], 0.8, 0.8])

    def test_without_a_board_file_the_measured_values_stay(self):
        self.assertEqual(read_with(Path(tempfile.gettempdir()) / "no-such-board.json"), [[45.0, 50.0], 0.773, 0.773])


if __name__ == "__main__":
    unittest.main()
