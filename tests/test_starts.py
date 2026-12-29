"""どの道具も、単独で起動したときに自分の読み込みを済ませられるか。ほかの試験は道具の置き場を全部 sys.path に入れてから読むので、道具の側の書き忘れが見えない。"""
import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 起動と同じに、道具のフォルダだけを読み込みの先頭に置いて、main は走らせない
LOAD = "import runpy, sys, pathlib; p = sys.argv[1]; sys.path[0] = str(pathlib.Path(p).parent); runpy.run_path(p, run_name='loaded')"


def load(path):
    r = subprocess.run([sys.executable, "-c", LOAD, str(path)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1"))
    return None if r.returncode == 0 else f"{path.name}: {r.stderr.strip().splitlines()[-1]}"


class StartsTest(unittest.TestCase):
    def test_every_tool_finds_its_modules(self):
        tools = [f for d in ("harness", "analysis", "estimate") for f in sorted((ROOT / d).glob("*.py"))]
        self.assertGreater(len(tools), 20)
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual([t for t in pool.map(load, tools) if t], [])


if __name__ == "__main__":
    unittest.main()
