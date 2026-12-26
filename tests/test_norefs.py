"""道具の説明が、公開しない計画書に頼っていないことを確かめる。道具は計画書と別に公開するので、計画書の節を指すと読み手がたどれない。"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = ("estimate", "analysis", "harness", "tests")
# 計画書の名前は、この試験が自分に当たらないよう組み立てる
DOCS = re.compile("|".join(re.escape(n + ".md") for n in ("plan", "feasibility")))
# 「§2」や、「5.20 の表」「（5.16）」のような節の番号。数値の定数（1.5dB、0.25 秒）には当たらない形に絞る
SECTION = re.compile(r"§\s*\d|(?<![\d.\w])[1-9]\d?\.\d{1,2}\s*の\s*(?:[A-D](?![a-zA-Z])|表|形|方法|録音|曲|組|規則|読み|段|訂正|模型|実チップ)|[（。、]\s*[1-9]\d?\.\d{1,2}\s*[）)]")


def offenders(text):
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if DOCS.search(line) or SECTION.search(line):
            out.append(f"{i}: {line.strip()[:100]}")
    return out


class NoPlanReferenceTest(unittest.TestCase):
    def test_tools_do_not_point_into_the_plan(self):
        bad = []
        for folder in FOLDERS:
            for f in sorted((ROOT / folder).iterdir()):
                if f.suffix in (".py", ".sh") and f.name != Path(__file__).name:
                    bad += [f"{folder}/{f.name}:{q}" for q in offenders(f.read_text(encoding="utf-8"))]
        self.assertEqual(bad, [], "\n" + "\n".join(bad[:20]))

    def test_the_patterns_catch_the_usual_forms(self):
        for line in ("# 録音の間は LFO を止める（5.13）。", "# 5.25 の表の値", "（plan" + ".md 5.28）", "（" + "feasibility" + ".md 11.1）", "WAV に書く。§2。"):
            self.assertTrue(offenders(line), line)
        for line in ("ACCEPT = 1.5  # 合格の線（dB）", "WIN = (0.08, 0.27)   # 区間（秒）", "# 雑音でも線の割合が 0.9 前後に出た", "# 次点 +28.5）、広く取る", "t3, td = cross(3.0), cross(drop)"):
            self.assertFalse(offenders(line), line)


if __name__ == "__main__":
    unittest.main()
