"""Count spoken words per speaker in script.md (spoken text + transitions; excludes headers and Q&A)."""
import re
from collections import Counter
from pathlib import Path

WPM = 140
text = Path(__file__).with_name("script.md").read_text(encoding="utf-8-sig").split("## Likely Q&A")[0]
words, slide_words, speaker = Counter(), {}, None
for block in re.split(r"(?m)^## ", text)[1:]:
    title, body = block.split("\n", 1)
    for line in body.splitlines():
        m = re.fullmatch(r"\*\*(Speaker \d)\*\*", line.strip())
        if m:
            speaker = m.group(1)
            continue
        t = re.match(r"\*Transition \((Speaker \d)\):\*(.*)", line.strip())
        if t:
            n = len(re.sub(r"\[[^\]]*\]", "X", t.group(2)).split())
            words[t.group(1)] += n; slide_words[title] = slide_words.get(title, 0) + n
            continue
        if line.strip() and not line.startswith(("#", "|", "---")) and speaker:
            n = len(re.sub(r"\[[^\]]*\]", "X", line).split())
            words[speaker] += n; slide_words[title] = slide_words.get(title, 0) + n
for t, n in slide_words.items():
    print(f"{t:70s} {n:4d} words  {n / WPM * 60:4.0f} s")
total = sum(words.values())
for s in sorted(words):
    sec = words[s] / WPM * 60
    print(f"{s}: {words[s]} words, {int(sec // 60)}:{int(sec % 60):02d}")
sec = total / WPM * 60
print(f"Total: {total} words, {int(sec // 60)}:{int(sec % 60):02d} at {WPM} wpm")
