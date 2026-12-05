import json
import re
from pathlib import Path

path = Path(r"c:\Users\okevi\SJSU\DATA298\298P\data\cleaned\jasonlemkin_blog.jsonl")
want = {2740, 3293}
bodies = {}
for number, line in enumerate(path.open(encoding="utf-8"), start=1):
    if number in want:
        bodies[number] = json.loads(line)
word = re.compile(r"[A-Za-z']+")


def context(body: str, needle: list[str]) -> str:
    words = [(match.group(), match.start(), match.end()) for match in word.finditer(body)]
    lows = [item[0].lower() for item in words]
    for index in range(len(lows) - len(needle) + 1):
        if lows[index : index + len(needle)] != needle:
            continue
        start = words[max(0, index - 14)][1]
        end = words[min(len(words) - 1, index + len(needle) + 16)][2]
        return re.sub(r"\s+", " ", body[start:end])
    return "NOTFOUND"


print(bodies[2740]["title"])
print(context(bodies[2740]["content"], "here s what i ve learned over time".split()))
print("---")
print(bodies[3293]["title"])
print(context(bodies[3293]["content"], "there are only so many times you can".split()))
