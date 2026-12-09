"""Count X (Twitter) weighted length for each <!-- post --> block in a markdown file.

X counts a URL as 23 and most characters outside Latin and general punctuation as 2.
Usage: python x_len.py FILE
"""

import re
import sys

URL = re.compile(r"https?://\S+")
LIGHT = [(0, 4351), (8192, 8205), (8208, 8223), (8242, 8247)]


def weight(text: str) -> int:
    n = 0
    for chunk in URL.split(text):
        for ch in chunk:
            n += 1 if any(lo <= ord(ch) <= hi for lo, hi in LIGHT) else 2
    return n + 23 * len(URL.findall(text))


def main(path: str) -> int:
    text = open(path, encoding="utf-8").read()
    posts = re.findall(r"<!-- post -->\n(.*?)\n<!-- /post -->", text, re.S)
    bad = 0
    for i, post in enumerate(posts, 1):
        n = weight(post.strip())
        bad += n > 280
        print(f"{i:2d}  {n:3d}  {'OVER' if n > 280 else 'ok'}  {post.strip()[:50]!r}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
