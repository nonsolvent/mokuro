"""Generates manga-like test pages with known text, for bench/run.py. No real manga is used.

Each page has two or three panels with speech bubbles (vertical text, one to three columns) and sometimes a
horizontal narration box, in three Japanese fonts and several sizes. truth.json holds every text box's
position and its text, line by line.

Usage: python bench/make_pages.py <folder> [pages] [seed]. Needs Pillow and Japanese fonts (Noto CJK, IPA).
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),  # index 0: Noto Sans CJK JP
    ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 0),
    ("/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf", 0),
]
# Our own short lines, in the style of manga dialogue.
LINES = [
    "おはよう", "今日は寒いね", "どうしたの？", "早く行こう！", "ちょっと待って", "本当にそう思う？",
    "わからないよ", "大丈夫だって", "もう遅いよ", "明日また来るね", "ありがとう", "ごめんなさい",
    "それは無理だ", "信じられない", "ここはどこ？", "誰かいるの？", "静かにして", "お腹がすいた",
    "雨が降ってきた", "急がないと", "約束したでしょ", "覚えてないの？", "やっと会えた", "気をつけてね",
    "先生が呼んでる", "宿題を忘れた", "電車に遅れる", "窓を開けて", "どこへ行くの？", "一緒に帰ろう",
    "いい天気だな", "海が見たい", "夢じゃないよね", "落ち着いて", "何があったの？", "全部うそだった",
    "もう一度だけ", "負けないぞ", "ずっと待ってた", "お茶を入れたよ", "猫が逃げた！", "鍵がない",
    "楽しかったね", "また明日", "名前を教えて", "そんなはずない", "見つけたぞ", "手伝ってくれる？",
    "これで最後だ", "時間がない", "気にしないで", "うれしいな", "びっくりした", "そうだったのか",
]
NARRATION = [
    "その日の夕方", "三年後", "東京・駅前", "翌朝", "放課後の教室", "あの夏のこと", "数時間前",
]
# Vertical forms, as in printed manga: the text stays the plain characters.
VERTICAL = {"、": "︑", "。": "︒", "ー": "︱", "…": "︙"}
W, H = 1000, 1420


def vertical_box(draw, x_right, y_top, columns, font, size):
    """Draws columns right to left; returns the box around the text."""
    gap = int(size * 0.35)
    x = x_right
    bottom = y_top
    for column in columns:
        y = y_top
        for ch in column:
            ch = VERTICAL.get(ch, ch)
            w = draw.textlength(ch, font=font)
            draw.text((x - size + (size - w) / 2, y), ch, font=font, fill="black")
            y += int(size * 1.05)
        bottom = max(bottom, y)
        x -= size + gap
    return [x + gap, y_top, x_right, bottom]


def bubble(draw, rng, cx, cy, columns, font, size):
    longest = max(len(c) for c in columns)
    text_w = len(columns) * size + (len(columns) - 1) * int(size * 0.35)
    text_h = int(longest * size * 1.05)
    rx, ry = text_w / 2 + size * 0.9, text_h / 2 + size * 0.9
    draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill="white", outline="black", width=3)
    return vertical_box(draw, int(cx + text_w / 2), int(cy - text_h / 2), columns, font, size)


def narration(draw, x, y, text, font, size):
    w = draw.textlength(text, font=font)
    draw.rectangle((x - 12, y - 10, x + w + 12, y + size + 14), fill="white", outline="black", width=2)
    draw.text((x, y), text, font=font, fill="black")
    return [x, y, int(x + w), y + size]


def page(rng, fonts):
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    boxes = []
    panels = rng.choice([2, 3])
    step = (H - 80) / panels
    edges = [40] + [int(40 + step * i + rng.uniform(-60, 60)) for i in range(1, panels)] + [H - 40]
    for top, bottom in zip(edges, edges[1:]):
        draw.rectangle((30, top + 6, W - 30, bottom - 6), outline="black", width=4)
        # Light background lines, like screentone or speed lines, away from the bubbles.
        for _ in range(rng.randint(0, 6)):
            y = rng.randint(top + 20, bottom - 20)
            draw.line((40, y, rng.randint(80, 200), y + rng.randint(-30, 30)), fill=(150, 150, 150), width=2)
        slots = [W - 180 - i * 300 for i in range(rng.choice([1, 2, 3]))]
        for x in slots:
            font_path, index = rng.choice(FONTS)
            size = rng.choice([28, 32, 36, 40, 44])
            font = fonts[(font_path, size)]
            columns = rng.sample(LINES, rng.choice([1, 1, 2, 2, 3]))
            longest = max(len(c) for c in columns) * size * 1.05 + size * 2
            if longest > bottom - top - 60:
                continue
            cy = rng.uniform(top + 30 + longest / 2, bottom - 30 - longest / 2)
            box = bubble(draw, rng, x, cy, columns, font, size)
            boxes.append({"box": box, "vertical": True, "lines": columns})
        if rng.random() < 0.4:
            font_path, _ = rng.choice(FONTS)
            font = fonts[(font_path, 30)]
            text = rng.choice(NARRATION)
            boxes.append({"box": narration(draw, 60, top + 30, text, font, 30), "vertical": False, "lines": [text]})
    return img, boxes


def make(folder: Path, count: int = 24, seed: int = 1) -> dict:
    """Writes the pages into folder and truth.json beside it; returns the truth."""
    rng = random.Random(seed)
    fonts = {(p, s): ImageFont.truetype(p, s, index=i) for p, i in FONTS for s in (28, 30, 32, 36, 40, 44)}
    folder.mkdir(parents=True, exist_ok=True)
    truth = {}
    for n in range(1, count + 1):
        img, boxes = page(rng, fonts)
        img.save(folder / f"{n:03d}.png")
        truth[f"{n:03d}"] = boxes
    (folder.parent / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")
    return truth


def fonts_available() -> bool:
    return all(Path(p).is_file() for p, _ in FONTS)


def main():
    make(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 24, int(sys.argv[3]) if len(sys.argv) > 3 else 1)


if __name__ == "__main__":
    main()
