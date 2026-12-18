"""README uchun banner rasmini yaratadi: assets/banner.png

    python assets/make_banner.py

Faqat Pillow kerak. Rasm kod bilan chiziladi (tashqi rasm ishlatilmaydi).
"""
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, S = 1280, 360, 2          # S — silliq chiziqlar uchun 2x chizib kichraytiramiz
OUT = Path(__file__).resolve().parent / "banner.png"

BG1, BG2 = (13, 17, 23), (22, 27, 34)
BLUE, GREEN, RED = (88, 166, 255), (63, 185, 80), (248, 81, 73)
ORANGE, PURPLE = (240, 136, 62), (188, 140, 255)
TEXT, MUTED = (230, 237, 243), (139, 148, 158)
MODELS = [("Logistic Regression", BLUE), ("Decision Tree", ORANGE),
          ("Random Forest", GREEN), ("XGBoost", RED), ("LightGBM", PURPLE)]


def font(size, bold=False):
    names = (["Inter-Bold.otf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"] if bold
             else ["Inter-Medium.otf", "DejaVuSans.ttf", "Arial.ttf", "arial.ttf"])
    dirs = ["/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/dejavu",
            "/Library/Fonts", "C:/Windows/Fonts", ""]
    for n in names:
        for d in dirs:
            try:
                return ImageFont.truetype(str(Path(d) / n) if d else n, size * S)
            except OSError:
                continue
    return ImageFont.load_default()


def s(*v):
    return [x * S for x in v]


def main():
    img = Image.new("RGB", (W * S, H * S), BG1)
    d = ImageDraw.Draw(img)

    # fon: vertikal gradient + nozik to'r
    for y in range(H * S):
        t = y / (H * S)
        d.line([(0, y), (W * S, y)], fill=tuple(int(BG1[i] + (BG2[i] - BG1[i]) * t) for i in range(3)))
    for x in range(0, W, 40):
        d.line(s(x, 0, x, H), fill=(28, 33, 40), width=S)
    for y in range(0, H, 40):
        d.line(s(0, y, W, y), fill=(28, 33, 40), width=S)

    # o'ng tomonda tranzaksiyalar "bulut"i: ko'k — normal, qizil — fraud
    rnd = random.Random(7)
    for _ in range(420):
        x, y = rnd.gauss(1135, 62), rnd.gauss(185, 62)
        r = rnd.choice((2, 2, 3))
        d.ellipse(s(x - r, y - r, x + r, y + r), fill=(48, 86, 132))
    for x, y in [(1200, 66), (1236, 112), (1015, 305), (1240, 262), (1160, 36), (1050, 52)]:
        d.ellipse(s(x - 9, y - 9, x + 9, y + 9), outline=RED, width=2 * S)
        d.ellipse(s(x - 4, y - 4, x + 4, y + 4), fill=RED)

    # glow
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse(s(40, 40, 330, 330), fill=(88, 166, 255, 70))
    glow = glow.filter(ImageFilter.GaussianBlur(60 * S))
    img.paste(glow, (0, 0), glow)
    d = ImageDraw.Draw(img)

    # kredit karta
    card = Image.new("RGBA", (250 * S, 158 * S), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    grad = Image.new("RGBA", card.size)
    gdr = ImageDraw.Draw(grad)
    for x in range(card.size[0]):
        t = x / card.size[0]
        c = tuple(int(BLUE[i] * (1 - t) + PURPLE[i] * t) for i in range(3)) + (255,)
        gdr.line([(x, 0), (x, card.size[1])], fill=c)
    mask = Image.new("L", card.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, card.size[0] - 1, card.size[1] - 1], radius=16 * S, fill=255)
    card.paste(grad, (0, 0), mask)
    cd.rounded_rectangle(s(22, 46, 62, 76), radius=5 * S, fill=(230, 196, 110))
    for i in range(4):
        cd.text(s(22 + i * 54, 100), "••••", font=font(18, True), fill=(255, 255, 255, 230))
    cd.text(s(22, 18), "CARD", font=font(14, True), fill=(255, 255, 255, 200))
    card = card.rotate(-8, resample=Image.BICUBIC, expand=True)
    img.paste(card, s(70, 92), card)
    d = ImageDraw.Draw(img)

    # qalqon + "!"
    cx, cy, w, h = 285, 232, 92, 108
    shield = [(cx, cy - h / 2), (cx + w / 2, cy - h / 2 + 18), (cx + w / 2, cy + 4),
              (cx, cy + h / 2), (cx - w / 2, cy + 4), (cx - w / 2, cy - h / 2 + 18)]
    d.polygon([tuple(v * S for v in p) for p in shield], fill=RED, outline=(255, 255, 255), width=3 * S)
    d.rounded_rectangle(s(cx - 6, cy - 30, cx + 6, cy + 10), radius=5 * S, fill=(255, 255, 255))
    d.ellipse(s(cx - 7, cy + 18, cx + 7, cy + 32), fill=(255, 255, 255))

    # matn
    x0 = 400
    d.text(s(x0, 78), "Fraudulent Transaction Detector", font=font(46, True), fill=TEXT)
    d.text(s(x0, 140), "Kredit karta firibgarligini aniqlash", font=font(26), fill=BLUE)
    d.text(s(x0, 182), "284,807 tranzaksiya  ·  SMOTE  ·  Tkinter GUI  ·  10 ta grafik",
           font=font(17), fill=MUTED)

    # model "pill"lari
    x, y = x0, 238
    f = font(15, True)
    for name, col in MODELS:
        tw = d.textlength(name, font=f) / S
        d.rounded_rectangle(s(x, y, x + tw + 34, y + 34), radius=17 * S,
                            fill=tuple(int(c * 0.22 + BG2[i] * 0.78) for i, c in enumerate(col)),
                            outline=col, width=2 * S)
        d.ellipse(s(x + 12, y + 13, x + 20, y + 21), fill=col)
        d.text(s(x + 26, y + 7), name, font=f, fill=TEXT)
        x += tw + 46

    img = img.resize((W, H), Image.LANCZOS)
    img.save(OUT, optimize=True)
    print(f"Saqlandi: {OUT} ({W}x{H})")


if __name__ == "__main__":
    main()
