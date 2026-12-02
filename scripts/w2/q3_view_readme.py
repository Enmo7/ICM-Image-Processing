"""q3 viewing: append the q3 part (English + Egyptian Arabic + index) to
data/compare_w2/README.txt.

    .venv/Scripts/python scripts/w2/q3_view_readme.py

Run after q3_view.py (and after view_readme.py if that one is re-run: it rewrites the
file from scratch). Everything from the MARK line on is replaced, so re-running is safe.
Rates come from data/w2/view/<alias>.json (q1) and <alias>_q3.json (q3_view.py).
"""
import json

from sources import ALIASES, DATA
from view_make import OUT

MARK = "==== q3: ROI with the 1280-px detector / التجربة التالتة ===="
EN = """
New files in each folder (q3, rules/video_w2_q3.yaml):
  roi1280_cq38.mp4         ROI again, but the small on-camera detector (yolo26s) now looks
                           at the picture at 1280 px instead of 640 px, so it should find
                           far-away and small people; HEVC CQ 38
  plain_matched1280.mp4    normal HEVC (no smoothing) at the SAME average bitrate as
                           roi1280_cq38.mp4
  side_by_side_1280.mp4    four panels: source | plain | ROI-640 (q1) | ROI-1280 (q3),
                           each labelled with its kbit/s
  summary_1280.txt         sizes and kbit/s of the new files
What to look at: small and far-away people. In ROI-640 many of them were blurred with the
background; in ROI-1280 they should stay sharp. ROI-1280 keeps more of the picture sharp,
so it costs more bytes than ROI-640 at the same CQ (see the kbit/s labels).
Looking only: the decision uses the measured numbers (results/w2/q3_decision.txt).
"""
AR = """
ملفات جديدة في كل فولدر (التجربة التالتة q3):
  roi1280_cq38.mp4         نفس طريقتنا (الناس واضحين والخلفية متغبّشة)، بس الكاشف الصغير
                           (yolo26s) بقى بيبص على الصورة بدقة 1280 بدل 640، فالمفروض يشوف
                           الناس الصغيرين واللي بعيد؛ HEVC بجودة CQ 38
  plain_matched1280.mp4    ضغط عادي من غير تغبيش، بنفس متوسط حجم roi1280_cq38.mp4
  side_by_side_1280.mp4    أربعة جنب بعض: الأصلي | العادي | طريقتنا 640 (القديمة) |
                           طريقتنا 1280 (الجديدة)، ومكتوب على كل واحد kbit/s
  summary_1280.txt         أحجام الملفات الجديدة و kbit/s بتاعها
تبص على إيه: الناس الصغيرين واللي بعيد. في نسخة 640 ناس كتير منهم اتغبّشوا مع الخلفية؛
في نسخة 1280 المفروض يفضلوا واضحين. نسخة 1280 بتسيب جزء أكبر من الصورة واضح، فحجمها أكبر
من نسخة 640 عند نفس الـ CQ (شوف الأرقام المكتوبة).
ده للفرجة بس: القرار بيتاخد من الأرقام المقاسة (results/w2/q3_decision.txt).
"""


def index():
    rows = ["", "Index q3 / فهرس التجربة التالتة (kbit/s; % = plain vs ROI-1280)"]
    for alias in ALIASES:
        f = DATA / "view" / f"{alias}_q3.json"
        if not (OUT / alias / "side_by_side_1280.mp4").is_file() or not f.is_file():
            continue
        q1, q3 = json.loads((DATA / "view" / f"{alias}.json").read_text()), \
            json.loads(f.read_text())
        off = 100 * q3["off_by"]
        rows.append(f"  {alias:16s} ROI-640 {q1['roi_kbit_s']:7.1f}   ROI-1280 "
                    f"{q3['roi1280_kbit_s']:7.1f}   plain {q3['plain1280_kbit_s']:7.1f}   "
                    f"({off:+.1f} %" + (", NOT equal / مش متساويين)" if abs(off) > 5 else ")"))
    return rows


def main():
    path = OUT / "README.txt"
    text = path.read_text(encoding="utf-8-sig").split(MARK)[0].rstrip("\n")
    out = "\n".join([text, "", MARK, EN, "-" * 70, AR, *index(), ""])
    path.write_text(out, encoding="utf-8-sig")
    print(f"{path}: q3 part written ({len(index()) - 2} videos indexed)")


if __name__ == "__main__":
    main()
