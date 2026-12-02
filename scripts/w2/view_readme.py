"""Step 5d (viewing): data/compare_w2/README.txt, an index in English and Egyptian Arabic.

    .venv/Scripts/python scripts/w2/view_readme.py

Written by a script so the index always lists the folders that really exist, with the
rates of each pair copied from data/w2/view/<alias>.json (view_encode.py, view_make.py).
"""
import json

from sources import ALIASES, DATA
from view_make import OUT

EN = """WEEK 2 VIEWING FOLDER (private: never upload or share these videos)

Each sub-folder is one camera video. Inside:
  source.mp4         the original video (the part that was tested)
  roi_cq38.mp4       our edge ROI: people kept sharp, background smoothed, HEVC, CQ 38
  plain_matched.mp4  normal HEVC (hevc_nvenc, no smoothing) at the SAME average bitrate
  side_by_side.mp4   source | plain | ROI next to each other, each labelled with kbit/s
  summary.txt        sizes, kbit/s, frames, and how many people the two detectors
                     (YOLO11m, YOLO26m) still find in each file (1 frame per second)

How to compare: play side_by_side.mp4 first. Both coded files cost about the same bytes
(see the index; NVENC missed the target by > 5 % on two videos even after one
correction, marked "NOT equal"), so look at the PEOPLE: faces, helmets, hands, far-away
workers. ROI is meant to keep them cleaner and blurs the background on purpose, BUT a
person the small on-camera detector (yolo26s) misses is blurred with the background:
look for that too. For fine detail open roi_cq38.mp4 and plain_matched.mp4 full screen
(side_by_side is scaled down and re-encoded).
This folder is for looking only: the decision uses the measured numbers
(results/w2/q1_decision.txt).
"""

AR = """فولدر الفرجة - الأسبوع التاني (خاص: ماتبعتش الفيديوهات دي لحد ولا ترفعها في أي حتة)

كل فولدر جوه = فيديو كاميرا واحد. وجواه:
  source.mp4         الفيديو الأصلي (الجزء اللي اتجرّب)
  roi_cq38.mp4       طريقتنا: الناس واضحين والخلفية متغبّشة، HEVC بجودة CQ 38
  plain_matched.mp4  ضغط عادي من غير تغبيش، بنفس متوسط الحجم بالظبط (نفس kbit/s)
  side_by_side.mp4   التلاتة جنب بعض: الأصلي | العادي | طريقتنا، ومكتوب على كل واحد kbit/s
  summary.txt        الأحجام، وعدد الناس اللي الكاشفين (YOLO11m و YOLO26m) لسه شايفينهم
                     في كل ملف (فريم واحد كل ثانية)

إزاي تقارن: شغّل side_by_side.mp4 الأول. الملفين المضغوطين واخدين تقريبًا نفس الحجم
(شوف الفهرس تحت؛ في فيديوهين الفرق أكتر من 5 % ومكتوب جنبهم "مش متساويين")، فبص على
الناس نفسهم: الوشوش، الخوذ، الإيدين، العمال اللي بعيد. المفروض طريقتنا تخليهم أوضح،
والخلفية متغبّشة عن قصد، بس لو الكاشف الصغير اللي على الكاميرا (yolo26s) مشافش حد،
الشخص ده بيتغبّش مع الخلفية: دوّر على ده كمان. لو عايز تشوف التفاصيل الدقيقة افتح roi_cq38.mp4 و
plain_matched.mp4 على الشاشة كلها (side_by_side متصغّر ومتعاد ضغطه).
الفولدر ده للفرجة بس: القرار بيتاخد من الأرقام المقاسة (results/w2/q1_decision.txt).
"""


def main():
    rows = ["", "Index / الفهرس (kbit/s; % = plain vs ROI CQ 38 / طريقتنا مقابل العادي)"]
    for alias in ALIASES:
        spec_file = DATA / "view" / f"{alias}.json"
        if not (OUT / alias / "side_by_side.mp4").is_file() or not spec_file.is_file():
            continue
        s = json.loads(spec_file.read_text())
        rows.append(f"  {alias:16s} source {s.get('source_kbit_s', float('nan')):7.0f}   "
                    f"plain {s['plain_kbit_s']:6.1f}   ROI {s['roi_kbit_s']:6.1f}   "
                    f"({100 * s['off_by']:+.1f} %" + (", NOT equal / مش متساويين)"
                                                       if abs(s["off_by"]) > 0.05 else ")"))
    text = EN + "\n" + "-" * 70 + "\n\n" + AR + "\n".join(rows) + "\n"
    (OUT / "README.txt").write_text(text, encoding="utf-8-sig")
    # the console may not print Arabic (cp1252): the file is UTF-8, report the rows only
    print(OUT / "README.txt", "written,", len(rows) - 2, "videos")


if __name__ == "__main__":
    main()
