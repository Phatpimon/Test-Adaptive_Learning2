"""
phase1_analytics.py  —  ขั้นที่ 1 (ยังไม่ใช้ LLM, คำนวณทั่วไป)

หน้าที่:
1. อ่านข้อมูลจาก mock_user_progress.json, mock_quiz_log.json, mock_user.json
2. ทำกราฟ 2 แกน ติดตามคะแนนของเด็ก
      - แกนซ้าย  : ความแม่นยำรายบทเรียน (accuracy ต่อ lesson/step)
      - แกนขวา   : จำนวนครั้งที่ตอบผิดสะสม (เห็นจุดอ่อน)
3. วิเคราะห์รูปแบบการตอบผิดซ้ำ -> หา "จุดอ่อน" (บทเรียนที่ผิดบ่อย)
4. สรุปว่า User คนนั้นเรียนได้ระดับไหน แล้วบรรจุลงใน context payload

ผลลัพธ์: User Progress payload ของแต่ละคน (dict) + ไฟล์กราฟ PNG ต่อ user
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # ทำงานได้แม้ไม่มีหน้าจอ (server / CI)
import matplotlib.pyplot as plt

from .common import (
    LEVEL_TO_NAME,
    NUM_TO_PROGRESS_LEVEL,
    OUTPUT_DIR,
    PROGRESS_LEVEL_TO_NUM,
    chapter_of_lesson,
    difficulty_level,
    index_users,
    load_all,
)

# เกณฑ์ว่าบทเรียนไหนคือ "จุดอ่อน": ตอบผิด >= 2 ครั้ง หรือ accuracy < 0.5
WEAK_MIN_WRONG = 2
WEAK_MAX_ACC = 0.5

# ฟอนต์ภาษาไทยใน matplotlib (ถ้ามี) — กันสระลอย/กล่องสี่เหลี่ยม
for _f in ("Tahoma", "TH Sarabun New", "Norasi", "Loma", "DejaVu Sans"):
    try:
        plt.rcParams["font.family"] = _f
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False


def _per_lesson_stats(logs: list[dict]) -> dict[str, dict]:
    """รวมสถิติรายบทเรียน (lesson/step) จาก log การตอบของผู้เรียนหนึ่งคน"""
    stats: dict[str, dict] = defaultdict(
        lambda: {"answered": 0, "correct": 0, "wrong": 0, "wrong_difficulties": Counter()}
    )
    for lg in logs:
        topic = lg.get("topic_id") or lg.get("lesson_id")
        s = stats[topic]
        s["answered"] += 1
        if lg.get("score", 0) == 1:
            s["correct"] += 1
        else:
            s["wrong"] += 1
            s["wrong_difficulties"][lg.get("difficulty", "basic")] += 1
    # คำนวณ accuracy
    for s in stats.values():
        s["accuracy"] = round(s["correct"] / s["answered"], 3) if s["answered"] else 0.0
    return dict(stats)


def _overall_level(progress_rows: list[dict], lesson_stats: dict[str, dict]) -> tuple[int, str]:
    """
    ตัดสินระดับรวมของผู้เรียน:
    ใช้ค่า level ที่ระบบคำนวณไว้แล้วใน user_progress (ถ่วงน้ำหนักตามจำนวนข้อ)
    ถ้าไม่มี progress ก็ประมาณจาก accuracy รวม
    """
    if progress_rows:
        weighted = 0
        total = 0
        for r in progress_rows:
            lvl = PROGRESS_LEVEL_TO_NUM.get(str(r.get("level", "basic")).lower(), 0)
            n = r.get("total_answered", 1) or 1
            weighted += lvl * n
            total += n
        num = round(weighted / total) if total else 0
    else:
        accs = [s["accuracy"] for s in lesson_stats.values() if s["answered"]]
        avg = sum(accs) / len(accs) if accs else 0
        num = 2 if avg >= 0.8 else 1 if avg >= 0.6 else 0
    return num, NUM_TO_PROGRESS_LEVEL[num]


def _target_difficulty(level_num: int, lesson_stats: dict[str, dict]) -> int:
    """
    ระดับความยากเป้าหมายของข้อสอบที่ควรเสนอ:
    ถ้าผู้เรียนแม่นแล้ว -> ดันขึ้น 1 ระดับ (ท้าทาย)
    ถ้ายังอ่อน -> คงระดับเดิมเพื่อทบทวน
    """
    accs = [s["accuracy"] for s in lesson_stats.values() if s["answered"]]
    avg = sum(accs) / len(accs) if accs else 0
    if avg >= 0.8 and level_num < 2:
        return level_num + 1
    return level_num


def build_user_payload(
    user: dict,
    logs: list[dict],
    progress_rows: list[dict],
) -> dict[str, Any]:
    """สร้าง context payload ของผู้เรียน 1 คน"""
    lesson_stats = _per_lesson_stats(logs)

    # หาจุดอ่อน: บทเรียนที่ผิดซ้ำหรือ accuracy ต่ำ
    weak = []
    for lesson, s in lesson_stats.items():
        if s["wrong"] >= WEAK_MIN_WRONG or (s["answered"] >= 2 and s["accuracy"] < WEAK_MAX_ACC):
            weak.append(
                {
                    "lesson_id": lesson,
                    "chapter_id": chapter_of_lesson(lesson),
                    "wrong_count": s["wrong"],
                    "accuracy": s["accuracy"],
                    # ระดับความยากที่ผิดบ่อยที่สุดของบทนี้
                    "common_wrong_difficulty": (
                        s["wrong_difficulties"].most_common(1)[0][0]
                        if s["wrong_difficulties"]
                        else None
                    ),
                }
            )
    weak.sort(key=lambda w: (-w["wrong_count"], w["accuracy"]))

    level_num, level_name = _overall_level(progress_rows, lesson_stats)
    target_diff = _target_difficulty(level_num, lesson_stats)

    overall_acc = (
        round(sum(s["correct"] for s in lesson_stats.values())
              / max(1, sum(s["answered"] for s in lesson_stats.values())), 3)
    )

    return {
        "user_id": user["user_id"],
        "display_name": user.get("display_name"),
        "grade_band": user.get("grade_band"),
        "level": level_name,                       # ระดับรวม (basic/intermediate/advanced)
        "level_num": level_num,                    # 0/1/2
        "target_difficulty_num": target_diff,      # ระดับความยากข้อสอบที่ควรเสนอ
        "target_difficulty_name": LEVEL_TO_NAME[target_diff],
        "overall_accuracy": overall_acc,
        "total_answered": sum(s["answered"] for s in lesson_stats.values()),
        "weak_lessons": weak[:5],                  # 5 จุดอ่อนหลัก
        "weak_lesson_ids": [w["lesson_id"] for w in weak[:5]],
        "per_lesson": {
            k: {"accuracy": v["accuracy"], "answered": v["answered"], "wrong": v["wrong"]}
            for k, v in lesson_stats.items()
        },
    }


def plot_user(payload: dict, save_dir: Path = OUTPUT_DIR) -> Path:
    """
    กราฟ 2 แกน ต่อผู้เรียน 1 คน:
      x = บทเรียน (lesson/step)
      แกนซ้าย (เส้น) = accuracy
      แกนขวา (แท่ง) = จำนวนตอบผิด
    """
    per = payload["per_lesson"]
    lessons = sorted(per.keys())
    acc = [per[l]["accuracy"] for l in lessons]
    wrong = [per[l]["wrong"] for l in lessons]

    fig, ax1 = plt.subplots(figsize=(max(8, len(lessons) * 0.55), 4.5))
    ax2 = ax1.twinx()

    ax1.bar(range(len(lessons)), wrong, color="#f0a3a3", alpha=0.6, label="ตอบผิด (ครั้ง)")
    ax1.set_ylabel("จำนวนตอบผิด", color="#c0392b")
    ax1.tick_params(axis="y", labelcolor="#c0392b")

    ax2.plot(range(len(lessons)), acc, "o-", color="#2471a3", linewidth=2, label="accuracy")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("accuracy (รายบทเรียน)", color="#2471a3")
    ax2.tick_params(axis="y", labelcolor="#2471a3")
    ax2.axhline(WEAK_MAX_ACC, color="#999", linestyle="--", linewidth=0.8)

    ax1.set_xticks(range(len(lessons)))
    ax1.set_xticklabels(lessons, rotation=60, ha="right", fontsize=7)
    ax1.set_xlabel("บทเรียน / ขั้นตอน (lesson_id)")
    plt.title(
        f"{payload['display_name']} ({payload['user_id']})  "
        f"ระดับ: {payload['level']}  acc รวม: {payload['overall_accuracy']}"
    )
    fig.tight_layout()
    out = save_dir / f"progress_{payload['user_id']}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def run(make_plots: bool = True, plot_user_ids: list[str] | None = None) -> dict[str, dict]:
    """
    รัน Phase 1 ทั้งหมด -> คืน dict {user_id: payload}
    และเขียนไฟล์ outputs/user_progress_payload.json
    """
    data = load_all()
    users = index_users(data["users"])

    # จัดกลุ่ม log และ progress ตาม user
    logs_by_user: dict[str, list] = defaultdict(list)
    for lg in data["quiz_log"]:
        logs_by_user[lg["user_id"]].append(lg)
    prog_by_user: dict[str, list] = defaultdict(list)
    for pr in data["user_progress"]:
        prog_by_user[pr["user_id"]].append(pr)

    payloads: dict[str, dict] = {}
    for uid, user in users.items():
        payloads[uid] = build_user_payload(user, logs_by_user.get(uid, []), prog_by_user.get(uid, []))

    # เขียน payload รวม
    out_path = OUTPUT_DIR / "user_progress_payload.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payloads, f, ensure_ascii=False, indent=2)

    # วาดกราฟ
    if make_plots:
        targets = plot_user_ids or list(payloads.keys())
        for uid in targets:
            if uid in payloads:
                plot_user(payloads[uid])

    print(f"[Phase1] สร้าง payload {len(payloads)} คน -> {out_path}")
    return payloads


if __name__ == "__main__":
    # ตัวอย่าง: รันแล้ววาดกราฟเฉพาะ 5 คนแรก
    ps = run(make_plots=True, plot_user_ids=[f"U-{i:05d}" for i in range(1, 6)])
    sample = next(iter(ps.values()))
    print(json.dumps(sample, ensure_ascii=False, indent=2)[:1200])
