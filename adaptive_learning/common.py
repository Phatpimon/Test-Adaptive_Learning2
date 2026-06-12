"""
common.py
ฟังก์ชันกลางที่ใช้ร่วมกันทุก Phase:
- โหลดข้อมูลจากไฟล์ JSON
- ปรับ (normalize) ชื่อระดับความยากให้ตรงกัน เพราะ 3 แหล่งใช้คำไม่เหมือนกัน
    * quiz_log / user_progress : basic / intermediate / advanced
    * quiz_generated (คลังข้อสอบ)  : beginner / intermediate / advance
- map chapter_id / lesson_id
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# ที่อยู่ไฟล์ข้อมูล (เปลี่ยนได้ผ่าน env DATA_DIR เผื่อรันบน Colab / Codespaces)
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", Path(__file__).resolve().parent.parent / "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# ระดับความยาก: รวมทุกชื่อให้เป็นตัวเลข canonical 0 / 1 / 2
#   0 = ง่าย   1 = กลาง   2 = ยาก
# ---------------------------------------------------------------------------
DIFFICULTY_TO_LEVEL: dict[str, int] = {
    # คลังข้อสอบ (quiz_generated)
    "beginner": 0,
    "intermediate": 1,
    "advance": 2,
    # quiz_log / user_progress
    "basic": 0,
    "advanced": 2,
}
LEVEL_TO_NAME = {0: "ง่าย (beginner)", 1: "กลาง (intermediate)", 2: "ยาก (advance)"}

# ระดับความสามารถผู้เรียน (level ใน user_progress) -> ตัวเลข
PROGRESS_LEVEL_TO_NUM = {"basic": 0, "intermediate": 1, "advanced": 2}
NUM_TO_PROGRESS_LEVEL = {0: "basic", 1: "intermediate", 2: "advanced"}


def difficulty_level(raw: str | None) -> int:
    """แปลงชื่อระดับความยาก (จากแหล่งไหนก็ได้) เป็นตัวเลข 0/1/2"""
    if raw is None:
        return 0
    return DIFFICULTY_TO_LEVEL.get(str(raw).strip().lower(), 0)


def chapter_of_lesson(lesson_id: str) -> int:
    """'1.2.3' -> 1  (เลขบทคือตัวเลขตัวแรก)"""
    try:
        return int(str(lesson_id).split(".")[0])
    except (ValueError, IndexError):
        return -1


# ---------------------------------------------------------------------------
# โหลดไฟล์
# ---------------------------------------------------------------------------
def _load(name: str) -> Any:
    path = DATA_DIR / name
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_all() -> dict[str, Any]:
    """
    คืน dict ที่มี users, quiz_log, user_progress, quiz_bank
    รองรับทั้งกรณีไฟล์ progress มี key ครบ (user/quiz_log/user_progress)
    และกรณีไฟล์แยกกัน
    """
    users = _load("mock_user.json")
    quiz_log = _load("mock_quiz_log.json")
    progress_file = _load("mock_user_progress.json")
    bank = _load("quiz_generated.json")

    # mock_user_progress.json เป็น dict ที่มี user/quiz_log/user_progress รวมอยู่
    if isinstance(progress_file, dict) and "user_progress" in progress_file:
        user_progress = progress_file["user_progress"]
        # ใช้ user/quiz_log จากไฟล์รวมถ้าไฟล์แยกไม่มี (กันข้อมูลไม่ครบ)
        users = users or progress_file.get("user")
        quiz_log = quiz_log or progress_file.get("quiz_log")
    else:
        user_progress = progress_file

    return {
        "users": users,
        "quiz_log": quiz_log,
        "user_progress": user_progress,
        "quiz_bank": bank["items"] if isinstance(bank, dict) else bank,
    }


def index_users(users: list[dict]) -> dict[str, dict]:
    return {u["user_id"]: u for u in users}


def index_bank_by_lesson(bank: list[dict]) -> dict[str, list[dict]]:
    """จัดกลุ่มข้อสอบในคลังตาม lesson_id เพื่อค้นเร็ว"""
    out: dict[str, list[dict]] = {}
    for item in bank:
        out.setdefault(item["lesson_id"], []).append(item)
    return out
