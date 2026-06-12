"""
phase2_claude_agent.py  —  ขั้นที่ 2 (ใช้ Agent Claude Sonnet)

หน้าที่ของ Agent:
1. อ่าน User Progress payload (จาก Phase 1)
2. วิเคราะห์ว่าเรียนเก่งระดับไหน + มักผิดบทเรียนไหน
3. เรียก "เครื่องมือ" (tool) ค้นคลังข้อสอบ quiz_generated.json ให้แมตช์จุดอ่อน/ระดับ
4. Output ควิซที่แมตช์ 3 ข้อ ให้ผู้เรียนคนนั้น

ใช้ Claude Sonnet (claude-sonnet-4-6) ผ่าน Anthropic SDK + tool use (agentic loop)
ถ้าไม่มี ANTHROPIC_API_KEY จะ fallback เป็นตัวเลือกแบบ heuristic เพื่อให้ pipeline เดินต่อได้
"""

from __future__ import annotations

import json
import os
from typing import Any

from .common import (
    OUTPUT_DIR,
    difficulty_level,
    index_bank_by_lesson,
    load_all,
)

MODEL = "claude-sonnet-4-6"           # ตามโจทย์: ใช้ Claude Sonnet เป็น Agent
N_RECOMMEND = 3                       # เสนอ 3 ข้อ/คน

# ---------------------------------------------------------------------------
# เครื่องมือที่ Agent เรียกใช้: ค้นคลังข้อสอบ
# (ใช้เป็นทั้ง python function ปกติ และเป็น tool ของ Claude)
# ---------------------------------------------------------------------------
_BANK_BY_LESSON: dict[str, list[dict]] = {}
_BANK_ALL: list[dict] = []


def _ensure_bank() -> None:
    global _BANK_BY_LESSON, _BANK_ALL
    if not _BANK_ALL:
        data = load_all()
        _BANK_ALL = data["quiz_bank"]
        _BANK_BY_LESSON = index_bank_by_lesson(_BANK_ALL)


def search_quiz_bank(lesson_id: str | None = None,
                     chapter_id: int | None = None,
                     difficulty_num: int | None = None) -> list[dict]:
    """
    ค้นข้อสอบในคลังตามเงื่อนไข. คืนรายการแบบย่อ (quiz_id, lesson_id, difficulty, question)
    - lesson_id     : เจาะจงบทเรียน เช่น '2.2.1'
    - chapter_id    : ทั้งบท เช่น 2
    - difficulty_num: 0=ง่าย 1=กลาง 2=ยาก (กรองตามระดับ)
    """
    _ensure_bank()
    pool = _BANK_BY_LESSON.get(lesson_id, []) if lesson_id else list(_BANK_ALL)
    out = []
    for q in pool:
        if chapter_id is not None and not q["lesson_id"].startswith(f"{chapter_id}."):
            continue
        if difficulty_num is not None and difficulty_level(q["difficulty"]) != difficulty_num:
            continue
        out.append(
            {
                "quiz_id": q["quiz_id"],
                "lesson_id": q["lesson_id"],
                "difficulty": q["difficulty"],
                "difficulty_num": difficulty_level(q["difficulty"]),
                "question": q["question"],
            }
        )
    return out


# ---------------------------------------------------------------------------
# กลยุทธ์เลือกแบบ heuristic (ใช้เป็น fallback และเป็น baseline)
# ---------------------------------------------------------------------------
def heuristic_select(payload: dict, n: int = N_RECOMMEND) -> list[dict]:
    """เลือกข้อสอบ n ข้อ: เน้นจุดอ่อนก่อน + คุมระดับความยากให้ตรงเป้าหมาย"""
    _ensure_bank()
    target = payload["target_difficulty_num"]
    picks: list[dict] = []
    seen: set[str] = set()

    # 1) เจาะจุดอ่อนรายบท (ระดับเป้าหมายก่อน แล้วค่อยผ่อนเงื่อนไข)
    for lesson in payload["weak_lesson_ids"]:
        for diff in (target, target - 1, target + 1):
            for q in search_quiz_bank(lesson_id=lesson, difficulty_num=diff):
                if q["quiz_id"] not in seen:
                    picks.append(q)
                    seen.add(q["quiz_id"])
                    break
            if len(picks) >= n:
                break
        if len(picks) >= n:
            break

    # 2) ถ้ายังไม่ครบ เติมจากทั้งบท (chapter ของจุดอ่อน หรือทั้งคลัง) ที่ระดับเป้าหมาย
    if len(picks) < n:
        chapters = [w["chapter_id"] for w in payload["weak_lessons"]] or [None]
        for ch in chapters:
            for q in search_quiz_bank(chapter_id=ch, difficulty_num=target):
                if q["quiz_id"] not in seen:
                    picks.append(q)
                    seen.add(q["quiz_id"])
                if len(picks) >= n:
                    break
            if len(picks) >= n:
                break

    # 3) เผื่อสุดท้ายยังไม่ครบ เติมข้อใดก็ได้ที่ระดับใกล้เคียง
    if len(picks) < n:
        for q in search_quiz_bank(difficulty_num=target):
            if q["quiz_id"] not in seen:
                picks.append(q)
                seen.add(q["quiz_id"])
            if len(picks) >= n:
                break

    return picks[:n]


# ---------------------------------------------------------------------------
# Agent Claude Sonnet (tool use)
# ---------------------------------------------------------------------------
def _claude_select(payload: dict, n: int = N_RECOMMEND) -> dict[str, Any]:
    """
    ให้ Claude Sonnet ทำหน้าที่ Agent: วิเคราะห์ + เรียก tool ค้นคลัง + เลือก n ข้อ
    คืน dict {recommended_quiz_ids, reasoning, raw}
    """
    import anthropic
    from anthropic import beta_tool

    client = anthropic.Anthropic()  # ใช้ ANTHROPIC_API_KEY จาก env

    @beta_tool
    def search_quizzes(lesson_id: str = "", chapter_id: int = -1, difficulty_num: int = -1) -> str:
        """ค้นข้อสอบในคลังเพื่อหาข้อที่แมตช์ผู้เรียน

        Args:
            lesson_id: รหัสบทเรียนเจาะจง เช่น "2.2.1" (เว้นว่างถ้าไม่ระบุ)
            chapter_id: เลขบท เช่น 2 (ใส่ -1 ถ้าไม่ระบุ)
            difficulty_num: ระดับความยาก 0=ง่าย 1=กลาง 2=ยาก (ใส่ -1 ถ้าไม่ระบุ)
        """
        res = search_quiz_bank(
            lesson_id=lesson_id or None,
            chapter_id=None if chapter_id < 0 else chapter_id,
            difficulty_num=None if difficulty_num < 0 else difficulty_num,
        )
        return json.dumps(res[:25], ensure_ascii=False)

    system = (
        "คุณคือ Agent ผู้ช่วยครู ออกแบบแบบฝึกหัดเฉพาะบุคคลสำหรับเด็ก ป.3-4. "
        "เป้าหมาย: เลือกควิซจากคลังให้แมตช์กับ User Progress โดย "
        "(1) ระดับความยากต้องตรงกับ target_difficulty_num ของผู้เรียน "
        "(2) ให้ความสำคัญกับบทเรียนที่เป็นจุดอ่อน (weak_lesson_ids) ก่อน. "
        "ใช้เครื่องมือ search_quizzes เพื่อค้นข้อสอบจริงเท่านั้น ห้ามแต่ง quiz_id เอง."
    )
    user_msg = (
        f"นี่คือ User Progress:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
        f"จงเลือกควิซที่เหมาะสม {n} ข้อให้ผู้เรียนคนนี้ "
        f"แล้วตอบกลับเป็น JSON เท่านั้น รูปแบบ: "
        f'{{"recommended_quiz_ids": ["...","...","..."], "reasoning": "เหตุผลสั้นๆ"}}'
    )

    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=2000,
        system=system,
        tools=[search_quizzes],
        messages=[{"role": "user", "content": user_msg}],
    )
    final_text = ""
    for message in runner:
        for block in message.content:
            if block.type == "text":
                final_text += block.text

    # ดึง JSON ก้อนสุดท้ายจากคำตอบ
    parsed = _extract_json(final_text)
    ids = parsed.get("recommended_quiz_ids", []) if parsed else []
    # ตรวจว่าทุก id มีจริงในคลัง
    _ensure_bank()
    valid_ids = {q["quiz_id"] for q in _BANK_ALL}
    ids = [i for i in ids if i in valid_ids][:n]
    return {
        "recommended_quiz_ids": ids,
        "reasoning": (parsed or {}).get("reasoning", ""),
        "raw": final_text,
    }


def _extract_json(text: str) -> dict | None:
    """ดึง object JSON ก้อนแรกจากข้อความ"""
    import re

    for m in re.finditer(r"\{.*\}", text, re.DOTALL):
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    return None


def _quiz_detail(quiz_id: str) -> dict:
    _ensure_bank()
    for q in _BANK_ALL:
        if q["quiz_id"] == quiz_id:
            return {
                "quiz_id": q["quiz_id"],
                "lesson_id": q["lesson_id"],
                "difficulty": q["difficulty"],
                "difficulty_num": difficulty_level(q["difficulty"]),
                "question": q["question"],
            }
    return {"quiz_id": quiz_id, "lesson_id": None, "difficulty": None}


def recommend_for_user(payload: dict, use_llm: bool = True, n: int = N_RECOMMEND) -> dict:
    """เลือกควิซให้ผู้เรียน 1 คน. คืน dict ผลลัพธ์ (มี method ระบุว่าใช้ LLM หรือ heuristic)"""
    method = "heuristic"
    reasoning = ""
    ids: list[str] = []

    if use_llm and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            res = _claude_select(payload, n=n)
            ids = res["recommended_quiz_ids"]
            reasoning = res["reasoning"]
            method = "claude-sonnet"
        except Exception as e:  # API ล้ม -> fallback
            print(f"[Phase2] Claude ล้มเหลว ({e}); ใช้ heuristic แทน user={payload['user_id']}")

    if len(ids) < n:  # ครบไหม ถ้าไม่ครบเติมด้วย heuristic
        for q in heuristic_select(payload, n=n):
            if q["quiz_id"] not in ids:
                ids.append(q["quiz_id"])
            if len(ids) >= n:
                break
        if method == "claude-sonnet" and len(ids) > len(res["recommended_quiz_ids"]):
            method = "claude-sonnet+heuristic_fill"

    quizzes = [_quiz_detail(i) for i in ids[:n]]
    return {
        "user_id": payload["user_id"],
        "display_name": payload.get("display_name"),
        "method": method,
        "target_difficulty_num": payload["target_difficulty_num"],
        "weak_lesson_ids": payload["weak_lesson_ids"],
        "reasoning": reasoning,
        "recommended_quizzes": quizzes,
    }


def run(payloads: dict[str, dict] | None = None, use_llm: bool = True,
        only_user_ids: list[str] | None = None) -> dict[str, dict]:
    """รัน Phase 2 -> คืน {user_id: recommendation}"""
    if payloads is None:
        path = OUTPUT_DIR / "user_progress_payload.json"
        with open(path, "r", encoding="utf-8") as f:
            payloads = json.load(f)

    targets = only_user_ids or list(payloads.keys())
    results: dict[str, dict] = {}
    for uid in targets:
        if uid in payloads:
            results[uid] = recommend_for_user(payloads[uid], use_llm=use_llm)

    out_path = OUTPUT_DIR / "recommendations.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[Phase2] แนะนำควิซ {len(results)} คน -> {out_path}")
    return results


if __name__ == "__main__":
    # โหมดทดสอบ: ใช้ heuristic (ไม่ต้องมี API key)
    res = run(use_llm=False, only_user_ids=[f"U-{i:05d}" for i in range(1, 6)])
    print(json.dumps(next(iter(res.values())), ensure_ascii=False, indent=2))
