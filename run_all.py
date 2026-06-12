"""
run_all.py — รัน pipeline ทั้ง 3 ขั้นต่อกัน

ตัวอย่างใช้งาน:
    python run_all.py                 # รันทุกคน, ใช้ LLM ถ้ามี API key (ไม่มีก็ fallback)
    python run_all.py --no-llm        # บังคับโหมด heuristic/rule (ไม่เรียก API)
    python run_all.py --users U-00002 U-00003 U-00004   # เจาะจงผู้เรียน
    python run_all.py --limit 8       # เอาแค่ N คนแรก (ประหยัดโควต้า/เวลา)

ต้องตั้ง env ก่อนถ้าจะใช้ของจริง:
    export ANTHROPIC_API_KEY=...      # สำหรับ Agent Claude Sonnet (Phase 2)
    export OPENAI_API_KEY=...         # สำหรับ AI ผู้ตรวจ (Phase 3)
"""

from __future__ import annotations

import argparse

from adaptive_learning import phase1_analytics, phase2_claude_agent, phase3_judge


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="ไม่เรียก API (โหมดสาธิต)")
    ap.add_argument("--users", nargs="*", help="ระบุ user_id เจาะจง")
    ap.add_argument("--limit", type=int, default=None, help="จำกัดจำนวนผู้เรียน")
    args = ap.parse_args()

    use_llm = not args.no_llm

    # ---- Phase 1: วิเคราะห์ + สร้าง payload + กราฟ 2 แกน ----
    payloads = phase1_analytics.run(make_plots=True, plot_user_ids=args.users)

    # เลือกกลุ่มผู้เรียนที่จะส่งเข้า Agent
    targets = args.users or list(payloads.keys())
    if args.limit:
        targets = targets[: args.limit]

    # ---- Phase 2: Agent Claude Sonnet เลือกควิซ 3 ข้อ/คน ----
    recs = phase2_claude_agent.run(payloads=payloads, use_llm=use_llm, only_user_ids=targets)

    # ---- Phase 3: AI ตัวอื่นตรวจ + confusion matrix + กราฟ accuracy ----
    sub_payloads = {u: payloads[u] for u in recs}
    phase3_judge.run(payloads=sub_payloads, recommendations=recs, use_llm=use_llm, make_plots=True)

    print("\nเสร็จสิ้น! ผลลัพธ์อยู่ในโฟลเดอร์ outputs/ :")
    print("  - user_progress_payload.json   (Phase1: User Progress รายคน)")
    print("  - progress_<user>.png          (Phase1: กราฟ 2 แกน)")
    print("  - recommendations.json         (Phase2: ควิซ 3 ข้อจาก Agent Claude)")
    print("  - evaluation.json              (Phase3: confusion matrix + เมตริก)")
    print("  - confusion_matrix.png         (Phase3)")
    print("  - accuracy.png                 (Phase3)")


if __name__ == "__main__":
    main()
