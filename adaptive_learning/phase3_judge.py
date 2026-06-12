"""
phase3_judge.py  —  ขั้นที่ 3 (ใช้ AI ตัวอื่นตรวจงานของ Agent Claude)

หน้าที่:
1. เปรียบเทียบ User Progress กับ Output ควิซจาก Agent ว่า
     (ก) ระดับความยากตรงกับเป้าหมายผู้เรียนไหม
     (ข) มีบทเรียนที่ผู้เรียนเคยตอบผิด (จุดอ่อน) ปรากฏในควิซที่เสนอไหม
2. ให้ AI ตัวอื่น (ค่าเริ่มต้น: OpenAI GPT) ตัดสินอิสระว่าควิซแต่ละข้อ "แมตช์ดี" หรือไม่
3. เทียบคำตัดสินของ AI ผู้ตรวจ กับ ground-truth (กติกาตายตัวจาก Phase 1)
     -> สร้าง Confusion Matrix
4. แสดงกราฟ Accuracy (รายคน + รวม) และ heatmap ของ confusion matrix

Ground truth ของควิซ 1 ข้อ = "แมตช์ดี (1)" ก็ต่อเมื่อ
    ระดับความยากตรงเป้าหมาย  AND  อยู่ในบทเรียนที่เป็นจุดอ่อนของผู้เรียน
มิฉะนั้น = 0

ถ้าไม่มี OPENAI_API_KEY จะ fallback เป็นผู้ตรวจแบบกติกา (พิจารณาจากระดับความยากอย่างเดียว)
เพื่อให้ pipeline เดินครบและได้ confusion matrix ที่ไม่ trivial
"""

from __future__ import annotations

import json
import os
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import OUTPUT_DIR

JUDGE_MODEL = "gpt-4o-mini"   # AI ตัวอื่นที่ใช้ตรวจ (เปลี่ยนได้)

for _f in ("Tahoma", "TH Sarabun New", "Loma", "DejaVu Sans"):
    try:
        plt.rcParams["font.family"] = _f
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# ground truth จากกติกาตายตัว
# ---------------------------------------------------------------------------
def ground_truth_label(quiz: dict, payload: dict) -> int:
    """1 = แมตช์ดี (ระดับตรง AND อยู่ในบทเรียนจุดอ่อน), 0 = ไม่"""
    diff_ok = quiz.get("difficulty_num") == payload["target_difficulty_num"]
    weak_ok = quiz.get("lesson_id") in set(payload.get("weak_lesson_ids", []))
    return 1 if (diff_ok and weak_ok) else 0


# ---------------------------------------------------------------------------
# ผู้ตรวจ: OpenAI GPT (AI ตัวอื่น)
# ---------------------------------------------------------------------------
def _openai_judge(quiz: dict, payload: dict) -> int:
    from openai import OpenAI

    client = OpenAI()  # ใช้ OPENAI_API_KEY จาก env
    prompt = (
        "คุณคือผู้ตรวจสอบคุณภาพการเลือกแบบฝึกหัด. ประเมินว่าควิซข้อนี้ 'แมตช์ดี' "
        "กับผู้เรียนหรือไม่ โดยข้อจะแมตช์ดีก็ต่อเมื่อ "
        "(1) ระดับความยาก (difficulty_num) ตรงกับ target_difficulty_num ของผู้เรียน และ "
        "(2) บทเรียน (lesson_id) ของควิซ อยู่ในรายการจุดอ่อน weak_lesson_ids ของผู้เรียน.\n\n"
        f"ผู้เรียน: target_difficulty_num={payload['target_difficulty_num']}, "
        f"weak_lesson_ids={payload['weak_lesson_ids']}\n"
        f"ควิซ: lesson_id={quiz.get('lesson_id')}, difficulty_num={quiz.get('difficulty_num')}\n\n"
        'ตอบเป็น JSON เท่านั้น: {"match": 1} หรือ {"match": 0}'
    )
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    try:
        return int(json.loads(resp.choices[0].message.content).get("match", 0))
    except Exception:
        return 0


def _rule_judge(quiz: dict, payload: dict) -> int:
    """ผู้ตรวจสำรอง (ไม่มี API): ตัดสินจาก 'ระดับความยากตรง' อย่างเดียว
    -> เป็นมุมมองอิสระที่ต่างจาก ground truth ทำให้ confusion matrix มีความหมาย"""
    return 1 if quiz.get("difficulty_num") == payload["target_difficulty_num"] else 0


def judge_quiz(quiz: dict, payload: dict, use_llm: bool = True) -> int:
    if use_llm and os.environ.get("OPENAI_API_KEY"):
        try:
            return _openai_judge(quiz, payload)
        except Exception as e:
            print(f"[Phase3] OpenAI ล้มเหลว ({e}); ใช้ rule judge แทน")
    return _rule_judge(quiz, payload)


# ---------------------------------------------------------------------------
# ประเมินทั้งระบบ
# ---------------------------------------------------------------------------
def evaluate(payloads: dict[str, dict],
             recommendations: dict[str, dict],
             use_llm: bool = True) -> dict[str, Any]:
    """
    เดินทุกควิซที่เสนอ -> เก็บ ground truth, judge prediction,
    difficulty-match, weak-coverage  แล้วสรุป confusion matrix + accuracy
    """
    rows: list[dict] = []
    per_user_acc: dict[str, dict] = {}

    for uid, rec in recommendations.items():
        payload = payloads[uid]
        u_correct = 0
        for quiz in rec["recommended_quizzes"]:
            gt = ground_truth_label(quiz, payload)
            pred = judge_quiz(quiz, payload, use_llm=use_llm)
            diff_match = int(quiz.get("difficulty_num") == payload["target_difficulty_num"])
            weak_cov = int(quiz.get("lesson_id") in set(payload.get("weak_lesson_ids", [])))
            rows.append(
                {
                    "user_id": uid,
                    "quiz_id": quiz.get("quiz_id"),
                    "ground_truth": gt,
                    "judge_pred": pred,
                    "difficulty_match": diff_match,
                    "weak_coverage": weak_cov,
                }
            )
            if gt == pred:
                u_correct += 1
        n = len(rec["recommended_quizzes"]) or 1
        per_user_acc[uid] = {
            "accuracy": round(u_correct / n, 3),
            "n": n,
            "difficulty_match_rate": round(
                sum(int(q.get("difficulty_num") == payload["target_difficulty_num"])
                    for q in rec["recommended_quizzes"]) / n, 3),
            "weak_coverage_rate": round(
                sum(int(q.get("lesson_id") in set(payload.get("weak_lesson_ids", [])))
                    for q in rec["recommended_quizzes"]) / n, 3),
        }

    # Confusion matrix (ground_truth vs judge_pred) แบบ 2x2
    cm = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for r in rows:
        gt, pred = r["ground_truth"], r["judge_pred"]
        if gt == 1 and pred == 1:
            cm["TP"] += 1
        elif gt == 0 and pred == 1:
            cm["FP"] += 1
        elif gt == 1 and pred == 0:
            cm["FN"] += 1
        else:
            cm["TN"] += 1

    total = max(1, len(rows))
    accuracy = (cm["TP"] + cm["TN"]) / total
    precision = cm["TP"] / max(1, cm["TP"] + cm["FP"])
    recall = cm["TP"] / max(1, cm["TP"] + cm["FN"])
    f1 = 2 * precision * recall / max(1e-9, precision + recall)

    summary = {
        "n_quizzes_evaluated": len(rows),
        "confusion_matrix": cm,
        "accuracy": round(accuracy, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "overall_difficulty_match_rate": round(
            sum(r["difficulty_match"] for r in rows) / total, 3),
        "overall_weak_coverage_rate": round(
            sum(r["weak_coverage"] for r in rows) / total, 3),
        "per_user": per_user_acc,
        "rows": rows,
    }
    return summary


# ---------------------------------------------------------------------------
# กราฟ
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm: dict, save_dir=OUTPUT_DIR):
    mat = [[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(mat, cmap="Blues")
    labels = ["ไม่แมตช์ (0)", "แมตช์ (1)"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("คำตัดสินของ AI ผู้ตรวจ (judge)")
    ax.set_ylabel("ความจริง (ground truth)")
    ax.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(mat[i][j]), ha="center", va="center",
                    color="white" if mat[i][j] > max(1, max(max(mat))) / 2 else "black",
                    fontsize=14, fontweight="bold")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out = save_dir / "confusion_matrix.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_accuracy(summary: dict, save_dir=OUTPUT_DIR):
    per = summary["per_user"]
    users = list(per.keys())
    acc = [per[u]["accuracy"] for u in users]
    diff = [per[u]["difficulty_match_rate"] for u in users]
    weak = [per[u]["weak_coverage_rate"] for u in users]

    x = range(len(users))
    fig, ax = plt.subplots(figsize=(max(8, len(users) * 0.7), 4.5))
    w = 0.27
    ax.bar([i - w for i in x], acc, w, label="judge accuracy", color="#2471a3")
    ax.bar(list(x), diff, w, label="difficulty match", color="#27ae60")
    ax.bar([i + w for i in x], weak, w, label="weak coverage", color="#e67e22")
    ax.axhline(summary["accuracy"], color="#c0392b", linestyle="--",
               label=f"overall acc={summary['accuracy']}")
    ax.set_xticks(list(x))
    ax.set_xticklabels(users, rotation=60, ha="right", fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("สัดส่วน")
    ax.set_title("Accuracy ของ Agent (ตรวจโดย AI ผู้ตรวจ) รายผู้เรียน")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = save_dir / "accuracy.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def run(payloads: dict[str, dict] | None = None,
        recommendations: dict[str, dict] | None = None,
        use_llm: bool = True, make_plots: bool = True) -> dict:
    """รัน Phase 3 -> คืน summary + เขียนไฟล์ + วาดกราฟ"""
    if payloads is None:
        payloads = json.load(open(OUTPUT_DIR / "user_progress_payload.json", encoding="utf-8"))
    if recommendations is None:
        recommendations = json.load(open(OUTPUT_DIR / "recommendations.json", encoding="utf-8"))

    summary = evaluate(payloads, recommendations, use_llm=use_llm)

    out_path = OUTPUT_DIR / "evaluation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if make_plots:
        plot_confusion_matrix(summary["confusion_matrix"])
        plot_accuracy(summary)

    cm = summary["confusion_matrix"]
    print(f"[Phase3] ประเมิน {summary['n_quizzes_evaluated']} ข้อ | "
          f"acc={summary['accuracy']} P={summary['precision']} R={summary['recall']} F1={summary['f1']}")
    print(f"[Phase3] Confusion: TP={cm['TP']} FP={cm['FP']} FN={cm['FN']} TN={cm['TN']} -> {out_path}")
    return summary


if __name__ == "__main__":
    run(use_llm=False)
