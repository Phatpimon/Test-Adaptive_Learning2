# 🎓 Adaptive Learning — Agent Claude Sonnet

ระบบ **ติดตามความก้าวหน้าผู้เรียน → แนะนำควิซเฉพาะบุคคล → ตรวจสอบด้วย AI อีกตัว**
ออกแบบให้ **ทำง่าย ทำไว** รันได้ทั้งบน **Google Colab** และ **GitHub Codespaces**

---

## ภาพรวม 3 ขั้นตอน

```
                ┌──────────────────────────────────────────────┐
 3 ไฟล์ JSON ──▶│ Phase 1  (คำนวณทั่วไป ไม่ใช้ LLM)            │
 mock_user      │  • กราฟ 2 แกน: accuracy รายบทเรียน + ตอบผิด │──▶ User Progress
 mock_quiz_log  │  • หาจุดอ่อน (ผิดซ้ำ) + สรุประดับผู้เรียน    │     payload (รายคน)
 mock_progress  └──────────────────────────────────────────────┘
                                     │
                                     ▼
                ┌──────────────────────────────────────────────┐
 quiz_generated │ Phase 2  Agent Claude Sonnet (claude-sonnet-4-6)
 (คลังข้อสอบ) ─▶│  • อ่าน User Progress, วิเคราะห์ระดับ/จุดอ่อน │──▶ ควิซ 3 ข้อ
                │  • ใช้ tool ค้นคลัง แล้วเลือกข้อที่แมตช์       │     /คน
                └──────────────────────────────────────────────┘
                                     │
                                     ▼
                ┌──────────────────────────────────────────────┐
                │ Phase 3  AI ตัวอื่น (OpenAI gpt-4o-mini) ตรวจ │──▶ Confusion Matrix
                │  • ระดับความยากตรงเป้าหมายไหม                 │     + กราฟ Accuracy
                │  • จุดอ่อนที่เคยผิดปรากฏในควิซไหม             │
                └──────────────────────────────────────────────┘
```

| ขั้น | ไฟล์ | ใช้ LLM | ผลลัพธ์ |
|---|---|---|---|
| 1 | `adaptive_learning/phase1_analytics.py` | ❌ | `user_progress_payload.json`, `progress_<user>.png` |
| 2 | `adaptive_learning/phase2_claude_agent.py` | ✅ Claude Sonnet | `recommendations.json` |
| 3 | `adaptive_learning/phase3_judge.py` | ✅ OpenAI | `evaluation.json`, `confusion_matrix.png`, `accuracy.png` |

---

## วิธีรัน

### ทางที่ 1 — Google Colab (ง่ายสุด)
เปิด `Adaptive_Learning_Agent_Colab.ipynb` บน Colab แล้วกด Run ทีละเซลล์
มีฟอนต์ไทย + ใส่ API key + แสดงกราฟในตัว

### ทางที่ 2 — เครื่อง / GitHub Codespaces
```bash
pip install -r requirements.txt

# (ทางเลือก) ใส่คีย์เพื่อใช้ของจริง
cp .env.example .env        # แล้วแก้ค่าในไฟล์
export ANTHROPIC_API_KEY=sk-ant-...   # Phase 2
export OPENAI_API_KEY=sk-...          # Phase 3

# รันทั้ง pipeline
python run_all.py                 # ทุกคน (ใช้ LLM ถ้ามีคีย์)
python run_all.py --no-llm        # โหมดสาธิต ไม่เรียก API
python run_all.py --limit 8       # เอา 8 คนแรก (ประหยัดโควต้า)
python run_all.py --users U-00002 U-00003
```

> **ไม่มี API key ก็รันได้** — Phase 2 จะใช้ตัวเลือกแบบ heuristic, Phase 3 ใช้ผู้ตรวจแบบกติกา
> เพื่อให้เห็น pipeline ครบและได้ Confusion Matrix ที่มีความหมาย

---

## รายละเอียดเชิงเทคนิค

### การจัดการชื่อระดับความยากที่ไม่ตรงกัน (สำคัญ)
ข้อมูล 3 แหล่งใช้คำเรียกระดับต่างกัน — `common.py` map ให้เป็นตัวเลข `0/1/2`:

| ตัวเลข | quiz_log / user_progress | quiz_generated (คลัง) |
|---|---|---|
| 0 (ง่าย) | `basic` | `beginner` |
| 1 (กลาง) | `intermediate` | `intermediate` |
| 2 (ยาก) | `advanced` | `advance` |

### Phase 1 — เกณฑ์จุดอ่อน
บทเรียนเป็น "จุดอ่อน" เมื่อ **ตอบผิด ≥ 2 ครั้ง** หรือ **accuracy < 0.5**
ระดับผู้เรียน (level) ถ่วงน้ำหนักตามจำนวนข้อจาก `user_progress`
`target_difficulty` = ดันขึ้น 1 ระดับถ้าผู้เรียนแม่นแล้ว (acc ≥ 0.8) ไม่งั้นคงระดับเดิม

### Phase 2 — Agent Claude Sonnet (tool use)
Agent มีเครื่องมือ `search_quizzes(lesson_id, chapter_id, difficulty_num)`
เดิน agentic loop ค้นข้อสอบจริงจากคลัง แล้วตอบ JSON รายการ `quiz_id` 3 ข้อ
(ระบบตรวจว่า `quiz_id` มีจริง และเติมด้วย heuristic ถ้า Agent เลือกไม่ครบ)

### Phase 3 — Confusion Matrix
- **Ground truth** ของควิซ 1 ข้อ = `1` (แมตช์ดี) เมื่อ **ระดับตรงเป้าหมาย AND อยู่ในบทเรียนจุดอ่อน**
- **Judge** = AI ตัวอื่นตัดสินอิสระว่าควิซแมตช์ไหม
- เทียบ judge กับ ground truth → `TP/FP/FN/TN`, `accuracy`, `precision`, `recall`, `f1`
- กราฟ `accuracy.png` แสดงรายคน: judge accuracy, difficulty match rate, weak coverage rate

---

## โครงสร้างไฟล์
```
.
├── Adaptive_Learning_Agent_Colab.ipynb   # โน้ตบุ๊ก Colab (เริ่มที่นี่)
├── run_all.py                            # รัน 3 ขั้นต่อกัน
├── requirements.txt
├── .env.example
├── data/                                 # ข้อมูล mock 4 ไฟล์
└── adaptive_learning/
    ├── common.py                         # โหลดข้อมูล + map ระดับความยาก
    ├── phase1_analytics.py               # Phase 1
    ├── phase2_claude_agent.py            # Phase 2 (Claude Sonnet)
    └── phase3_judge.py                   # Phase 3 (OpenAI judge)
```

---

## หมายเหตุ
- โมเดล Agent: `claude-sonnet-4-6` (ตามโจทย์ "Claude Sonnet") — แก้ที่ `phase2_claude_agent.py:MODEL`
- โมเดลผู้ตรวจ: `gpt-4o-mini` — แก้ที่ `phase3_judge.py:JUDGE_MODEL`
- เปลี่ยนผู้ตรวจเป็น Gemini/อื่นได้ โดยแก้ฟังก์ชัน `_openai_judge`
