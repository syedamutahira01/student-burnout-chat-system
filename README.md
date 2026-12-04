# 🧠 Student AI Mental Health & Burnout Chat Assistant (Pakistan Edition)

An AI-powered conversational interface (Chat Engine) designed for students in Pakistan. Students can chat naturally about academic stress, burnout, exam pressure, their future and career, family, relationships, grief, health, or emotional well-being. The system analyzes messages using an advanced NLP engine, provides supportive coping strategies, and automatically recommends nearby psychiatric hospitals and 24/7 tele-counseling helplines when high risk is detected.

---

## 🌟 Key Features

1. **Interactive Conversational Chat Engine (`st.chat_input` & `st.chat_message`):**
   * Real-time multi-turn chat experience designed for students.
   * Analyzes conversation messages on the fly to detect sentiment, risk level, and distress dimensions.

2. **Live Condition Assessment ("Your Condition" panel):**
   * After every message the app tells the student where they stand: 🟢 Doing Well → 💭 Something on Your Mind → 🟡 Mild Stress → 🟠 Early Burnout Signs → 🔴 Moderate Burnout → 🚨 Severe Burnout Risk (or 🆘 Crisis).
   * Shows a risk gauge, a per-dimension **stress profile** (academic overload, exhaustion & sleep, anxiety, isolation, motivation, family/financial pressure), a **risk trend** across the conversation, and personalised **next steps**.
   * The reading is based on the whole conversation (recent messages weigh more; one bad moment isn't averaged away).

3. **Hears every kind of problem, not just burnout (NEW):**
   * Detects 11 themes: the 6 original burnout dimensions plus **Career & Future Uncertainty, Relationships & Personal Issues, Grief & Loss, Health Worries** and **Other Personal Struggles** (English and Roman Urdu).
   * A real concern is **never shown as "Doing Well"**. It shows 💭 *Something on Your Mind* (or higher) and the reply consoles first: it acknowledges the good parts, validates the worry, gives one or two practical steps and asks one gentle follow-up question.
   * Non-burnout themes use *stress / distress* wording (Heavy Stress, Significant Distress) instead of *burnout* wording.
   * Replies are repetition-aware: if the same theme comes up again, the bot offers new advice and a deeper question instead of repeating itself.
   * **Safety concerns** (bullying, harassment, blackmail, threats) get a dedicated reply: it's not your fault, keep evidence, tell someone, report it, plus support options for the student's city.
   * **Optional AI companion mode:** set `ANTHROPIC_API_KEY` and replies are written by Claude (`llm_support.py`) for natural, caring answers to any problem. Without a key (or on any error) the built-in replies are used. Crisis and safety replies are always the fixed, built-in ones and never LLM-generated.

4. **Empathetic, Personalised AI Companion Responses:**
   * Replies name the student's condition and main stress theme, give targeted coping tips and ask one relevant follow-up question.
   * Understands negation ("not tired"), intensity ("extremely exhausted"), greetings/thanks, requests for tips, and common **Roman Urdu** phrases (e.g. "bohat thak gaya hun", "neend nahi aati").
   * **Crisis detection:** self-harm / suicide language switches to a calm safety response with emergency numbers and helplines first.

5. **Contextual Healthcare & Hospital Recommender:**
   * Mapped database of major psychiatric centers and teaching hospitals across Pakistani cities (the original 8 regions plus Hyderabad, Larkana, Nawabshah, Gujranwala, Sialkot, Sargodha, Bahawalpur, Rahim Yar Khan, Mardan, Abbottabad, Swat, Muzaffarabad, Gilgit, Skardu, Gwadar, Turbat, Khuzdar and more).
   * Automatically displays local healthcare contacts and 24/7 national helplines (**Umang Helpline: 0311-7786264**) inside the chat when risk is flagged.

6. **Official Assessment & Referral PDF Generator:**
   * Download a PDF with the assessed condition, stress profile, next steps, full transcript and nearby facilities at any point.

7. **Analytics & Advisor Dashboard:**
   * Includes a secondary administrative tab to view aggregated campus burnout metrics, risk over time and the most common distress dimensions (demo uses synthetic data).

---

## 📁 Project Structure

```text
student_burnout_chat_system_pk/
├── app.py                   # Streamlit Interactive Chat UI & Advisor Dashboard
├── nlp_engine.py            # Conversational AI Response Engine, NLP & Hospital Mappings
├── llm_support.py           # OPTIONAL Claude-powered replies (falls back to built-in replies)
├── test_engine.py           # Quick tests: python test_engine.py
├── report_generator.py      # PDF Chat Assessment & Referral Report Generator
├── data_manager.py          # Synthetic dataset generator for campus analytics
├── requirements.txt         # Dependencies
└── README.md                # Documentation
```

---

## 🚀 How to Run

1. **Install Dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

2. **Launch Application:**
   ```bash
   python -m streamlit run app.py
   ```

3. **(Optional) Turn on AI companion mode:**
   ```bash
   # Windows PowerShell
   $env:ANTHROPIC_API_KEY="your-key-here"
   # macOS / Linux
   export ANTHROPIC_API_KEY="your-key-here"
   ```
   or put `ANTHROPIC_API_KEY = "your-key-here"` in `.streamlit/secrets.toml`. The sidebar shows which mode is active.
   Never commit your key to GitHub.

4. **(Optional) Run the tests:** `python test_engine.py`

---

## ⚠️ Important Notes

* This is an **automated screening tool, not a medical diagnosis**. It reads the words a student uses; it cannot replace a counselor or psychiatrist.
* Please **verify the helpline numbers and hospital details** in `nlp_engine.py` before any real deployment, since they can change.
* Detection is still keyword-based, so unusual wording can be missed. Add phrases to the `taxonomy` in `nlp_engine.py` (including new categories), or use AI companion mode for more natural conversations.
* The FIA Cyber Crime helpline (1991) used in the safety reply should also be verified before deployment.
* Scoring thresholds (`MODERATE_THRESHOLD`, `HIGH_THRESHOLD`) and phrase lists live at the top of `nlp_engine.py` and are easy to tune.
