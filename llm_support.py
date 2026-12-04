"""
llm_support.py - OPTIONAL conversational layer.

If the ANTHROPIC_API_KEY environment variable is set (and `pip install anthropic`),
the chat replies are written by Claude, so ANY kind of problem gets a natural, caring
answer. If the key is missing, the package is missing, or anything fails, the app
silently falls back to the built-in rule-based replies in nlp_engine.py.

Safety design:
  * Crisis messages never reach this module (nlp_engine sends a fixed safety message).
  * The scoring / "Your Condition" panel is still computed by nlp_engine, not the LLM.
  * The LLM never lists hospitals or numbers; the app shows verified ones itself.
"""
import os

MODEL = os.getenv("SUPPORT_LLM_MODEL", "claude-sonnet-5-5")
MAX_HISTORY = 12

SYSTEM_PROMPT = """You are a warm, supportive companion for university students in Pakistan. \
You are not a therapist and you never diagnose.

How to reply:
- First reflect what the student actually said, in your own words, and validate it. \
Do not lecture.
- Treat ANY concern as valid: career or future uncertainty, family pressure, exams, \
loneliness, relationships, grief, health worries, anxiety, low mood, not only burnout.
- If they say some things are going well but one thing worries them, acknowledge both. \
Never brush the worry aside.
- Give at most ONE small, concrete suggestion, then ask ONE gentle follow-up question.
- Plain, kind language. Under 120 words. No headings, no bullet lists, no clinical terms.
- Roman Urdu or English: reply in the language the student used.
- Do NOT mention hospitals, phone numbers or helplines; the app shows those separately.
- If they seem persistently low or overwhelmed, gently suggest talking to a counselor \
or someone they trust.
- Never claim to be human. Never promise outcomes."""


def llm_available() -> bool:
    if not os.getenv("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
        return True
    except ImportError:
        return False


def _build_messages(history, user_text):
    """Anthropic needs: first message from 'user', roles alternating, text only."""
    msgs = []
    for m in history[-MAX_HISTORY:]:
        role, content = m.get("role"), (m.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n" + content
        else:
            msgs.append({"role": role, "content": content})
    while msgs and msgs[0]["role"] != "user":      # drop the bot's greeting
        msgs.pop(0)
    if msgs and msgs[-1]["role"] == "user":        # avoid two user turns in a row
        msgs[-1]["content"] += "\n" + user_text
    else:
        msgs.append({"role": "user", "content": user_text})
    return msgs


def llm_reply(history, user_text, analysis, condition):
    """Return the reply text, or None if the LLM is unavailable / fails."""
    if not llm_available():
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(timeout=20.0, max_retries=1)
        hint = (f"\n\n[Private screening notes, do not repeat them: themes="
                f"{', '.join(analysis.get('detected_categories') or []) or 'none detected'}; "
                f"overall level={condition.get('label')}]")
        resp = client.messages.create(
            model=MODEL,
            max_tokens=350,
            system=SYSTEM_PROMPT + hint,
            messages=_build_messages(history, user_text),
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        return text or None
    except Exception:
        return None
