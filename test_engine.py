"""Quick checks. Run:  python test_engine.py"""
import os
import sys
import types

from nlp_engine import AdvancedBurnoutAnalyzer

os.environ.pop("ANTHROPIC_API_KEY", None)
A = AdvancedBurnoutAnalyzer()


def run(text, prev=None):
    return A.generate_chat_response(text, "Karachi", prev or [])


def test_career_worry_is_not_doing_well():
    r = run("studies, sleep and mood all gone perfect, just that i don't know what to do after my final semester")
    assert r["condition"]["label"] != "Doing Well"
    assert "Career & Future Uncertainty" in r["analysis"]["detected_categories"]
    assert "future" in r["bot_reply"].lower() or "graduation" in r["bot_reply"].lower()


def test_other_problems_are_heard():
    cases = {
        "my grandfather passed away last week": "Grief & Loss",
        "my parents always compare me with my cousins": "Family & Financial Pressure",
        "i had a breakup and feel so alone": "Relationships & Personal Issues",
        "i have been sick for weeks and worried about my health": "Health Worries",
        "i am going through a hard time lately": "Other Personal Struggles",
        "mujhe samajh nahi aa raha future mein kya karun": "Career & Future Uncertainty",
    }
    for text, cat in cases.items():
        r = run(text)
        assert cat in r["analysis"]["detected_categories"], (text, r["analysis"]["detected_categories"])
        assert r["condition"]["label"] != "Doing Well", text


def test_life_concerns_do_not_say_burnout():
    r = run("my grandfather passed away last week and i can't focus on anything")
    assert "Burnout" not in r["condition"]["label"]


def test_safety_concern_reply():
    r = run("someone is blackmailing me with my photos")
    assert r["analysis"]["safety_concern"] and r["show_support"]
    assert "not your fault" in r["bot_reply"]


def test_crisis_unchanged():
    r = run("i want to die")
    assert r["condition"]["crisis"] and "Umang" in r["bot_reply"] and r["show_support"]
    assert r["engine"] == "rules"


def test_burnout_regression():
    r = run("i am extremely exhausted, cant sleep and exams are killing me")
    assert r["condition"]["risk_level"] == "High Risk"


def test_genuinely_well_stays_well():
    r = run("everything is going well, i feel great and confident!")
    assert r["condition"]["label"] == "Doing Well"
    assert "a lot to carry" not in r["bot_reply"]


def test_no_repetition_on_second_turn():
    r1 = run("i am confused about my future")
    r2 = run("i still don't know what to do after graduation", [r1["analysis"]])
    assert r1["bot_reply"] != r2["bot_reply"]
    assert r2["bot_reply"].split("\n\n")[-1] != r1["bot_reply"].split("\n\n")[-1]


def test_llm_fallback_and_message_building():
    import llm_support
    assert llm_support.llm_available() is False
    msgs = llm_support._build_messages(
        [{"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "hi"},
         {"role": "assistant", "content": "Tell me more"}], "i feel lost")
    assert msgs[0]["role"] == "user" and msgs[-1] == {"role": "user", "content": "i feel lost"}
    assert all(a["role"] != b["role"] for a, b in zip(msgs, msgs[1:]))


def test_llm_path_with_fake_client_and_crisis_bypass():
    fake = types.ModuleType("anthropic")

    class _Block:
        type = "text"
        text = "That sounds hard. What feels most uncertain right now?"

    class _Client:
        def __init__(self, **kw): pass
        class messages:
            @staticmethod
            def create(**kw):
                assert "claude" in kw["model"] and kw["messages"][0]["role"] == "user"
                return types.SimpleNamespace(content=[_Block()])

    fake.Anthropic = _Client
    sys.modules["anthropic"] = fake
    os.environ["ANTHROPIC_API_KEY"] = "test"
    try:
        r = A.generate_chat_response("i am confused about my future", "Karachi", [],
                                     history=[{"role": "assistant", "content": "Hello"}])
        assert r["engine"] == "llm" and r["bot_reply"].startswith("That sounds hard")
        assert "Where you stand right now" in r["bot_reply"]
        c = A.generate_chat_response("i want to die", "Karachi", [], history=[])
        assert c["engine"] == "rules" and "Umang" in c["bot_reply"]          # never LLM
        s = A.generate_chat_response("someone is blackmailing me", "Karachi", [], history=[])
        assert s["engine"] == "rules"                                         # fixed safety reply
    finally:
        os.environ.pop("ANTHROPIC_API_KEY", None)
        sys.modules.pop("anthropic", None)


def test_dashboard_dataframe():
    from data_manager import generate_longitudinal_dataset
    df = A.process_dataframe(generate_longitudinal_dataset())
    assert {"risk_level", "condition", "distress_dimensions"} <= set(df.columns)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except Exception as e:
                fails += 1; print("FAIL", name, "->", repr(e))
    sys.exit(1 if fails else 0)
