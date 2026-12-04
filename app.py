import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from nlp_engine import AdvancedBurnoutAnalyzer
from report_generator import generate_pdf_report
from data_manager import generate_longitudinal_dataset
from llm_support import llm_available

# Optional: pick up the API key from Streamlit secrets (.streamlit/secrets.toml) if present
try:
    if "ANTHROPIC_API_KEY" in st.secrets:
        os.environ.setdefault("ANTHROPIC_API_KEY", st.secrets["ANTHROPIC_API_KEY"])
except Exception:
    pass

st.set_page_config(
    page_title="Student Mental Health AI Chat Assistant",
    layout="wide",
    page_icon="💬"
)

RISK_COLORS = {'High Risk': '#e11d48', 'Moderate Risk': '#d97706', 'Low Risk': '#10b981'}

st.markdown("""
<style>
.cond-card {border-left: 6px solid var(--c); padding: 14px 16px; border-radius: 10px;
            background: color-mix(in srgb, var(--c) 10%, transparent); margin-bottom: 8px;}
.cond-card .lbl {font-size: 1.25rem; font-weight: 700; margin: 0;}
.cond-card .sub {font-size: 0.9rem; opacity: 0.85; margin: 4px 0 0 0;}
.cond-chip {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.8rem;
            font-weight: 600; border: 1px solid var(--c); color: var(--c); margin-top: 6px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_analyzer():
    return AdvancedBurnoutAnalyzer()


analyzer = get_analyzer()

# -------------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------------
st.sidebar.title("👤 Student Profile & Settings")
student_name = st.sidebar.text_input("Your Name", "Ali Ahmed")
student_id = st.sidebar.text_input("Student ID", "STU-9821")
city = st.sidebar.selectbox(
    "Select Your City / Region:",
    list(analyzer.pakistan_hospitals.keys())
)
course = st.sidebar.text_input("Degree / Course", "BS Computer Science")

st.sidebar.divider()
if llm_available():
    st.sidebar.caption("🤖 Replies: AI companion mode (Claude), with built-in safety checks")
else:
    st.sidebar.caption("💬 Replies: built-in supportive mode. Set ANTHROPIC_API_KEY for AI companion mode.")
app_mode = st.sidebar.radio("Switch View Mode:", ["💬 AI Chat Assistant", "📊 Advisor Analytics Dashboard"])


def greeting():
    return [{"role": "assistant",
             "content": f"Hello {student_name}! I am your AI mental health companion. "
                        "Tell me how you're feeling about your studies and life, and I'll tell you "
                        "where you stand (your stress / burnout level) and what could help."}]


def queue_prompt(text):
    st.session_state.pending_prompt = text


def support_block(hospitals, msg_city, level, crisis, safety=False):
    """Hospitals + helplines shown under a bot reply when support is warranted."""
    if crisis:
        st.error("🆘 **If you might act on thoughts of harming yourself, call emergency services "
                 "(Edhi 115 / Rescue 1122) or Umang Pakistan (0311-7786264) right now.**")
    elif safety:
        st.warning("🛡️ **Your safety matters. Please tell someone you trust and report this to your university "
                   "or the authorities. You do not have to deal with it alone.**")
    elif level == "High Risk":
        st.error("🚨 **High stress level detected. Please consider speaking to a professional soon.**")
    with st.expander(f"🏥 Support options in {msg_city}", expanded=(level == "High Risk" or crisis or safety)):
        for h in hospitals:
            st.markdown(f"📍 {h}")
        st.success("📞 **24/7 Free Helplines:** Umang Pakistan (0311-7786264) | "
                   "Taskeen (0316-8275336) | Rozan (0800-22444)")


def condition_chip(cond):
    return (f'<span class="cond-chip" style="--c:{cond["color"]}">'
            f'{cond["emoji"]} {cond["label"]} · {cond["score"]}/100</span>')


def render_condition_panel(cond, analyses):
    st.subheader("🩺 Your Condition")
    if cond["no_data"]:
        st.info("Start chatting and I'll give you a live reading of your stress and burnout level here.")
        return

    st.markdown(
        f'<div class="cond-card" style="--c:{cond["color"]}">'
        f'<p class="lbl">{cond["emoji"]} {cond["label"]}</p>'
        f'<p class="sub">{cond["meaning"]}</p></div>',
        unsafe_allow_html=True)
    if cond["trend_text"]:
        st.caption(f"📈 {cond['trend_text']}")

    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=cond["score"],
        number={"suffix": "/100"},
        title={"text": "Stress & Burnout Score"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": cond["color"]},
               "steps": [{"range": [0, 30], "color": "#d1fae5"},
                         {"range": [30, 54], "color": "#fef3c7"},
                         {"range": [54, 100], "color": "#ffe4e6"}]}))
    fig.update_layout(height=210, margin=dict(l=20, r=20, t=50, b=10))
    st.plotly_chart(fig, key="gauge")

    if cond["profile"]:
        st.markdown("**Stress profile**")
        for dim, val in cond["profile"].items():
            st.progress(int(val), text=f"{dim}: {int(val)}%")

    infos = [a for a in analyses if a.get("informative")]
    if len(infos) >= 2:
        st.markdown("**Risk trend across your messages**")
        trend_df = pd.DataFrame({"Message #": range(1, len(infos) + 1),
                                 "Risk score": [a["risk_score"] for a in infos]})
        tf = px.line(trend_df, x="Message #", y="Risk score", markers=True, range_y=[0, 100])
        tf.update_traces(line_color=cond["color"])
        tf.update_layout(height=190, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(tf, key="trend")

    if cond["steps"]:
        st.markdown("**Suggested next steps**")
        for step in cond["steps"]:
            st.markdown(f"- {step}")

    st.caption("⚠️ This is an automated screening based on the words you use. It is not a medical diagnosis.")


# -------------------------------------------------------------------
# VIEW 1: CHAT
# -------------------------------------------------------------------
if app_mode == "💬 AI Chat Assistant":
    st.title("💬 Student Mental Health & Burnout Chat Assistant")
    st.caption("Talk about anything on your mind: studies, future and career, family, friends, health or how you're feeling. "
               "English or Roman Urdu both work.")

    if "messages" not in st.session_state:
        st.session_state.messages = greeting()

    def user_analyses():
        return [m["analysis"] for m in st.session_state.messages if m["role"] == "user" and "analysis" in m]

    if st.sidebar.button("🔄 Start New Conversation"):
        st.session_state.messages = greeting()
        st.session_state.pop("pending_prompt", None)
        st.rerun()

    # Handle new input FIRST so the condition panel below always reflects the latest message
    typed = st.chat_input("Type your message here... (e.g. \"I'm exhausted and exams are killing me\")")
    prompt = typed or st.session_state.pop("pending_prompt", None)
    if prompt:
        with st.spinner("Thinking..."):
            res = analyzer.generate_chat_response(
                prompt, city, user_analyses(),
                history=[{"role": m["role"], "content": m["content"]} for m in st.session_state.messages])
        st.session_state.messages.append({"role": "user", "content": prompt, "analysis": res["analysis"]})
        st.session_state.messages.append({
            "role": "assistant", "content": res["bot_reply"], "condition": res["condition"],
            "hospitals": res["hospitals"] if res["show_support"] else None, "city": city,
            "safety": res["analysis"]["safety_concern"],
        })

    analyses = user_analyses()
    condition = analyzer.assess_session(analyses)

    chat_col, panel_col = st.columns([3, 2], gap="large")

    with chat_col:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                cond = msg.get("condition")
                if cond and not cond["no_data"]:
                    st.markdown(condition_chip(cond), unsafe_allow_html=True)
                if msg.get("hospitals"):
                    support_block(msg["hospitals"], msg["city"], cond["risk_level"], cond["crisis"],
                                  msg.get("safety", False))

        if len(st.session_state.messages) == 1:
            st.caption("Not sure where to start? Tap one:")
            starters = [
                "I'm stressed about my exams",
                "I can't sleep and feel exhausted",
                "I'm confused about my future",
                "Everything is going well!",
            ]
            for col, text in zip(st.columns(len(starters)), starters):
                col.button(text, on_click=queue_prompt, args=(text,), key=f"starter_{text}")

    with panel_col:
        render_condition_panel(condition, analyses)

    st.divider()
    peak = max([a["risk_score"] for a in analyses], default=0.0)
    pdf_bytes = generate_pdf_report(
        student_name, student_id, city, course,
        st.session_state.messages,
        condition["risk_level"] if not condition["no_data"] else "Low Risk",
        peak, analyzer.get_nearby_hospitals(city), condition
    )
    st.download_button(
        label="📄 Download Full Chat Session Assessment PDF Report",
        data=pdf_bytes,
        file_name=f"chat_assessment_{student_id}.pdf",
        mime="application/pdf"
    )

# -------------------------------------------------------------------
# VIEW 2: ADVISOR DASHBOARD
# -------------------------------------------------------------------
else:
    st.title("📊 Campus Advisor & Analytics Dashboard")
    st.caption("Demo data: synthetic journal entries analysed with the same engine as the chat.")
    if 'df_data' not in st.session_state:
        st.session_state.df_data = generate_longitudinal_dataset()

    df_analyzed = analyzer.process_dataframe(st.session_state.df_data)

    total = len(df_analyzed)
    high_risk = int((df_analyzed['risk_level'] == 'High Risk').sum())
    mod_risk = int((df_analyzed['risk_level'] == 'Moderate Risk').sum())
    low_risk = int((df_analyzed['risk_level'] == 'Low Risk').sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Analyzed Entries", total)
    m2.metric("🚨 High Risk Interventions", high_risk)
    m3.metric("⚠️ Moderate Risk Alerts", mod_risk)
    m4.metric("✅ Healthy / Stable", low_risk)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        fig_pie = px.pie(df_analyzed, names='risk_level', color='risk_level',
                         color_discrete_map=RISK_COLORS, hole=0.4, title="Overall Campus Risk Distribution")
        st.plotly_chart(fig_pie)
    with col2:
        fig_scatter = px.scatter(df_analyzed, x='sentiment_score', y='risk_score', color='risk_level',
                                 color_discrete_map=RISK_COLORS, title="Burnout Score vs Sentiment Index")
        st.plotly_chart(fig_scatter)

    col3, col4 = st.columns(2)
    with col3:
        daily = (df_analyzed.assign(day=df_analyzed['timestamp'].dt.date)
                 .groupby('day', as_index=False)['risk_score'].mean())
        st.plotly_chart(px.line(daily, x='day', y='risk_score', markers=True,
                                title="Average Risk Score Over Time"))
    with col4:
        dims = (df_analyzed['distress_dimensions'].str.split(', ').explode().replace('', pd.NA).dropna()
                .value_counts().rename_axis('Dimension').reset_index(name='Entries'))
        if not dims.empty:
            st.plotly_chart(px.bar(dims, x='Entries', y='Dimension', orientation='h',
                                   title="Most Common Distress Dimensions"))

    st.dataframe(df_analyzed[['timestamp', 'student_id', 'city', 'course', 'journal_entry',
                              'condition', 'risk_level', 'risk_score']])
