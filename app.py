"""Mindful — an emotion-aware, privacy-conscious wellness-support prototype."""
from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import streamlit as st

from src.emotion_engine import EmotionAnalyzer
from src.llm_engine import LLMConfig, generate_reply
from src.mood_store import mood_entries_to_csv
from src.response_engine import build_supportive_response
from src.safety import build_crisis_response, detect_safety_concern

st.set_page_config(
    page_title="Mindful | AI Wellness Companion",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {
  --ink: #1e332b;
  --muted: #718078;
  --line: #e3ebe4;
  --green: #3f7258;
  --green-dark: #28523d;
  --mint: #eaf3ec;
  --cream: #fbfaf6;
  --lavender: #f2eff8;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
  background:
    radial-gradient(ellipse at 87% 3%, rgba(229,239,230,.72), transparent 30%),
    linear-gradient(180deg, #fbfcfa 0%, #f7faf7 58%, #fbfaf7 100%);
  color: var(--ink);
}
.block-container { max-width: 1370px; padding: 1.4rem 2.4rem 3.2rem; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #f1f6f1 0%, #f8f8f3 100%);
  border-right: 1px solid #e2eae2;
}
[data-testid="stSidebar"] > div:first-child { padding: 1.45rem 1rem 1.4rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #65766c; }
[data-testid="stSidebar"] .stRadio > div { gap: .35rem; }
[data-testid="stSidebar"] .stRadio label {
  padding: .55rem .68rem; border-radius: 12px; transition: all .15s ease;
}
[data-testid="stSidebar"] .stRadio label:hover { background: #e5eee6; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] { display: none; }
.brand-lockup { display:flex; align-items:center; gap: .7rem; margin: .2rem 0 .35rem; }
.brand-mark {
  width: 43px; height:43px; display:flex; align-items:center; justify-content:center;
  border-radius: 15px; background: linear-gradient(145deg,#dceee0,#edf5ec);
  border: 1px solid #d6e5d8; font-size: 1.45rem;
}
.brand-name { color: var(--ink); font: 800 1.45rem 'Manrope',sans-serif; letter-spacing:-.045em; }
.brand-caption { color:#7b8980; font-size:.82rem; line-height:1.45; margin:.25rem 0 1.35rem; }
.sidebar-note {
  background: rgba(255,255,255,.68); border:1px solid #e3ebe3; border-radius:14px;
  padding:.85rem .9rem; color:#617268; font-size:.8rem; line-height:1.55;
}
.sidebar-note strong { color:#314b3b; display:block; margin-bottom:.25rem; }
.sidebar-foot { color:#89948c; font-size:.75rem; line-height:1.55; margin-top:1rem; }
.topline { display:flex; justify-content:space-between; align-items:center; gap:1rem; margin:.15rem 0 1.05rem; }
.eyebrow { color:#78877d; font-size:.72rem; font-weight:700; letter-spacing:.15em; text-transform:uppercase; }
.status-pill { border:1px solid #dce9de; border-radius:999px; padding:.35rem .65rem; color:#477259; background:#f1f7f1; font-size:.73rem; font-weight:600; white-space:nowrap; }
.hero {
  position:relative; overflow:hidden; border:1px solid #e0e9df; border-radius:24px;
  padding:1.55rem 1.75rem; margin-bottom:1.05rem;
  background: linear-gradient(116deg, rgba(234,244,235,.97) 0%, rgba(247,247,239,.98) 54%, rgba(244,240,249,.92) 100%);
  box-shadow: 0 8px 26px rgba(40,75,52,.045);
}
.hero:after { content:'✳'; position:absolute; right:2.1rem; top:.2rem; font-size:6rem; color:rgba(82,126,91,.09); transform:rotate(12deg); }
.hero h1 { font:800 clamp(1.8rem,3vw,2.45rem) 'Manrope',sans-serif; letter-spacing:-.055em; color:var(--ink); margin:0 0 .42rem; line-height:1.12; }
.hero p { color:#63756a; margin:0; max-width:760px; font-size:.99rem; line-height:1.6; }
.hero-meta { display:flex; flex-wrap:wrap; gap:.5rem; margin-top:1rem; }
.hero-tag { border:1px solid rgba(94,130,100,.18); background:rgba(255,255,255,.57); border-radius:999px; padding:.3rem .65rem; color:#587361; font-size:.72rem; font-weight:600; }
.section-kicker { color:#829087; font-size:.72rem; text-transform:uppercase; letter-spacing:.13em; font-weight:700; margin:.3rem 0 .45rem; }
.welcome-card {
  border:1px solid #e4ebe4; border-radius:22px; padding:1.3rem 1.4rem;
  background:rgba(255,255,255,.82); box-shadow:0 8px 24px rgba(40,75,52,.035); margin:.4rem 0 1.05rem;
}
.welcome-title { color:#264434; font:700 1.23rem 'Manrope',sans-serif; margin-bottom:.35rem; }
.welcome-copy { color:#738177; font-size:.9rem; line-height:1.55; }
.prompt-label { color:#738177; font-size:.78rem; font-weight:600; margin:.95rem 0 .45rem; }
.stButton button {
  border-radius:12px; border:1px solid #dfe9df; background:#fff; color:#365742;
  font-weight:600; transition:all .16s ease; min-height:2.6rem;
}
.stButton button:hover { border-color:#8eae94; color:#234b34; background:#f3f8f3; }
.stButton button[kind="primary"] { background:#3f7258; border-color:#3f7258; color:#fff; }
.stButton button[kind="primary"]:hover { background:#315f47; border-color:#315f47; color:#fff; }
[data-testid="stChatMessage"] {
  border:1px solid #e6ece6; border-radius:18px; padding:.9rem 1rem;
  background:rgba(255,255,255,.88); box-shadow:0 4px 15px rgba(37,66,47,.035);
  margin:.65rem 0;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { line-height:1.65; color:#2c4035; }
[data-testid="stChatMessage"] [data-testid="stChatMessageAvatar"] { border-radius:13px; }
[data-testid="stChatInput"] { border-radius:17px; border:1px solid #d5e1d6; background:#fff; box-shadow:0 8px 24px rgba(40,75,52,.06); }
[data-testid="stChatInput"] textarea { font-family:'DM Sans',sans-serif; }
[data-testid="stChatInput"]:focus-within { border-color:#79a083; box-shadow:0 0 0 3px rgba(95,145,105,.12); }
[data-testid="stExpander"] { border:1px solid #e5ece5; border-radius:13px; background:rgba(255,255,255,.65); }
[data-testid="stMetric"] { border:1px solid #e3ebe4; background:rgba(255,255,255,.78); padding:.85rem 1rem; border-radius:16px; }
[data-testid="stMetricLabel"] { color:#748278; }
[data-testid="stMetricValue"] { color:#284936; font-family:'Manrope',sans-serif; }
[data-testid="stForm"] { border:1px solid #e2ebe2; border-radius:18px; padding:1rem 1.1rem; background:rgba(255,255,255,.78); }
.soft-callout { background:#f1f6f1; border:1px solid #e1ebe1; border-left:4px solid #6d9676; padding:.78rem .95rem; border-radius:11px; color:#50685a; font-size:.86rem; line-height:1.55; margin:.55rem 0 1.1rem; }
.small-muted { color:#849087; font-size:.78rem; line-height:1.5; }
div[data-testid="stAlert"] { border-radius:14px; }
hr { border-color:#e5ece5; }
footer { visibility:hidden; }
#MainMenu { visibility:hidden; }
@media (max-width: 800px) {
  .block-container { padding:1rem 1rem 2.5rem; }
  .hero { padding:1.2rem; }
  .hero:after { right:.6rem; font-size:4rem; }
  .topline { align-items:flex-start; flex-direction:column; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_analyzer() -> EmotionAnalyzer:
    return EmotionAnalyzer()


def _setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def get_llm_config() -> LLMConfig:
    return LLMConfig(
        api_key=_setting("MINDFUL_LLM_API_KEY"),
        base_url=_setting("MINDFUL_LLM_BASE_URL"),
        model=_setting("MINDFUL_LLM_MODEL"),
    )


def initialise_state() -> None:
    defaults = {
        "chat_messages": [],
        "mood_entries": [],
        "chat_emotion_log": [],
        "pending_prompt": None,
        "use_cloud_ai": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_topline(mode_label: str = "LOCAL SESSION") -> None:
    st.markdown(
        f'<div class="topline"><span class="eyebrow">Mindful / Your personal wellness space</span>'
        f'<span class="status-pill">● {mode_label}</span></div>',
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, tags: list[str] | None = None) -> None:
    tag_html = "".join(f'<span class="hero-tag">{tag}</span>' for tag in (tags or []))
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>'
        f'<div class="hero-meta">{tag_html}</div></div>',
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    config = get_llm_config()
    with st.sidebar:
        st.markdown(
            '<div class="brand-lockup"><div class="brand-mark">🌿</div>'
            '<div class="brand-name">Mindful</div></div>'
            '<div class="brand-caption">A calmer place to check in, reflect, and reset.</div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigate",
            ["Chat", "Mood tracker", "Insights", "About & safety"],
            format_func=lambda item: {
                "Chat": "💬   Chat",
                "Mood tracker": "🫧   Mood tracker",
                "Insights": "📈   Insights",
                "About & safety": "🛡️   About & safety",
            }[item],
            label_visibility="collapsed",
        )
        st.divider()
        if st.button("＋  New conversation", use_container_width=True):
            st.session_state.chat_messages = []
            st.session_state.chat_emotion_log = []
            st.session_state.pending_prompt = None
            st.rerun()
        st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
        if config.is_ready:
            st.markdown("**Response engine**")
            use_cloud = st.toggle(
                "Use hosted generative AI",
                value=st.session_state.use_cloud_ai,
                help="When enabled, your recent messages are sent to the AI provider configured in your local secrets.",
            )
            st.session_state.use_cloud_ai = use_cloud
            if use_cloud:
                st.warning("Cloud mode is on. Your chat text and recent context are sent to your configured provider.")
            else:
                st.caption("Local guided replies · Chat text stays in this app session.")
        else:
            st.session_state.use_cloud_ai = False
            st.markdown("**Response engine**")
            st.caption("Local guided replies are active. Optional generative AI can be configured later.")
        st.divider()
        st.markdown(
            '<div class="sidebar-note"><strong>Privacy by default</strong>'
            'Chat and mood entries stay in this app session. They are not saved to a database. '
            'Emotion analysis runs locally after the model is downloaded.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sidebar-foot">Wellness support only · Not a medical service · '
            'You are always the best judge of what you feel.</div>',
            unsafe_allow_html=True,
        )
    return page


def _analyse_and_reply(prompt: str) -> None:
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    concern = detect_safety_concern(prompt)
    if concern.detected:
        st.session_state.chat_messages[-1]["safety_related"] = True
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": build_crisis_response(), "safety": True, "model_mode": "safety"}
        )
        return

    with st.spinner("Reading the tone of your message..."):
        analyzer = get_analyzer()
        analysis = analyzer.analyze(prompt)

    guided = build_supportive_response(analysis.emotions, text=prompt)
    reply_text = guided.text
    reply_mode = "guided"
    provider_error = None

    if st.session_state.use_cloud_ai:
        try:
            reply_text = generate_reply(st.session_state.chat_messages, get_llm_config())
            reply_mode = "hosted_ai"
        except Exception as exc:
            provider_error = f"Hosted AI could not respond ({type(exc).__name__}). A local guided reply was used instead."

    st.session_state.chat_messages.append(
        {
            "role": "assistant",
            "content": reply_text,
            "emotions": [
                {"label": item.label, "score": item.score} for item in analysis.emotions[:3]
            ],
            "emotion_family": guided.emotion_family,
            "model_mode": reply_mode,
            "analysis_mode": analysis.mode,
            "provider_error": provider_error,
        }
    )
    st.session_state.chat_emotion_log.append(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "emotion": analysis.primary_emotion,
            "confidence": analysis.emotions[0].score if analysis.emotions else 0.0,
            "mode": analysis.mode,
        }
    )


def render_message_history() -> None:
    for message in st.session_state.chat_messages:
        if message["role"] == "user":
            with st.chat_message("user", avatar="🙂"):
                st.markdown(message["content"])
            continue

        with st.chat_message("assistant", avatar="🌿"):
            st.markdown(message["content"])
            if message.get("safety"):
                st.error("Please prioritise immediate human support. This chat is not monitored by emergency responders.")
            if message.get("provider_error"):
                st.caption(message["provider_error"])
            if message.get("emotions"):
                mode = message.get("analysis_mode", "fallback")
                mode_text = "RoBERTa / GoEmotions · local inference" if mode == "transformer" else "Keyword fallback · demo mode"
                with st.expander("View emotion analysis", expanded=False):
                    st.caption(f"Emotion engine: {mode_text}")
                    st.caption("Model outputs are possible language cues, not clinical assessments or calibrated probabilities.")
                    items = message["emotions"]
                    cols = st.columns(min(3, len(items)))
                    for col, item in zip(cols, items):
                        with col:
                            st.metric(item["label"].replace("_", " ").title(), f"{item['score']:.0%}")
            if message.get("model_mode") == "hosted_ai":
                st.caption("Reply generated by your configured hosted AI provider.")
            elif message.get("emotions"):
                st.caption("Reply generated by Mindful's local guided response engine.")


def render_chat_page() -> None:
    mode_label = "CLOUD AI OPT-IN" if st.session_state.use_cloud_ai else "PRIVATE LOCAL SESSION"
    render_topline(mode_label)
    render_hero(
        "A little space to feel heard.",
        "Talk naturally. Mindful separates everyday conversation from emotional check-ins, then offers a response that fits the message.",
        ["Emotion-aware NLP", "Supportive conversation", "Privacy-first by default"],
    )
    st.markdown(
        '<div class="soft-callout">You do not need to find the perfect words. Share as much or as little as you like. '
        'Mindful is a wellness-support prototype, not a therapist, diagnosis tool, or emergency service.</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.chat_messages:
        st.markdown(
            '<div class="welcome-card"><div class="welcome-title">Welcome. What would you like to talk about?</div>'
            '<div class="welcome-copy">Start with a quick check-in, ask a simple question, or choose a prompt below. '
            'You can change direction at any time.</div>'
            '<div class="prompt-label">A FEW WAYS TO START</div></div>',
            unsafe_allow_html=True,
        )
        starters = [
            ("I have been feeling stressed", "I have been feeling stressed lately."),
            ("I had a good day", "I had a good day and want to remember it."),
            ("Help me reset", "Can you guide me through a quick reset?"),
        ]
        cols = st.columns(3)
        for col, (label, prompt_value) in zip(cols, starters):
            with col:
                if st.button(label, use_container_width=True, key=f"starter_{label}"):
                    st.session_state.pending_prompt = prompt_value
                    st.rerun()
        st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
    else:
        st.markdown('<div class="section-kicker">Your conversation</div>', unsafe_allow_html=True)

    render_message_history()
    typed_prompt = st.chat_input("Write a message or ask a question…")
    prompt = st.session_state.pending_prompt or typed_prompt
    if prompt:
        st.session_state.pending_prompt = None
        _analyse_and_reply(prompt)
        st.rerun()


def render_mood_tracker() -> None:
    render_topline("SESSION DATA")
    render_hero(
        "Check in with yourself.",
        "A simple mood and energy check-in can help you notice patterns without judging them.",
        ["No account required", "Session-only entries", "Optional CSV export"],
    )
    mood_options = ["Very low", "Low", "Okay", "Good", "Very good"]
    mood_to_score = {label: index + 1 for index, label in enumerate(mood_options)}

    with st.form("mood_checkin", clear_on_submit=True):
        st.markdown("**Your check-in**")
        col1, col2 = st.columns(2)
        with col1:
            mood = st.select_slider("How are you feeling right now?", options=mood_options, value="Okay")
        with col2:
            energy = st.select_slider("How is your energy?", options=["Very low", "Low", "Medium", "High", "Very high"], value="Medium")
        note = st.text_area(
            "Optional reflection",
            placeholder="What might be influencing your mood today? Avoid names or identifying details.",
            max_chars=500,
        )
        submitted = st.form_submit_button("Save check-in", type="primary", use_container_width=True)
        if submitted:
            st.session_state.mood_entries.append(
                {
                    "date": datetime.now().date().isoformat(),
                    "time": datetime.now().strftime("%H:%M"),
                    "mood": mood,
                    "mood_score": mood_to_score[mood],
                    "energy": energy,
                    "note": note.strip(),
                }
            )
            st.success("Your check-in has been added to this session.")

    entries = st.session_state.mood_entries
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Check-ins this session", len(entries))
    with col2:
        st.metric("Latest mood", entries[-1]["mood"] if entries else "Not yet logged")
    st.markdown("### Recent check-ins")
    if entries:
        display = pd.DataFrame(entries[::-1])[ ["date", "time", "mood", "energy"] ]
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.download_button(
            "Download my mood check-ins (CSV)",
            data=mood_entries_to_csv(entries),
            file_name="mindful_mood_checkins.csv",
            mime="text/csv",
        )
    else:
        st.info("Your first check-in will appear here after you save it.")


def render_insights_page() -> None:
    render_topline("YOUR SESSION INSIGHTS")
    render_hero(
        "Notice patterns, gently.",
        "These visualisations use only information collected during the current app session.",
        ["Personal reflection", "No clinical interpretation"],
    )
    mood_entries = st.session_state.mood_entries
    emotion_entries = st.session_state.chat_emotion_log
    metric1, metric2, metric3 = st.columns(3)
    with metric1:
        st.metric("Mood check-ins", len(mood_entries))
    with metric2:
        st.metric("Chat messages analysed", len(emotion_entries))
    with metric3:
        avg = sum(item["mood_score"] for item in mood_entries) / len(mood_entries) if mood_entries else None
        st.metric("Average mood score", f"{avg:.1f} / 5" if avg is not None else "—")

    left, right = st.columns(2)
    with left:
        st.markdown("### Mood over time")
        if mood_entries:
            mood_df = pd.DataFrame(mood_entries).copy()

            mood_df["mood_score"] = pd.to_numeric(
                mood_df["mood_score"], errors="coerce"
            )
            mood_df = mood_df.dropna(subset=["mood_score"])

            if not mood_df.empty:
                trend = mood_df.reset_index(drop=True)
                trend["Check-in"] = trend.index + 1

                trend = trend.rename(
                    columns={"mood_score": "Mood score (1–5)"}
                )

                st.line_chart(
                    trend,
                    x="Check-in",
                    y="Mood score (1–5)",
                    use_container_width=True
                )

                st.caption("Each point represents one mood check-in.")
            else:
                st.info("No valid mood scores available yet.")
        else:
            st.info("Add a mood check-in to see your trend.")
    with right:
        st.markdown("### Emotion cues in chat")
        if emotion_entries:
            emotion_df = pd.DataFrame(emotion_entries)
            counts = emotion_df["emotion"].value_counts().rename_axis("Emotion label").reset_index(name="Messages")
            st.bar_chart(
    counts.set_index("Emotion label"),
    color="#3F755D",
    use_container_width=True
)
            st.caption("Model labels can be wrong, especially for short, sarcastic, or mixed-language messages.")
        else:
            st.info("Start a conversation to see possible language cues here.")

    st.divider()
    st.markdown("### Session data controls")
    st.caption("The information shown here is temporary. Download your check-ins before clearing the session.")
    if st.button("Clear all session data", type="secondary"):
        st.session_state.chat_messages = []
        st.session_state.mood_entries = []
        st.session_state.chat_emotion_log = []
        st.session_state.pending_prompt = None
        st.success("Session data cleared.")
        st.rerun()


def render_about_page() -> None:
    render_topline("PROJECT INFORMATION")
    render_hero(
        "About Mindful.",
        "An educational AI/ML project exploring careful, emotion-aware human-computer interaction.",
        ["Python", "Streamlit", "RoBERTa", "GoEmotions"],
    )
    left, right = st.columns(2)
    with left:
        st.markdown("### What it does")
        st.markdown(
            "- Estimates possible emotional cues in text using a pretrained multi-label classifier.\n"
            "- Separates basic conversation intents (such as greetings) from emotional-support responses.\n"
            "- Offers guided reflection prompts and low-risk grounding suggestions.\n"
            "- Provides session-only mood check-ins, insights, and CSV export.\n"
            "- Optionally supports a user-configured OpenAI-compatible chat endpoint."
        )
        st.markdown("### Privacy")
        st.markdown(
            "By default, chat and mood entries stay in Streamlit session state and are not written to a database. "
            "If hosted generative AI is enabled, recent chat text is sent to the endpoint configured by the app owner. "
            "Do not enter names, addresses, account details, or other identifying information."
        )
    with right:
        st.markdown("### What it does not do")
        st.markdown(
            "- It does not diagnose depression, anxiety, or any other condition.\n"
            "- It does not assess suicide risk reliably or monitor emergencies.\n"
            "- It does not replace a qualified mental-health professional.\n"
            "- Its English-focused model may misread Hinglish, slang, sarcasm, short messages, and cultural context."
        )
        st.markdown("### Crisis and urgent support")
        st.warning(
            "If you may hurt yourself or someone else, contact a trusted person and seek immediate human help. "
            "In India, call Tele-MANAS at **14416** for mental-health support. For immediate danger, call **112** "
            "or go to the nearest emergency department. This app is not an emergency service."
        )
    st.divider()
    st.markdown("**Emotion model:** `SamLowe/roberta-base-go_emotions` · 28 emotion labels · local inference after download")
    st.markdown(
        "[Hugging Face model card](https://huggingface.co/SamLowe/roberta-base-go_emotions) · "
        "[Tele-MANAS](https://telemanas.mohfw.gov.in/) · [Streamlit documentation](https://docs.streamlit.io/)"
    )


def main() -> None:
    initialise_state()
    page = render_sidebar()
    if page == "Chat":
        render_chat_page()
    elif page == "Mood tracker":
        render_mood_tracker()
    elif page == "Insights":
        render_insights_page()
    else:
        render_about_page()


if __name__ == "__main__":
    main()
