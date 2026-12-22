# 🌿 Mindful - Emotion-Aware AI Wellness Companion

Mindful is a portfolio-ready AI/ML wellness-support prototype built with Python, Streamlit, Hugging Face Transformers, and PyTorch. It estimates emotional cues in text, separates everyday conversation from emotional-support prompts, provides guided reflection, and includes session-only mood tracking and analytics.

> **Safety note:** Mindful is an educational prototype, not a therapist, diagnosis tool, medical device, crisis service, or emergency monitor. It must never replace professional care.

## 📸 Application Screenshots

### 1. Chat Interface
![Mindful Chat](docs/images/chat.png)

### 2. Mood Tracker
![Mood Tracker](docs/images/mood-tracker.png)

### 3. Insights Dashboard
![Insights Dashboard](docs/images/insights.png)

### 4. About & Safety
![About and Safety](docs/images/about-safety.png)

## What makes this version better

- **Context-aware conversation routing:** greetings, “how are you?”, thanks, identity questions, and capability questions are answered directly rather than being mistaken for emotional distress.
- **Multi-label emotion recognition:** uses `SamLowe/roberta-base-go_emotions` to estimate possible language-level emotion cues.
- **Conservative response selection:** ignores labels such as curiosity and neutral when deciding whether to offer an emotional-support response; weak model scores are not over-interpreted.
- **Guided wellness replies:** supportive reflections and low-risk grounding suggestions are selected according to broad emotion families.
- **Optional generative AI:** can connect to a user-configured OpenAI-compatible chat-completions endpoint. It is disabled by default and requires explicit opt-in inside the app.
- **Mood tracker and insights:** session-only mood / energy check-ins, trend charts, emotion-label counts, and CSV export.
- **Safety escalation:** a limited phrase screen can surface human-help guidance. It is not a risk assessment system and can miss indirect expressions or flag quoted text.
- **Privacy-first defaults:** no database; messages and check-ins stay in Streamlit session state. Emotion inference runs locally after model download.
- **Tests and CI:** Pytest unit tests and a GitHub Actions workflow.

## Tech stack

| Area | Technology |
|---|---|
| Language | Python 3.11+ |
| UI | Streamlit |
| Emotion model | Hugging Face Transformers / RoBERTa / GoEmotions |
| Inference | PyTorch |
| Data and charts | Pandas, Streamlit charts |
| Optional chat generation | OpenAI-compatible REST API (`requests`) |
| Testing / CI | Pytest, GitHub Actions |

## Run locally (Windows)

Open PowerShell in the folder containing `app.py`:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. Keep the terminal window running while using the app.

### Run tests

```powershell
python -m pytest -q
```

## Optional: configure a generative AI provider

The app works without an API key using its local guided response engine. To enable free-form generated replies, configure a provider that supports the OpenAI Chat Completions request format.

1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
2. Enter your provider's API key, API base URL, and exact model name:

```toml
MINDFUL_LLM_API_KEY = "your-api-key"
MINDFUL_LLM_BASE_URL = "https://your-provider.example/v1"
MINDFUL_LLM_MODEL = "your-model-name"
```

3. Restart Streamlit. In the sidebar, turn on **Use hosted generative AI**.

**Cloud privacy:** hosted mode sends the current user message and recent conversation context to the configured provider. Do not enable it for sensitive conversations unless you have reviewed the provider's data handling terms. The emotion classifier still runs locally. When hosted mode is off, no chat text is sent to a generative AI provider.

Do not commit `.streamlit/secrets.toml`, API keys, passwords, model weights, virtual environments, or real user conversations to GitHub.

## Model behaviour and limitations

The app loads `SamLowe/roberta-base-go_emotions` from Hugging Face on first use. The model's score outputs are language-model estimates, not calibrated probabilities that a person truly feels an emotion. The app displays them as possible cues and deliberately avoids using neutral / curiosity labels as proof of confusion or distress.

The model is English-focused and may misunderstand Hinglish, slang, sarcasm, indirect language, short messages, mixed emotions, and cultural context. If the transformer cannot load, the app uses a transparent keyword fallback; that fallback is not machine learning and is less accurate.

## Safety and crisis support

Mindful is not continuously monitored and does not reliably assess self-harm or harm-to-others risk. Its phrase screen is limited and may miss indirect language or flag benign quotations. If someone may be in immediate danger, seek human support immediately. In India, call **112** for immediate danger or **Tele-MANAS at 14416** for mental-health support. Users elsewhere should contact their local emergency number or crisis service.

Read [`docs/SAFETY_AND_LIMITATIONS.md`](docs/SAFETY_AND_LIMITATIONS.md) before demonstrating the project as a mental-health application.

## Evaluate the emotion classifier

Prepare an appropriately licensed and labelled held-out JSONL dataset. The expected data schema is documented in [`data/README.md`](data/README.md). Then run:

```bash
python scripts/evaluate_emotions.py --input path/to/your_test_set.jsonl --threshold 0.20
```

The script reports micro precision/recall/F1, macro F1, and exact-match accuracy. Do not invent performance numbers or claim clinical accuracy. Report the dataset, split method, thresholds, and limitations alongside any results.

## Repository structure

```text
emotion-aware-ai-chatbot/
├── app.py
├── requirements.txt
├── pyproject.toml
├── README.md
├── LICENSE
├── .gitignore
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── .github/workflows/ci.yml
├── data/README.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DEMO_SCRIPT.md
│   └── SAFETY_AND_LIMITATIONS.md
├── scripts/evaluate_emotions.py
├── src/
│   ├── emotion_engine.py
│   ├── evaluation.py
│   ├── llm_engine.py
│   ├── mood_store.py
│   ├── response_engine.py
│   └── safety.py
└── tests/
    ├── test_evaluation.py
    ├── test_llm_engine.py
    ├── test_mood_store.py
    ├── test_response_engine.py
    └── test_safety.py
```

## Deploy

Push the project to GitHub and use Streamlit Community Cloud or another Python hosting service. Set `app.py` as the entry point. Add the optional provider secrets only through the host's secret manager, never through committed files. The transformer weights can increase cold-start time and memory use; test the target host before presenting a public demo.

## Resume description

**Emotion-Aware AI Wellness Companion | Python, NLP, RoBERTa, PyTorch, Streamlit**

- Integrated a pretrained RoBERTa / GoEmotions model for multi-label emotion-cue analysis with local inference and a transparent fallback path.
- Built context-aware intent routing to distinguish everyday conversation from emotion-support interactions, reducing inappropriate template responses to greetings and general questions.
- Developed session-based mood tracking, trend analytics, CSV export, safety escalation messaging, and privacy-first defaults.
- Added an optional OpenAI-compatible generative response layer with explicit cloud opt-in and automated tests for conversation routing and configuration handling.

Only list optional hosted generation as an enabled feature after configuring and testing a provider yourself. Do not claim the system is clinically validated or production-ready.

See [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) for a 90-second walkthrough, test prompts, and a concise interview explanation.

## Interview topics

- Why multi-label emotion classification is useful compared with a single-label classifier.
- How sigmoid outputs and thresholds are used, and why model scores are not calibrated probabilities.
- Why conversation intent detection should run before interpreting emotion labels.
- Trade-offs between local inference and hosted generative AI, including privacy and latency.
- False positives and false negatives in phrase-based safety screens.
- How tests protect response routing and optional provider configuration.

## References

- [Model card — SamLowe/roberta-base-go_emotions](https://huggingface.co/SamLowe/roberta-base-go_emotions)
- [GoEmotions dataset paper](https://aclanthology.org/2020.acl-main.372/)
- [Streamlit documentation](https://docs.streamlit.io/)
- [Tele-MANAS official website](https://telemanas.mohfw.gov.in/)

## License

Project code is released under the MIT License. The pretrained model and underlying dataset have separate terms; review their licences before redistribution or commercial use.
