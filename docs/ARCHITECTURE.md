# Architecture

## Request flow

1. Streamlit receives a user message.
2. The safety phrase screen runs first. A match returns human-support guidance and skips emotion and generative response processing.
3. The local RoBERTa / GoEmotions model estimates emotion labels. If the model cannot load, a transparent keyword fallback is used.
4. The response engine checks basic conversational intents (greeting, how-are-you, thanks, identity, capabilities, farewell) before considering emotion labels.
5. In local mode, a concise rule-guided response is returned. If the user has configured an OpenAI-compatible endpoint and explicitly enabled hosted mode, recent chat turns are sent to that endpoint for a generated reply. API failures fall back to the local guided response.
6. Mood check-ins and chat emotion labels are held in Streamlit session state. No database is configured.

## Main modules

- `src/emotion_engine.py`: lazy local Transformer loading and keyword fallback.
- `src/response_engine.py`: conversational-intent routing, conservative emotion mapping, and guided replies.
- `src/llm_engine.py`: optional OpenAI-compatible REST client. It requires explicit configuration and is not called in local mode.
- `src/safety.py`: limited phrase-based safety screen and human-support message.
- `src/mood_store.py`: session check-in CSV serialization.
- `app.py`: Streamlit UI, session state, navigation, and visualisations.

## Privacy boundary

Default mode performs emotion inference locally after model download and stores no chat or mood data in a database. Hosted generation changes this boundary: the user message and up to the latest ten chat turns are sent to the API endpoint configured by the app owner. The sidebar discloses this and requires a separate toggle. The provider's own retention and training policies are outside this project's control.

## Known limitations

- The emotion model is English-focused and is not clinically validated.
- Emotion labels can be wrong or incomplete; they are never diagnostic evidence.
- Keyword-based fallback and safety phrase checks are limited heuristics.
- Generated responses are not guaranteed safe or accurate, even with a system prompt.
- Streamlit session state is temporary and is not an authenticated, multi-user data store.
