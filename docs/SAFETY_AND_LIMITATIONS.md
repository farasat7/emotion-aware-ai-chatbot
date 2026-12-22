# Safety, privacy, and limitations

Mindful is a student / portfolio prototype for exploring emotion-aware interfaces. It is not a mental-health professional, medical device, diagnosis tool, therapy service, suicide-risk assessment, or emergency response system.

## Safety layer

The app checks a limited set of direct phrases before invoking the emotion or response engine. Phrase matching can miss indirect or coded language, and it may flag benign examples or quotations. It cannot determine the user's actual risk level. A match only triggers a message encouraging immediate human support; it does not notify anyone or contact emergency services.

In India, the app displays **Tele-MANAS 14416** for mental-health support and **112** for immediate danger. Users outside India should contact their local emergency or crisis service.

## Emotion model

The GoEmotions model predicts emotion-related labels in text. The scores are not calibrated probabilities of a user's internal state. Short messages, sarcasm, context, mixed emotions, Hinglish, slang, and cultural differences may be misread. A user is always the authority on their own feelings.

## Generative AI mode

Hosted generation is optional and disabled unless the owner configures all three settings and turns it on in the sidebar. When enabled, the latest user message and recent conversation turns are sent to the configured provider. Review the provider's privacy, retention, and training policies before use. Do not use hosted mode for sensitive personal information unless the user understands and accepts that data flow.

The system prompt is only a request to the provider; it is not a guarantee of safe or clinically appropriate output. The app must not be presented as a validated mental-health support service.

## Data handling

The project does not configure a database. Chat messages, mood entries, and emotion logs are stored in Streamlit session state and may disappear when the session resets. A production system would require authentication, encryption, explicit consent, retention and deletion controls, security review, clinical governance, and a much stronger safeguarding process.
