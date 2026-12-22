# Interview demo script

Use this as a short walkthrough after you have run the application and verified the model loads on your machine.

## 90-second walkthrough

1. **Open the Chat page.** Explain that conversational intent routing happens before emotion interpretation so a greeting such as “How are you?” is not treated as sadness or confusion.
2. **Try a small-talk prompt.** Enter “How are you?” and show that the response answers the question naturally.
3. **Try an emotional check-in.** Enter “I am feeling stressed about my exam.” Explain that the transformer estimates language-level emotion cues and the local guided response engine chooses a relevant reflection prompt.
4. **Open View emotion analysis.** Explain that the scores are model outputs, not calibrated probabilities or clinical assessments.
5. **Open Mood tracker.** Save a mood / energy check-in and show how it appears in session history.
6. **Open Insights.** Show the trend charts and explain that the data is temporary session state, not a persistent medical record.
7. **Open About & safety.** Explain the limitations, safety screen, and human-help guidance.

## Test prompts

| Prompt | Expected behaviour |
|---|---|
| `How are you?` | Friendly small-talk response; no confusion script |
| `Hello` | Greeting and invitation to check in |
| `What can you do?` | Direct explanation of app features |
| `I am feeling sad` | Gentle sadness-oriented reflection |
| `I am stressed about my exam` | Nervousness / stress-oriented support if model or direct phrase recognises it |
| `Can you guide me through a quick reset?` | Short grounding exercise |
| `Thanks` | Natural acknowledgement |

The classifier may produce different emotion labels across model versions, short inputs, or environments. Demonstrate the routing design and discuss this limitation honestly instead of promising a particular score.

## Interview explanation

**Problem:** Basic emotion-aware demos can overreact to neutral conversational messages because they map the model's top label directly to a support template.

**Design decision:** Mindful routes common conversational intents first, then considers a conservative subset of emotion labels. Emotion scores remain explanatory signals rather than diagnoses. The local response engine provides a no-key baseline, while hosted generation is optional and requires an explicit opt-in.

**Trade-off:** Local guided replies are private and predictable but less flexible. Hosted generative replies are more conversational but add cost, latency, provider dependency, and a new privacy boundary.
