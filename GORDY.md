# Gordy
## Physical AI Sous Chef Robot

![Gordy the Robot Chef](IMG_6190.jpeg)

> *"This robot doesn't just cook — it judges you while doing it."*

[![Demo Video](https://img.shields.io/badge/Demo-Watch%20on%20YouTube-red?style=for-the-badge&logo=youtube)](https://www.youtube.com/watch?v=REPLACE_WITH_VIDEO_ID)
![Platform](https://img.shields.io/badge/Platform-Innate%20OS-blueviolet?style=for-the-badge)
![AI](https://img.shields.io/badge/AI-Gemini%20%2B%20ElevenLabs-blue?style=for-the-badge&logo=google)

---

# What Is Gordy?

Gordy is a **Gordon Ramsay-inspired robot chef** built on the Innate OS platform. It can **speak**, **listen**, **see**, and **physically interact** with the real world to prepare food items on demand.

British. Sarcastic. Punchy. Never breaks character.

---

# Competition Tracks

## Google DeepMind — Best Multimodal Use of VLM

Gordy uses **Gemini at two levels of the stack**:

| Layer | Model | Role |
|-------|-------|------|
| **Orchestration** | Gemini LLM (via Innate Agent) | Natural-language understanding, persona, skill routing |
| **Verification** | Gemini Flash Lite 2.5 | Post-execution visual check — did the food actually land in the box? |

---

# How Gordy Works

## The Full Loop

```
Customer speaks order
  → ElevenLabs STT  (transcription)
    → Gemini LLM  (GordyAgent — persona + skill routing)
      → Skill execution  (chips / granola / head_emotion / verify_action)
        → Gemini Flash Lite 2.5  (visual verification)
          → head_emotion reaction  (proud / angry / surprised...)
```

## Step by Step

**1. Listens** — microphone captured via ElevenLabs STT API

**2. Thinks** — transcribed text hits the Innate Agent / Gemini LLM, which decides the skill

**3. Acts** — robot arm executes a trained manipulation policy

**4. Verifies** — Gemini Flash Lite 2.5 inspects a rollout frame strip to confirm success

**5. Reacts** — head physically tilts to express emotion throughout the interaction

---

# Skills

## `chips` — Trained ACT Policy

> Pick up chips/nachos from a source bowl and drop them into a paper to-go box.

- **Episodes collected:** ~50 teleoperation demos
- **Task:** pick-and-place from bowl to box
- **Hardware note:** leader arm wired directly to the Jetson Nano (bypasses USB hub latency)

---

## `granola` — Trained ACT Policy

> Hold a spoon, scoop granola crumbles from a bowl, deposit into a to-go box.

- **Episodes collected:** ~50 teleoperation demos
- **Task:** spoon scoop from source bowl to box
- **Hardware note:** same direct-connection setup as chips

Both policies were trained with multiple ACT checkpoints, sweeping hyperparameters to find the best performer.

---

## `verify_action` — Gemini Vision Check

After every skill run, Gordy sends a rollout strip (contact sheet of execution frames) to **Gemini Flash Lite 2.5** with a yes/no question:

- *"Did we move the chips/nachos inside the paper to-go box?"*
- *"Were we able to move the spoon of granola crumbles inside the paper to-go box?"*

On failure → **retry once** → verify again → acknowledge in character and move on.

---

## `head_emotion` — Physical Expression

Expresses emotion through vertical head tilt movements at **30 Hz interpolation**.

| Emotion | Emotion | Emotion | Emotion |
|---------|---------|---------|---------|
| happy | sad | excited | thinking |
| disappointed | surprised | confused | angry |
| sleepy | proud | agreeing | disagreeing |

---

## `wave` — Replay Policy

Gordy waves — a recorded arm trajectory replayed at **50 Hz**. Triggered on greetings and emotional beats.

---

# Training Setup

Data was collected using a **leader-follower teleoperation** rig:

- Leader arm connected **directly to the NVIDIA Jetson Nano** — no USB hub, minimal latency
- Episodes recorded via `innate_training_node` and pushed to the Innate training cloud
- **ACT (Action Chunking Transformer)** policies trained with hyperparameter sweeps

---

# Order Flow

```
Customer speaks
  → Gordy greets + confirms order
    → For each item (chips / granola):
        1. Run manipulation skill
        2. Stay in character while arm executes
        3. verify_action  →  Gemini checks the result
        4. head_emotion   →  proud (success) / angry (failure)
        5. Retry once on failure → verify again
    → Closing remark based on actual outcomes
```


---

# Key Files

| File | Purpose |
|------|---------|
| `agents/gordy.py` | GordyAgent — prompt, skill list, persona |
| `skills/head_emotion.py` | Head tilt emotion animations |
| `skills/verify_action.py` | Gemini-based post-skill verification |
| `skills/act_policy.py` | ACT policy runner (inference + arm streaming) |
| `skills/wave/` | Wave replay skill |
