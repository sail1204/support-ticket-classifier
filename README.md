# Support Ticket Classifier

Sorts customer support tickets by queue, priority, type and tags, and measures how far that sorting can be trusted.

**Status:** working prototype. Evaluation work is paused; automatic routing is not built.

## Goal
Someone has to read every support ticket to decide which team gets it and how urgent it is. A wrong queue leaves the customer waiting; an urgent ticket marked low can sit for days.

The goal is to answer one product question: **which tickets can be routed automatically, and which still need a person?**

It is also a hands-on way to learn retrieval, few-shot prompting, structured outputs, evaluation and confidence scoring.

## How it works
```mermaid
flowchart LR
  A[New ticket] --> B[Retrieve 8 similar<br/>labelled tickets<br/>TF-IDF]
  B --> C[Build prompt<br/>instructions + fixes<br/>+ examples]
  C --> D[Claude, OpenAI<br/>or Gemini]
  D --> E[Queue, priority,<br/>type, tags]
  E --> F[Confidence from<br/>agreement with examples]
```
No model is trained. Changing the examples or instructions changes the behaviour.

![Overview tab: how one ticket is classified](docs/images/overview-flow.jpg)

## The app
- **Overview:** the problem, diagrams, what is in the data, results and limits.
- **Classifier:** edit the prompt, classify a ticket, run an evaluation, compare saved runs.

![Overview tab: what is in the data](docs/images/overview-data.jpg)

## Data
[Customer Support Tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) by Tobi-Bueck, licensed CC BY-NC 4.0 (non-commercial, credit required). The dataset is not in this repository.

20,000 tickets, about 60% English and 40% German. 19,000 can be retrieved as examples; 1,000 are held out for evaluation. The largest queue has 22 times as many tickets as the smallest.

## Results
30 held-out tickets per model, August 2026:

| Model | Queue | Priority | Type |
|---|---|---|---|
| gpt-5.6 | 70% | 77% | 77% |
| gemini-3.6-flash | 70% | 73% | 77% |
| claude-opus-5 | 67% | 67% | 73% |

The sample is too small to separate these models with confidence.

**What was learned**
- Retrieving 8 examples instead of 5 raised priority accuracy by 10 points.
- 15-ticket runs looked much better than the same models on 30 tickets.

## Run it
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt huggingface_hub
hf download Tobi-Bueck/customer-support-tickets --repo-type dataset --local-dir data/customer-support-tickets
export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY / GEMINI_API_KEY
python3 -m ticket_classifier.web   # http://127.0.0.1:5050
```
The page loads without a key. Classifying and evaluating call a paid model.

## Limits
- About 70% queue accuracy is not enough to route tickets unattended.
- No automated tests.
- The curated test set (`golden_set.py`) has not been built or used.
- Whether higher confidence means higher accuracy is not yet shown.
- English and German accuracy have not been compared.

## More
- [Backlog](BACKLOG.md)
- [Lessons learned](docs/lessons-learned.md)
- [Accuracy case study](docs/eval-accuracy-case-study.md)
- [Confidence score design](docs/confidence-score-design-case-study.md)
- [Routing confidence plan](docs/queue-routing-confidence-plan.md)
