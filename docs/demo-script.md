# DistLLM: three-minute engineering demonstration

This script matches the available hardware: one computer. Follow
[the demo runbook](LAUNCH_DEMO.md) to install, validate and start the API, two
worker processes and browser UI. Use the exact commit and checkpoint recorded
in the report. Keep credentials out of the recording.

## Before presenting

Run the installed-package check with --reliability and --access-control.
Require exit code zero. Run the browser verification and inspect its screenshots.
Keep the report and cluster view available. Cache model files before an offline
presentation. Run the interactive cluster from the runbook and wait for /ready.
The automated verification scripts stop their own processes after checking them.
Build with python scripts/build_demo_ui.py, then use
python scripts/run_demo.py --built-ui tauri/dist to keep the instruction-model
demo running with its browser client served by Python.

## 0:00–0:30: problem and scope

Say: "We are building DistLLM for developers and organizations that want to
run language models on hardware they control. The goal is to combine available
model capacity across laptops for chat, coding and API access. Today I can demonstrate the
inference pipeline on this computer, with two independent worker processes."

Show the actual machine and the saved report. State the model name:
SmolLM2-135M-Instruct. This small instruction model checks integration and a
simple question. It does not establish general assistant quality or that a
large model fits across multiple devices.

## 0:30–1:20: run an actual request

Open Chat. Clear System Prompt, set Temperature to 0 and Max Tokens to 32.
Send: What is the capital of France? Answer in one sentence.

The recorded answer is:

~~~text
The capital of France is Paris.
~~~

Say: "This response comes from a real checkpoint. The client uses an
authenticated chat-completions endpoint, and the response streams into the
browser. Our verification compares browser, HTTP and Python-client output."

Show the actual text produced during this run. If a request fails, display the
error and investigate it before using that recording as successful evidence.

## 1:20–2:10: show the layer flow and failure behavior

Open Cluster and show both healthy workers. Explain that one holds layers 0–14
and the other holds layers 15–29, both on this computer.

Say: "The coordinator sends activations through the assigned layers in
order. In the verification report, an empty pipeline, a missing stage and a
stopped worker return HTTP 503. Restarting the worker restores the same greedy
answer."

Show the recorded readiness and restart checks from scripts/verify_launch.py.
That runner stops and restarts its own worker and confirms HTTP 503 during
the outage, then an identical answer after recovery. The interactive launcher
manages its workers as a group. This demonstrates controlled restart recovery;
automatic repair remains unverified.

## 2:10–3:00: evidence, limitations and pilot request

Show the real report and the installed-package workflow for the exact revision
being discussed. The short reliability check uses four clients and tests early
stream disconnects. A separate three-minute-per-mode CPU probe mixes JSON and
SSE with owned-process-tree RSS sampling. Its scope is recorded in
validation/launch-load.json; production capacity remains unverified.

Say: "The next milestone is a pilot with a representative customer model and
workload on independent machines, including measured memory, latency and operating cost.
We are looking for developers or organizations with hardware and a concrete
private inference workload to test."

Describe current limitations plainly: the synchronous distributed path
recomputes prefixes when worker KV state is unavailable; production capacity,
independent-machine behavior and network security need their own evidence.
Use [launch readiness](LAUNCH_READINESS.md) for the current status.

Do not present invented customers, revenue, benchmarks, hardware savings or
external endorsements. A YC application also needs the founders' own customer
research and business evidence.

## Product direction after the demo

Use the [roadmap](PRODUCT_ROADMAP.md), [privacy design](PRIVACY_MODEL.md) and
updated [deck](DistLLM-Pitch-Deck.pdf) for the longer discussion. Explain that
personal conversations, explicit shared chats and scoped user API keys are
product requirements. The preview now implements invite-only accounts, personal
server histories and owner-controlled viewer/editor sharing; follow the
[team walkthrough](TEAM_ACCOUNTS.md) with two browser profiles for that demo.
Show sharing consent, read-only access and removal. Its evidence covers one
computer and a real API restart. Scoped member-owned keys remain planned;
current keys are admin-managed service credentials. Demo accounts and chats
are deleted when the launcher stops.
GPU contribution must grant no chat-history access through the application.
Ordinary worker and coordinator administrators remain trusted, so the
preview cannot promise hidden computation from a lender's machine owner.
Identity administrators also control replacement sign-in invitations and
must be trusted. Their own sessions have no automatic conversation access,
but recovery can impersonate another account.
The first training expansion is a measured LoRA train/evaluate/serve loop,
followed by independent training jobs where each device fits the task.
