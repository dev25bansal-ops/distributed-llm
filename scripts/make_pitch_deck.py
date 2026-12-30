"""Generate the evidence-backed organization-review deck; requires python-pptx.

Run: python scripts/make_pitch_deck.py [output.pptx]
Measurements: docs/validation/launch-gpu-resources.json and
launch-selective-loading.json. Planned features are explicitly labeled.
"""

from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

INK = RGBColor.from_string("101D2A")
PAPER = RGBColor.from_string("F6F5F0")
MUTED = RGBColor.from_string("576571")
BLUE = RGBColor.from_string("1965BD")
PALE = RGBColor.from_string("DEE9F4")
GREEN = RGBColor.from_string("16624F")
AMBER = RGBColor.from_string("83500A")
WHITE = RGBColor(255, 255, 255)
TOTAL = 13


def rect(slide, x, y, w, h, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False


def text(slide, x, y, w, h, value, size=22, color=INK, bold=False):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = 0
    frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(value.split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.line_spacing = 1.12
        p.space_after = Pt(8)
        run = p.add_run()
        run.text = line
        run.font.name = "Aptos"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color


def slide(prs, label, title, subtitle, notes="", dark=False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = INK if dark else PAPER
    text(s, 0.75, 0.42, 11.8, 0.3, label.upper(), 11, PALE if dark else BLUE, True)
    text(s, 0.75, 1.0, 11.8, 0.85, title, 38, WHITE if dark else INK, True)
    text(s, 0.75, 1.98, 11.8, 0.78, subtitle, 18, PALE if dark else MUTED)
    rect(s, 0.75, 6.9, 11.8, 0.012, MUTED if dark else PALE)
    text(
        s,
        0.75,
        7.06,
        10.5,
        0.22,
        "DistLLM  /  Organization review draft  /  December 30, 2026",
        10,
        PALE if dark else MUTED,
    )
    text(s, 11.65, 7.02, 0.9, 0.3, f"{len(prs.slides)} / {TOTAL}", 12, PALE if dark else MUTED)
    s.notes_slide.notes_text_frame.text = notes
    return s


def card(s, x, y, w, title, body, color=WHITE, h=2.7):
    rect(s, x, y, w, h, color)
    text(s, x + 0.24, y + 0.24, w - 0.48, 0.65, title, 25, INK, True)
    text(s, x + 0.24, y + 1.02, w - 0.48, h - 1.12, body, 19, MUTED)


def four_cards(s, rows):
    for (x, y), (title, body) in zip(
        [(0.75, 2.98), (6.8, 2.98), (0.75, 4.83), (6.8, 4.83)], rows, strict=True
    ):
        rect(s, x, y, 5.77, 1.6, WHITE)
        text(s, x + 0.24, y + 0.18, 5.25, 0.45, title, 25, INK, True)
        text(s, x + 0.24, y + 0.78, 5.25, 0.78, body, 19, MUTED)


def build(out: Path) -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    prs.core_properties.title = "DistLLM: a trusted team GPU pool"
    prs.core_properties.subject = "Measured preview and proposed product roadmap"
    prs.core_properties.author = "DistLLM"

    s = slide(
        prs,
        "Product vision",
        "One team. A shared model pool.",
        "Combine available laptop GPUs for jobs that exceed one device.",
        "Vision, not demonstrated multi-device capacity. The preview runs real inference "
        "with two layer workers on one physical computer. See PRODUCT_ROADMAP.md.",
        True,
    )
    text(
        s,
        0.8,
        3.12,
        9.8,
        1.8,
        "Chat. Code. Collaborate.\nOne application and API.",
        42,
        WHITE,
        True,
    )
    rect(s, 0.8, 5.35, 11.7, 0.9, BLUE)
    text(
        s,
        1.04,
        5.56,
        11.1,
        0.45,
        "TODAY: real single-computer preview  |  NEXT: independent-machine capacity proof",
        19,
        WHITE,
        True,
    )

    s = slide(
        prs,
        "Customer hypotheses",
        "Some jobs exceed one laptop.",
        "Test the problem with teams that already control several suitable machines.",
        "No adoption, market-size or willingness-to-pay claim. Select one pilot from interviews "
        "and a repeatable workload, rather than three sales motions at once.",
    )
    for x, title, body in [
        (
            0.75,
            "Development teams",
            "A coding model, selected repository context and a shared team endpoint.",
        ),
        (
            4.78,
            "University labs",
            "Model access, batch experiments and reproducible student projects.",
        ),
        (
            8.81,
            "Organizations",
            "Controlled inference for internal document and assistant workflows.",
        ),
    ]:
        card(s, x, 3.05, 3.77, title, body)
    text(
        s,
        0.8,
        6.08,
        11.8,
        0.45,
        "Pilot selection: one urgent task, one supported model, measured acceptance criteria.",
        19,
        BLUE,
    )

    s = slide(
        prs,
        "Proposed capacity product",
        "A model is placed across devices.",
        "Each worker holds stages; a request traverses them in order.",
        "Concept only. Fit depends on tensors, KV cache, activations, temporary buffers and "
        "startup RAM. No pooled capacity or speedup result is claimed.",
    )
    for x, name, body in [
        (1.0, "Laptop A", "First model stages"),
        (5.0, "Laptop B", "Middle stages"),
        (9.0, "Laptop C", "Final stages"),
    ]:
        card(s, x, 3.05, 3.25, name, body, PALE, 1.9)
    text(s, 4.35, 3.65, 0.5, 0.65, "→", 30, BLUE)
    text(s, 8.35, 3.65, 0.5, 0.65, "→", 30, BLUE)
    text(
        s,
        1.0,
        5.35,
        11.3,
        1.0,
        "Capacity and speed are separate outcomes. Network latency, stage balance and runtime headroom must be measured.",
        23,
    )

    s = slide(
        prs,
        "Demonstrated",
        "Real inference, on this computer.",
        "The browser streams a checkpoint response through an authenticated API and two layer workers.",
        "Sources: LAUNCH_DEMO.md, TEAM_ACCOUNTS.md, launch-team-accounts.json, "
        "launch-selective-bundle.json, launch-selective-loading.json. "
        "SmolLM2 CPU workers hold layers 0–14 and 15–29. Separate GPU checks use two processes "
        "sharing the same RTX 5060 Laptop GPU.",
    )
    card(
        s,
        0.75,
        3.05,
        5.77,
        "One physical host",
        "Coordinator + two workers\nCPU preview; separate shared-GPU checks\nPinned models and real HTTP/gRPC",
        h=3.1,
    )
    card(
        s,
        6.8,
        3.05,
        5.77,
        "Visible working flow",
        "Credential entry and browser streaming\nPersonal chats and explicit sharing\nWorker health and assigned layers\nOwned-process cleanup on shutdown",
        PALE,
        3.1,
    )

    s = slide(
        prs,
        "Demonstrated reliability",
        "Failures have explicit behavior.",
        "Installed-package checks cover real local and two-worker serving on Windows and Ubuntu.",
        "Installed-package CI 52734036137 passed both OSes at e55a9112. These scoped checks "
        "are not production certification. See launch validation JSON records.",
    )
    four_cards(
        s,
        [
            ("Incomplete pipeline", "HTTP 503 before a response stream opens."),
            ("Authentication and TLS", "Role, credential and certificate refusal checks."),
            ("Concurrent streams", "JSON/SSE agreement and disconnect cleanup."),
            ("Worker restart", "Controlled restart restores the same greedy answer."),
        ],
    )

    s = slide(
        prs,
        "Bounded GPU observation",
        "A short reliability probe, with limits.",
        "Qwen2.5-0.5B-Instruct · float32 · two workers on one RTX 5060 Laptop GPU",
        "Source: launch-gpu-resources.json. Four clients, fixed Paris prompt, max_tokens 32, "
        "HTTPS and worker TLS. 175 accepted, zero rate-limited, 183.359 seconds. Median "
        "4.172 s; p95 4.734 s; max 5.234 s. Latency includes queueing.",
    )
    for x, number, label in [
        (1.0, "175", "accepted requests"),
        (5.0, "183 s", "observed duration"),
        (9.0, "4.734 s", "p95 request latency"),
    ]:
        text(s, x, 3.15, 3.6, 1.0, number, 49, BLUE, True)
        text(s, x, 4.32, 3.4, 0.6, label, 21, MUTED)
    rect(s, 0.8, 5.35, 11.7, 1.15, PALE)
    text(
        s,
        1.04,
        5.56,
        11.15,
        0.85,
        "Fixed short prompt and four clients. This does not establish saturation, long-term reliability or production capacity.",
        21,
    )

    s = slide(
        prs,
        "Measured loading improvement",
        "Load a stage without the full model.",
        "Isolated installed-wheel Qwen CPU runs; same retained stage storage in both paths.",
        "Source: launch-selective-loading.json. Approximate peak process RSS includes imports. "
        "Fresh sequential processes, first/last stages, float32; cache/order affect timing. "
        "Nonlayer tensors remain; explicit quantization and unsupported formats/architectures "
        "retain full-loader fallback. No speedup or concurrent-capacity claim.",
    )
    for y, label, value, width, color in [
        (3.05, "Full checkpoint + extract", "3.17 GiB", 6.34, MUTED),
        (4.2, "Selective stage load", "2.17 GiB", 4.34, BLUE),
    ]:
        text(s, 0.8, y, 3.7, 0.55, label, 22, color)
        rect(s, 4.8, y, width, 0.62, color)
        text(s, 5.08 + width, y + 0.03, 1.2, 0.4, value, 18, color, True)
    text(
        s,
        0.8,
        5.5,
        11.7,
        0.95,
        "Single-process observations, including imports. Concurrent pool capacity and startup memory on independent devices remain unproven.",
        22,
    )

    s = slide(
        prs,
        "Implemented access controls and trust limits",
        "Private chats need clear trust boundaries.",
        "App permissions separate people. Machine and identity administrators remain trusted.",
        "PRIVACY_MODEL.md, TEAM_ACCOUNTS.md, launch-team-accounts.json. Invite-only "
        "accounts and owner/viewer/editor ACLs pass source, installed-wheel and real browser/"
        "API-restart checks on one computer. Service keys cannot open personal histories. "
        "Identity administrators can issue replacement invitations for another person. "
        "History is plaintext SQLite; sessions use tab sessionStorage. Ordinary workers "
        "do not hide computation from host administrators. Confidential execution remains "
        "unvalidated. Hosted confirmation must match the account feature's own commit.",
    )
    rows = [
        ("Other app users", "Owner-only chats; explicit viewer/editor sharing", "DEMONSTRATED"),
        ("Network observers", "HTTPS and worker-TLS verifier checks", "DEMONSTRATED"),
        ("Machine / identity admins", "Trusted hosts and account-recovery administrators", "LIMIT"),
        ("Untrusted GPU lenders", "Protected execution and attestation", "RESEARCH"),
    ]
    for i, (actor, control, status) in enumerate(rows):
        y = 2.95 + i * 0.83
        rect(s, 0.75, y, 11.83, 0.7, WHITE if i % 2 == 0 else PALE)
        text(s, 0.95, y + 0.17, 2.7, 0.38, actor, 16, INK, True)
        text(s, 3.75, y + 0.17, 6.5, 0.4, control, 18, MUTED)
        text(s, 10.7, y + 0.2, 1.7, 0.35, status, 12, GREEN if i < 2 else AMBER, True)

    s = slide(
        prs,
        "Application progress and roadmap",
        "One product, four essential controls.",
        "Personal and shared text chats work in the preview. Broader product controls remain open.",
        "PRODUCT_ROADMAP.md, PRIVACY_MODEL.md, API_KEYS.md. Admin key creation/list/revocation "
        "now uses durable salted verification records by default, with optional expiry and "
        "restart/revocation checks. TEAM_ACCOUNTS.md and launch-team-accounts.json cover "
        "personal/shared chats. Retention, documents, user-owned keys, workspace/model scopes "
        "and resource-owner controls remain open. Existing quota estimates are not billing proof.",
    )
    four_cards(
        s,
        [
            ("Now: personal chats", "Invite-only accounts and saved server history."),
            ("Now: deliberate sharing", "Owner-controlled viewer/editor permissions."),
            ("Next: scoped user keys", "Durable service keys work; member scopes remain."),
            ("Next: resource controls", "Pause lending, reserve capacity and drain safely."),
        ],
    )

    s = slide(
        prs,
        "Training roadmap",
        "Start with adapters. Prove the whole loop.",
        "Training is a separate execution and memory problem from serving a forward pass.",
        "PEFT LoRA freezes base weights; base-model/runtime memory still matters. Existing "
        "training/federated components are not end-to-end launch proof. PRODUCT_ROADMAP.md "
        "links the Hugging Face PEFT and PyTorch FSDP2 primary references.",
    )
    card(
        s,
        0.75,
        3.05,
        3.77,
        "1  LoRA workflow",
        "Train on one suitable device. Save, reload, evaluate and serve the adapter.",
        PALE,
    )
    card(
        s,
        4.78,
        3.05,
        3.77,
        "2  Independent jobs",
        "Schedule trials or adapters across devices that each fit the task.",
    )
    card(
        s,
        8.81,
        3.05,
        3.77,
        "3  Research tracks",
        "Model-parallel training and federated adaptation need distinct validation.",
    )
    text(
        s,
        0.8,
        6.08,
        11.8,
        0.45,
        "Full pretraining and a public GPU marketplace stay outside the first launch.",
        19,
        BLUE,
    )

    s = slide(
        prs,
        "Delivery gates",
        "The next proof is physical capacity.",
        "Only this computer is currently available. Local workers cannot replace the next hardware test.",
        "LAUNCH_READINESS.md, PRODUCT_ROADMAP.md. Declare the single-device configuration "
        "and pooled setup, model/dtype/revision, offload baseline, context, concurrency, "
        "startup/steady RAM/VRAM, link conditions, quality, latency and failures in advance.",
    )
    rows = [
        ("01", "Engineering preview", "Real packaged inference, browser and evidence", GREEN),
        ("02", "Two physical machines", "Fit a declared job that exceeds one device", BLUE),
        ("03", "Private pilot", "Scoped keys, resource controls and a useful workflow", MUTED),
        ("04", "Commercial delivery", "Independent reproduction, updates and operations", MUTED),
    ]
    for i, (num, name, body, color) in enumerate(rows):
        y = 2.92 + i * 0.86
        text(s, 0.85, y, 0.6, 0.5, num, 24, color, True)
        text(s, 1.65, y, 3.7, 0.5, name, 24, color, True)
        text(s, 5.6, y + 0.06, 6.7, 0.55, body, 19)

    s = slide(
        prs,
        "Pilot proposal",
        "Bring one real task and two machines.",
        "Agree on quality, capacity, latency and trust requirements before the experiment.",
        "Proposed ask, not an existing pilot/contract. Quality is unproven. Fictional triage: "
        "SmolLM2 0/6, Qwen 3/6; Qwen matches its direct baseline. Both fail the illustrative gate.",
        True,
    )
    text(
        s,
        0.85,
        3.12,
        6.1,
        2.8,
        "We provide\nA reproducible preview, measurement tools and a scoped engineering plan.",
        29,
        WHITE,
        True,
    )
    text(
        s,
        7.35,
        3.12,
        5.0,
        2.8,
        "We need to learn\nDoes pooling unblock useful work, with acceptable privacy and effort?",
        29,
        PALE,
        True,
    )
    text(
        s,
        0.85,
        6.12,
        11.5,
        0.42,
        "Customer adoption, revenue, savings and endorsements remain unverified.",
        18,
        PALE,
    )

    s = slide(
        prs,
        "Evidence appendix",
        "Every claim has a scope.",
        "Use the repository records and exact tested revision when presenting.",
        "Primary sources: https://docs.pytorch.org/docs/2.16/distributed/pipelining.html ; "
        "https://huggingface.co/docs/peft/package_reference/lora ; "
        "https://docs.nvidia.com/confidential-computing/virtual-machines/threat-model ; "
        "https://github.com/bigscience-workshop/petals ; "
        "https://github.com/exo-explore/exo/blob/main/README.md ; "
        "https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md . "
        "Full research and source audit references: PRODUCT_ROADMAP.md.",
    )
    rows = [
        ("Run the preview and team chats", "docs/LAUNCH_DEMO.md · docs/TEAM_ACCOUNTS.md"),
        (
            "Reliability and remaining gates",
            "docs/LAUNCH_READINESS.md · docs/validation/launch-*.json",
        ),
        ("GPU and loading evidence", "launch-gpu-resources.json · launch-selective-loading.json"),
        ("Product and privacy design", "docs/PRODUCT_ROADMAP.md · docs/PRIVACY_MODEL.md"),
        ("Known quality limits", "docs/EVALUATION.md · launch-evaluation*.json"),
    ]
    for i, (name, path) in enumerate(rows):
        y = 2.98 + i * 0.65
        text(s, 0.85, y, 4.3, 0.45, name, 20, INK, True)
        text(s, 5.25, y + 0.04, 7.2, 0.4, path, 17, MUTED)
    text(
        s,
        0.85,
        6.38,
        11.6,
        0.3,
        "Primary research links are in speaker notes and PRODUCT_ROADMAP.md.",
        13,
        BLUE,
    )
    if len(prs.slides) != TOTAL:
        raise ValueError("Slide count and footer count differ")
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    return out


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/DistLLM-Pitch-Deck.pptx")
    result = build(dest)
    print(f"Wrote {result} ({result.stat().st_size:,} bytes, {TOTAL} slides)")
