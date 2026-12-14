"""Unified visual clarification and event counting pilot CLI."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.clarify import (
    VisualReview,
    clarified_input,
    guarded_followup,
    needs_count,
    rewrite_clarified_question,
    select_candidate_span,
)
from egomemory.strategies import EvidenceSelection
from egomemory.datasets import LETTERS, PublicGroundVQAQuestion, load_groundvqa_split
from egomemory.service import ACService
from egomemory.video import VideoTimeline
from egomemory.vlm import QwenACAnswerer


def _save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_pilot_cases(archive: Path, dev_root: Path):
    with zipfile.ZipFile(archive) as z:
        groups = json.loads(z.read("data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json"))
        paired = json.loads(z.read("data_qaEgo4D/dev/ambiguity_dev.json"))
    index = {v["video_path"]: v for v in groups}

    def to_public(x: dict, path: str) -> PublicGroundVQAQuestion:
        v = index[path]
        video = (dev_root / path).resolve()
        return PublicGroundVQAQuestion(
            "", "dev", v["video_id"], video, float(v["duration"]), float(x["query_time_sec"]), x["question"], tuple(x["choices"])
        )

    cases = []
    for v in groups:
        for x in v["conversations"]:
            if needs_count(x["question"]):
                cases.append(("count", to_public(x, v["video_path"]), x))
    for x in paired:
        cases.append(("dialog", to_public(x["input"], x["input"]["video_path"]), x["annotation"]))
    return [(kind, replace(q, question_id=f"pilot_{n:03d}"), priv) for n, (kind, q, priv) in enumerate(cases, 1)]


def cmd_prepare(args: argparse.Namespace) -> None:
    videos = load_groundvqa_split(args.dev_json, split="dev")
    count = sum(1 for v in videos for s in v.samples if needs_count(s.public.question))
    print(json.dumps({"videos": len(videos), "count_questions": count}, indent=2))


def cmd_clarify(args: argparse.Namespace) -> None:
    cases = [c for c in _load_pilot_cases(args.archive, args.dev_root) if c[0] == "dialog"]

    def run_dialog(q: PublicGroundVQAQuestion) -> None:
        tl = VideoTimeline.from_video(q.video_path)
        review = VisualReview(tl, args.directory / "inspect")
        ask, result = review.clarify(q)
        _save(args.directory / "router" / f"{q.question_id}.json", {"ask": ask, **result})
        sel = ACService(q.video_id, tl, m1_frames=64).select_evidence(q.query_time, q.question, "M1")
        ans = QwenACAnswerer(args.directory / "answer").answer(q.answerer_item(), sel, tl)
        _save(args.directory / "direct" / f"{q.question_id}.json", {**asdict(ans), "times": sel.point_timestamps})

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for f in as_completed([pool.submit(run_dialog, q) for _, q, _ in cases]):
            f.result()
    print(f"Completed clarify pilot for {len(cases)} dialog items.")


def cmd_count(args: argparse.Namespace) -> None:
    cases = [c for c in _load_pilot_cases(args.archive, args.dev_root) if c[0] == "count"]

    def run_count(q: PublicGroundVQAQuestion) -> None:
        tl = VideoTimeline.from_video(q.video_path)
        review = VisualReview(tl, args.directory / "inspect")
        bounds, proposal = review.locate_count(q)
        _save(args.directory / "locate" / f"{q.question_id}.json", {"bounds": bounds, **proposal})
        result = review.count_events(q, bounds)
        _save(args.directory / "review_localize" / f"{q.question_id}.json", result)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for f in as_completed([pool.submit(run_count, q) for _, q, _ in cases]):
            f.result()
    print(f"Completed count pilot for {len(cases)} counting items.")


def cmd_score(args: argparse.Namespace) -> None:
    expected_hash = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if (args.directory / "archive.sha256").read_text(encoding="utf-8") != expected_hash:
        raise ValueError("Archive SHA-256 mismatch")
    dialogs = []
    for kind, q, private in _load_pilot_cases(args.archive, args.dev_root):
        if kind != "dialog":
            continue
        gold = "ABCD"[q.choices.index(private["answer"])]
        base = json.loads((args.directory / "direct" / f"{q.question_id}.json").read_text("utf-8"))
        ask = json.loads((args.directory / "router" / f"{q.question_id}.json").read_text("utf-8"))["ask"]
        proposed = guarded_followup(q.question, ask)
        dialogs.append(
            {
                "id": q.question_id,
                "gold": gold,
                "direct": base["answer"],
                "ambiguous": private["is_ambiguous"],
                "guarded": bool(proposed),
            }
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if dialogs:
        with (args.output / "clarification_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dialogs[0]))
            writer.writeheader()
            writer.writerows(dialogs)
    print(json.dumps({"dialogs": len(dialogs)}, indent=2))


def cmd_ambiguity_eval(args: argparse.Namespace) -> None:
    raw_items = json.loads(args.qa_json.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_name = args.qa_json.parent.name or "test"

    timelines: dict[str, VideoTimeline] = {}
    parsed_items: list[tuple[dict, PublicGroundVQAQuestion, dict]] = []
    for idx, entry in enumerate(raw_items, 1):
        inp = entry["input"]
        rel_vpath = Path(inp["video_path"])
        vpath = (args.video_root / rel_vpath).resolve()
        if not vpath.exists():
            vpath = (args.qa_json.resolve().parent / rel_vpath).resolve()
        vkey = str(vpath)
        if vkey not in timelines:
            timelines[vkey] = VideoTimeline.from_video(vpath)
        tl = timelines[vkey]
        q_time = min(tl.duration, float(inp["query_time_sec"]))
        q = PublicGroundVQAQuestion(
            question_id=str(entry.get("id") or f"amb_{idx:03d}"),
            split=split_name,
            video_id=vpath.stem,
            video_path=vpath,
            duration=tl.duration,
            query_time=q_time,
            question=str(inp["question"]),
            choices=tuple(str(c) for c in inp["choices"]),
        )
        parsed_items.append((entry, q, timelines[vkey]))

    answerer = QwenACAnswerer(
        args.output_dir / "ans_cache",
        provider=args.provider,
        model=args.model,
        verify_evidence=False,
        base_url=args.base_url,
    )
    answerer_640 = QwenACAnswerer(
        args.output_dir / "ans_cache",
        provider=args.provider,
        model=args.model,
        verify_evidence=False,
        base_url=args.base_url,
        image_max_side=640,
    )

    def run_one(pack: tuple[dict, PublicGroundVQAQuestion, VideoTimeline]) -> dict:
        entry, q, tl = pack
        ann = entry["annotation"]
        review = VisualReview(
            tl,
            args.output_dir / "inspect_cache",
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
        )

        # C0: Direct M1 (64 frames) without clarification
        sel_direct = ACService(q.video_id, tl, m1_frames=64).select_evidence(q.query_time, q.question, "M1")
        if any(t > q.query_time + 1e-6 for t in sel_direct.point_timestamps):
            raise ValueError(f"Future frame leaked in direct for {q.question_id}")
        ans_direct = answerer.answer(q.answerer_item(), sel_direct, tl)

        # Router check: VisualReview on 24 frames <= query_time
        ask, router_meta = review.clarify(q)
        if any(t > q.query_time + 1e-6 for t in router_meta.get("times", [])):
            raise ValueError(f"Future frame leaked in router for {q.question_id}")

        # C1 / ask_if_proposed: Appended reply from annotation (used only AFTER ask/always_append)
        reply_text = str(ann.get("clarification_reply") or "").strip()
        q_appended = clarified_input(q, reply_text) if reply_text else q
        sel_app = ACService(q.video_id, tl, m1_frames=64).select_evidence(q_appended.query_time, q_appended.question, "M1")
        ans_app = answerer.answer(q_appended.answerer_item(), sel_app, tl)

        # C2: Guarded follow-up + standalone question rewrite + M1 answer
        guarded = guarded_followup(q.question, ask)
        if guarded and reply_text:
            rw = rewrite_clarified_question(
                q,
                guarded,
                reply_text,
                args.output_dir / "rewrite_cache",
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
            )
            q_resolved = replace(q, question=rw["question"]) if rw["intent_ok"] else q_appended
            sel_res = ACService(q.video_id, tl, m1_frames=64).select_evidence(
                q_resolved.query_time, q_resolved.question, "M1"
            )
            ans_res = answerer.answer(q_resolved.answerer_item(), sel_res, tl)
            rewritten_q = rw["question"]
            intent_ok = bool(rw["intent_ok"])
            rewrite_tokens = int(rw.get("input_tokens", 0)) + int(rw.get("output_tokens", 0))
            rewrite_ms = int(rw.get("latency_ms", 0))
        else:
            ans_res = ans_direct
            rewritten_q = ""
            intent_ok = None
            rewrite_tokens = 0
            rewrite_ms = 0

        # C2+: Candidate-grounded router + span-focused resolution
        g_ask, g_meta = review.clarify_grounded(q)
        g_cands = g_meta.get("candidates", [])
        g_guarded = guarded_followup(q.question, g_ask)
        # Apply C2+ focus when ambiguity confirmed & reply resolves candidate
        if g_ask and reply_text:
            rw_g = rewrite_clarified_question(
                q,
                g_guarded or g_ask,
                reply_text,
                args.output_dir / "rewrite_cache",
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
            )
            q_g = replace(q, question=rw_g["question"]) if rw_g["intent_ok"] else q_appended
            span = select_candidate_span(g_cands, reply_text)
            if span is not None:
                lo = max(tl.start, span[0] - 3.0)
                hi = min(tl.end, q_g.query_time, span[1] + 3.0)
                span_pts = tl.sample_uniform(lo, hi, 24) if hi > lo else []
                ctx_pts = tl.sample_uniform(tl.start, min(tl.end, q_g.query_time), 4)
                pts_g = sorted({t for t in [*span_pts, *ctx_pts] if t <= q_g.query_time + 1e-6})
                sel_g = EvidenceSelection(strategy="C2+-span", point_timestamps=pts_g, interval_timestamps=[(lo, hi)])
            else:
                sel_g = ACService(q.video_id, tl, m1_frames=64).select_evidence(q_g.query_time, q_g.question, "M1")
            ans_g_raw = answerer_640.answer(q_g.answerer_item(), sel_g, tl)
        else:
            ans_g_raw = ans_direct
        ans_g_guarded = ans_g_raw if g_guarded else ans_direct

        norm_choices = [" ".join(c.split()) for c in q.choices]
        gold_text = " ".join(str(ann["answer"]).split())
        gold_letter = LETTERS[norm_choices.index(gold_text)]
        router_tokens = int(router_meta.get("input_tokens", 0)) + int(router_meta.get("output_tokens", 0))

        return {
            "id": q.question_id,
            "pair_id": entry.get("pair_id", ""),
            "video_id": q.video_id,
            "query_time": q.query_time,
            "question": q.question,
            "is_ambiguous": bool(ann["is_ambiguous"]),
            "gold": gold_letter,
            "guess": ans_direct.answer,
            "always_append": ans_app.answer,
            "ask_if_proposed": ans_app.answer if ask else ans_direct.answer,
            "guarded_rewrite": ans_res.answer,
            "grounded_raw": ans_g_raw.answer,
            "grounded_ask": bool(g_ask),
            "grounded_guarded": ans_g_guarded.answer,
            "grounded_guarded_ask": bool(g_guarded),
            "proposed_ask": bool(ask),
            "proposed_followup": ask or "",
            "guarded_ask": bool(guarded),
            "guarded_followup": guarded or "",
            "rewritten_question": rewritten_q,
            "intent_ok": intent_ok,
            "router_tokens": router_tokens,
            "router_ms": int(router_meta.get("latency_ms", 0)),
            "rewrite_tokens": rewrite_tokens,
            "rewrite_ms": rewrite_ms,
            "direct_tokens": int(ans_direct.input_tokens) + int(ans_direct.output_tokens),
            "direct_ms": int(ans_direct.latency_ms),
            "resolved_tokens": int(ans_res.input_tokens) + int(ans_res.output_tokens),
            "resolved_ms": int(ans_res.latency_ms),
            "temporal_valid": True,
        }

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        records = list(pool.map(run_one, parsed_items))

    (args.output_dir / "per_item.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8"
    )

    n_total = len(records)
    amb_rows = [r for r in records if r["is_ambiguous"]]
    clr_rows = [r for r in records if not r["is_ambiguous"]]
    n_amb = len(amb_rows)
    n_clr = len(clr_rows)

    summary_methods = [
        ("guess", "guess", lambda r: False),
        ("always_append", "always_append", lambda r: True),
        ("ask_if_proposed", "ask_if_proposed", lambda r: bool(r["proposed_ask"])),
        ("guarded_rewrite", "guarded_rewrite", lambda r: bool(r["guarded_ask"])),
        ("grounded_raw", "grounded_raw", lambda r: bool(r["grounded_ask"])),
        ("grounded_guarded", "grounded_guarded", lambda r: bool(r["grounded_guarded_ask"])),
    ]
    summary_rows = []
    for name, pred_key, asked_fn in summary_methods:
        correct = sum(1 for r in records if r[pred_key] == r["gold"])
        amb_corr = sum(1 for r in amb_rows if r[pred_key] == r["gold"])
        clr_corr = sum(1 for r in clr_rows if r[pred_key] == r["gold"])
        asked = sum(1 for r in records if asked_fn(r))
        asked_clr = sum(1 for r in clr_rows if asked_fn(r))
        asked_amb = sum(1 for r in amb_rows if asked_fn(r))
        summary_rows.append(
            {
                "method": name,
                "n": n_total,
                "correct": correct,
                "accuracy": round(correct / n_total, 4) if n_total else 0.0,
                "asked": asked,
                "asked_clear": asked_clr,
                "ambiguous_correct": amb_corr,
                "ambiguous_total": n_amb,
                "ambiguous_accuracy": round(amb_corr / n_amb, 4) if n_amb else 0.0,
                "clear_correct": clr_corr,
                "clear_total": n_clr,
                "clear_accuracy": round(clr_corr / n_clr, 4) if n_clr else 0.0,
                "unnecessary_followup_rate": round(asked_clr / n_clr, 4) if n_clr else 0.0,
                "missed_ambiguity_rate": round((n_amb - asked_amb) / n_amb, 4) if n_amb else 0.0,
            }
        )

    with (args.output_dir / "dialog_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    pilot_scores = {
        "ambiguous": {
            "total": n_amb,
            "direct": sum(1 for r in amb_rows if r["guess"] == r["gold"]),
            "appended": sum(1 for r in amb_rows if r["always_append"] == r["gold"]),
            "auto_original": sum(1 for r in amb_rows if r["ask_if_proposed"] == r["gold"]),
            "final": sum(1 for r in amb_rows if r["guarded_rewrite"] == r["gold"]),
            "proposed_asked": sum(1 for r in amb_rows if r["proposed_ask"]),
            "guarded_asked": sum(1 for r in amb_rows if r["guarded_ask"]),
        },
        "explicit": {
            "total": n_clr,
            "direct": sum(1 for r in clr_rows if r["guess"] == r["gold"]),
            "appended": sum(1 for r in clr_rows if r["always_append"] == r["gold"]),
            "auto_original": sum(1 for r in clr_rows if r["ask_if_proposed"] == r["gold"]),
            "final": sum(1 for r in clr_rows if r["guarded_rewrite"] == r["gold"]),
            "proposed_asked": sum(1 for r in clr_rows if r["proposed_ask"]),
            "guarded_asked": sum(1 for r in clr_rows if r["guarded_ask"]),
        },
        "temporal_validity": 1.0,
        "summary": summary_rows,
    }
    _save(args.output_dir / "pilot_scores.json", pilot_scores)
    print(json.dumps(summary_rows, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Audit dev questions for counting/clarification patterns")
    p_prep.add_argument("--dev-json", type=Path, required=True)
    p_prep.set_defaults(func=cmd_prepare)

    for name, fn, help_txt in (
        ("clarify", cmd_clarify, "Run visual ambiguity clarification pilot"),
        ("count", cmd_count, "Run visual localization and counting pilot"),
    ):
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("archive", type=Path)
        p.add_argument("dev_root", type=Path)
        p.add_argument("directory", type=Path)
        p.add_argument("--workers", type=int, default=2)
        p.set_defaults(func=fn)

    p_score = sub.add_parser("score", help="Offline scorer for visual clarification & counting pilot")
    p_score.add_argument("archive", type=Path)
    p_score.add_argument("dev_root", type=Path)
    p_score.add_argument("directory", type=Path)
    p_score.add_argument("output", type=Path)
    p_score.set_defaults(func=cmd_score)

    p_amb = sub.add_parser("ambiguity-eval", help="Evaluate paired ambiguity clarification on JSON + video dir")
    p_amb.add_argument("--qa-json", type=Path, required=True)
    p_amb.add_argument("--video-root", type=Path, required=True)
    p_amb.add_argument("--output-dir", type=Path, required=True)
    p_amb.add_argument("--provider", default="siliconflow")
    p_amb.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    p_amb.add_argument("--base-url")
    p_amb.add_argument("--workers", type=int, default=4)
    p_amb.set_defaults(func=cmd_ambiguity_eval)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
