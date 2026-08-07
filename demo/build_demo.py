"""Build the self-contained CoRAG reasoning-trace demo page.

Reads cached CoRAG-ablation artifacts (no model, no Ollama, no vector store) and
inlines a trimmed payload into demo/template.html, producing demo/index.html.

Usage (from the repo root):
    python demo/build_demo.py
    python demo/build_demo.py --cache-test <dir> --cache-dev <dir> --out <file>

Only the fields the page actually renders are kept: the raw artifacts carry
llm_logs (~97 KB/claim) and evidences (~35 KB/claim), which would bloat the page
by two orders of magnitude for data it never shows.
"""

import argparse
import json
import sys
from pathlib import Path

NEI = "Not Enough Information"

REPO = Path(__file__).resolve().parent.parent
ABLATION = REPO / "data" / "corag_ablation" / "Qwen 3.5 35B Ollama"
DEFAULT_TEST = ABLATION / "test_set" / "final_run_3" / "json_artifacts_top_5_steps_5"
DEFAULT_DEV = ABLATION / "dev_set" / "final_run_3" / "json_artifacts_top_5_steps_5"

STEP_KEYS = ("question", "answer", "stance", "stance_explanation", "stance_confidence")

TITLE_PREFIX = "Klaim Teks:"
CONTENT_PREFIX = "Konten Klaim:"
CAPTION_PREFIX = "Deskripsi Visual Klaim:"


def split_claim(text_claim):
    """Split 'Klaim Teks: <title>\\nKonten Klaim: <content>' into its two parts."""
    raw = (text_claim or "").strip()
    if raw.startswith(TITLE_PREFIX):
        raw = raw[len(TITLE_PREFIX):]
    title, _, rest = raw.partition(CONTENT_PREFIX)
    return title.strip(), rest.strip()


def strip_caption(caption):
    cap = (caption or "").strip()
    if cap.startswith(CAPTION_PREFIX):
        cap = cap[len(CAPTION_PREFIX):]
    return cap.strip()


def build_row(d):
    """Trim one artifact to what the page renders, plus derived fields."""
    evals = d.get("QA_length_ablation_evals") or {}
    steps = d.get("full_generated_steps") or []
    total = d.get("total_step_count") or len(steps)

    # The model's own stopping point: first turn where no follow-up was needed.
    # The ablation run kept going anyway (DISABLE_EARLY_STOPPING=True), which is
    # what makes the per-depth comparison below possible.
    stop = d.get("LLM_stop_step") or total

    by_depth = []
    for k in range(1, total + 1):
        if f"pred_label_step_{k}" not in evals:
            continue
        by_depth.append({
            "k": k,
            "pred": evals.get(f"pred_label_step_{k}"),
            "expl": evals.get(f"explanation_step_{k}"),
            "conf": evals.get(f"pred_label_step_{k}_confidence"),
            "majority_stance": evals.get(f"majority_stance_step_{k}"),
        })

    title, content = split_claim(d.get("text_claim"))
    gold = d.get("binary_label")
    dynamic_pred = evals.get(f"pred_label_step_{stop}")

    return {
        "id": d.get("id"),
        "date": d.get("date"),
        "title": title,
        "content": content,
        "caption": strip_caption(d.get("claim_image_caption")),
        "binary_label": gold,
        "true_label": d.get("true_label"),
        "stop_step": stop,
        "total_step_count": total,
        "followUpNeededList": d.get("followUpNeededList") or [],
        "full_generated_steps": [{k: s.get(k) for k in STEP_KEYS} for s in steps],
        "by_depth": by_depth,
        "dynamic_pred": dynamic_pred,
        "dynamic_expl": evals.get(f"explanation_step_{stop}"),
        "dynamic_conf": evals.get(f"pred_label_step_{stop}_confidence"),
        # Gold is only Supported/Refuted, so a NEI prediction is always incorrect.
        "is_correct": dynamic_pred == gold,
    }


def load_split(cache_dir):
    files = sorted(cache_dir.glob("*.json"), key=lambda p: int(p.stem))
    if not files:
        sys.exit(f"error: no artifacts found in {cache_dir}")

    rows = [build_row(json.loads(f.read_text(encoding="utf-8"))) for f in files]
    rows.sort(key=lambda r: r["id"])
    correct = sum(1 for r in rows if r["is_correct"])
    return {
        "rows": rows,
        "count": len(rows),
        "correct": correct,
        "accuracy_pct": round(100 * correct / len(rows), 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-test", type=Path, default=DEFAULT_TEST)
    ap.add_argument("--cache-dev", type=Path, default=DEFAULT_DEV)
    ap.add_argument("--template", type=Path, default=Path(__file__).with_name("template.html"))
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("index.html"))
    args = ap.parse_args()

    payload = {"test": load_split(args.cache_test), "dev": load_split(args.cache_dev)}

    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # A literal </script> inside the payload would close the tag early.
    blob = blob.replace("</", "<\\/")

    template = args.template.read_text(encoding="utf-8")
    if "/*__DATA__*/" not in template:
        sys.exit(f"error: placeholder /*__DATA__*/ not found in {args.template}")

    args.out.write_text(template.replace("/*__DATA__*/", blob), encoding="utf-8")

    for name in ("test", "dev"):
        m = payload[name]
        print(f"  {name:5} {m['count']:>4} claims  "
              f"{m['correct']:>4}/{m['count']} correct = {m['accuracy_pct']}%")
    print(f"\nwrote {args.out.relative_to(REPO)} "
          f"({args.out.stat().st_size / 1048576:.2f} MB, self-contained)")


if __name__ == "__main__":
    main()
