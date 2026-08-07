"""Build the self-contained CoRAG reasoning-trace demo page.

Reads cached CoRAG-ablation artifacts (no model, no Ollama, no vector store) and
inlines a trimmed payload into demo/template.html, producing demo/index.html.

Usage (from the repo root):
    python demo/build_demo.py
    python demo/build_demo.py --no-thumbs          # skip image generation
    python demo/build_demo.py --force-thumbs       # regenerate existing thumbs
    python demo/build_demo.py --cache-test <dir> --cache-dev <dir> --out <file>

Only the fields the page actually renders are kept: the raw artifacts carry
llm_logs (~97 KB/claim) and evidences (~35 KB/claim), which would bloat the page
by two orders of magnitude for data it never shows.

Claim images are emitted as JPEG thumbnails into demo/thumbs/ and referenced by
relative path, so the page itself stays small and only loads the image being
viewed. The originals in data/images/ average 361 KB (149 MB for all 423) and
are git-ignored, so they cannot be relied on to exist.

The folder is deliberately named "thumbs" and not "images": .gitignore carries a
bare `images` rule matching any directory of that name at any depth, and git
cannot re-include files underneath an excluded directory.
"""

import argparse
import json
import sys
from pathlib import Path

# Widest edge and JPEG quality for claim thumbnails. Claim images are mostly
# social-media screenshots whose overlaid text has to stay legible, so this is
# kept generous; 640px/q75 averages ~49 KB.
THUMB_WIDTH = 640
THUMB_QUALITY = 75
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG", ".webp", ".gif")

NEI = "Not Enough Information"

REPO = Path(__file__).resolve().parent.parent
ABLATION = REPO / "data" / "corag_ablation" / "Qwen 3.5 35B Ollama"
DEFAULT_TEST = ABLATION / "test_set" / "final_run_3" / "json_artifacts_top_5_steps_5"
DEFAULT_DEV = ABLATION / "dev_set" / "final_run_3" / "json_artifacts_top_5_steps_5"
CLAIM_IMAGE_DIR = REPO / "data" / "images" / "picture-1"
THUMB_DIR = Path(__file__).with_name("thumbs")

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


def find_claim_image(claim_id, source_dir):
    """Locate the original claim image; extension varies across the corpus."""
    for ext in IMAGE_EXTS:
        p = source_dir / f"{claim_id}_picture1{ext}"
        if p.exists():
            return p
    return None


def make_thumbs(rows, source_dir, out_dir, force=False):
    """Write a JPEG thumbnail per claim; returns {claim_id: relative_href}.

    Existing thumbs are reused unless force=True, so rebuilds are fast.
    """
    try:
        from PIL import Image
    except ImportError:
        print("  ! Pillow not installed - skipping thumbnails "
              "(pip install Pillow, or pass --no-thumbs to silence)", file=sys.stderr)
        return {}

    if not source_dir.is_dir():
        print(f"  ! {source_dir} not found - skipping thumbnails", file=sys.stderr)
        return {}

    out_dir.mkdir(parents=True, exist_ok=True)
    hrefs, made, reused, missing, total = {}, 0, 0, [], 0

    for r in rows:
        cid = r["id"]
        dest = out_dir / f"{cid}.jpg"
        if dest.exists() and not force:
            hrefs[cid] = f"{out_dir.name}/{dest.name}"
            reused += 1
            total += dest.stat().st_size
            continue

        src = find_claim_image(cid, source_dir)
        if src is None:
            missing.append(cid)
            continue
        try:
            im = Image.open(src)
            if im.mode in ("RGBA", "P", "LA"):
                im = im.convert("RGB")
            # Cap width only; claim screenshots are often very tall.
            im.thumbnail((THUMB_WIDTH, THUMB_WIDTH * 6), Image.LANCZOS)
            im.save(dest, "JPEG", quality=THUMB_QUALITY, optimize=True, progressive=True)
        except Exception as exc:  # a corrupt source must not kill the build
            print(f"  ! claim {cid}: {type(exc).__name__}: {exc}", file=sys.stderr)
            missing.append(cid)
            continue

        hrefs[cid] = f"{out_dir.name}/{dest.name}"
        made += 1
        total += dest.stat().st_size

    print(f"  thumbs {len(hrefs):>4} ({made} new, {reused} reused)"
          f"  {total / 1048576:.1f} MB in {out_dir.name}/"
          + (f"  [{len(missing)} missing]" if missing else ""))
    if missing:
        print(f"    missing source image for: {missing[:12]}"
              + (" ..." if len(missing) > 12 else ""), file=sys.stderr)
    return hrefs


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
    ap.add_argument("--images", type=Path, default=CLAIM_IMAGE_DIR,
                    help="source dir of <id>_picture1.<ext> claim images")
    ap.add_argument("--thumb-dir", type=Path, default=THUMB_DIR)
    ap.add_argument("--no-thumbs", action="store_true", help="do not generate claim thumbnails")
    ap.add_argument("--force-thumbs", action="store_true", help="regenerate thumbnails that exist")
    args = ap.parse_args()

    payload = {"test": load_split(args.cache_test), "dev": load_split(args.cache_dev)}

    if not args.no_thumbs:
        all_rows = [r for m in payload.values() for r in m["rows"]]
        hrefs = make_thumbs(all_rows, args.images, args.thumb_dir, force=args.force_thumbs)
        for r in all_rows:
            r["img"] = hrefs.get(r["id"])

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
