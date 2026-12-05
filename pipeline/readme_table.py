"""Write the evaluation leaderboard from web/public/data/eval.json into README.md (between RESULTS markers)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ev = json.loads((ROOT / "web/public/data/eval.json").read_text())
    cols = [("ndcg@10", "nDCG@10"), ("mrr@10", "MRR@10"), ("recall@10", "Recall@10"),
            ("recall@100", "Recall@100"), ("map@100", "MAP@100")]
    rows = sorted(ev["configs"], key=lambda c: -c["metrics"]["ndcg@10"])
    best = {k: max(c["metrics"][k] for c in rows) for k, _ in cols}
    lines = ["| Pipeline | " + " | ".join(l for _, l in cols) + " |", "|---|" + "---:|" * len(cols)]
    for c in rows:
        cells = [f"**{c['metrics'][k]:.3f}**" if c["metrics"][k] == best[k] else f"{c['metrics'][k]:.3f}" for k, _ in cols]
        lines.append(f"| {c['label']} | " + " | ".join(cells) + " |")
    q = ev["quantization"]
    lines.append("")
    lines.append(f"First stage retrieves {ev['settings']['first_stage_depth']} candidates; rerankers rescore the top "
                 f"{ev['settings']['rerank_depth']}. int8 vectors: {q['fp32_bytes'] / 1e6:.1f} MB → "
                 f"{q['int8_bytes'] / 1e6:.1f} MB.")
    readme = ROOT / "README.md"
    text = readme.read_text()
    text = re.sub(r"(<!-- RESULTS:START -->\n).*?(\n<!-- RESULTS:END -->)",
                  lambda m: m.group(1) + "\n".join(lines) + m.group(2), text, flags=re.S)
    readme.write_text(text)


if __name__ == "__main__":
    main()
