"""3-D PCA of the document embeddings, for the animated walkthrough's rotating vector space.

The browser projects the live query with the same mean and components, so its position is exact
(unlike UMAP, PCA is a linear map)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "web" / "public" / "data" / "pca.json"


def export_pca(emb: np.ndarray, out: Path = OUT) -> None:
    mean = emb.mean(axis=0)
    x = emb - mean
    # top-3 right singular vectors = principal axes
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    comps = vt[:3]
    coords = x @ comps.T
    var = (s**2) / (s**2).sum()
    scale = float(np.abs(coords).max())
    out.write_text(
        json.dumps(
            {
                "mean": [round(float(v), 6) for v in mean],
                "components": [[round(float(v), 6) for v in c] for c in comps],
                "scale": round(scale, 6),
                "explained": [round(float(v), 4) for v in var[:3]],
                "coords": [round(float(v), 3) for v in (coords / scale).ravel()],
            },
            separators=(",", ":"),
        )
    )
    print(f"pca.json: explained variance {var[:3].round(3)} → {out.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    export_pca(np.load(ROOT / ".cache" / "emb_bge.npy"))
