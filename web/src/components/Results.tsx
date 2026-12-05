import { useState } from 'react';
import type { AppData } from '../lib/data';
import { tokenize } from '../lib/tokenizer';
import type { SearchRun } from '../lib/types';

/** Wraps words of `text` whose token matches a query term in <mark>. */
function highlight(text: string, terms: Set<string>) {
  return text.split(/([A-Za-z0-9]+)/).map((part, i) =>
    tokenize(part).some((t) => terms.has(t)) ? <mark key={i}>{part}</mark> : part,
  );
}

export function Results({
  run,
  data,
  hovered,
  setHovered,
}: {
  run: SearchRun;
  data: AppData;
  hovered: number | null;
  setHovered: (d: number | null) => void;
}) {
  const [open, setOpen] = useState<number | null>(null);
  const terms = new Set(run.terms.map((t) => t.term));
  const found = run.relevant ? run.final.filter((f) => run.relevant!.has(f.doc)).length : 0;
  return (
    <div className="results">
      {run.relevant && (
        <p className="muted small" style={{ margin: 0 }}>
          This is a SciFact test query with {run.relevant.size} annotated relevant document
          {run.relevant.size > 1 ? 's' : ''}: <b>{found}</b> of them made it into the top {run.settings.k}.
        </p>
      )}
      {run.final.map((f, i) => {
        const rr = run.rerank?.find((r) => r.doc === f.doc);
        const rel = run.relevant?.has(f.doc);
        return (
          <article
            key={f.doc}
            className={`result ${rel ? 'relevant' : ''} ${open === f.doc ? 'expanded' : ''}`}
            style={hovered === f.doc ? { borderColor: 'var(--accent)' } : undefined}
            onPointerEnter={() => setHovered(f.doc)}
            onPointerLeave={() => setHovered(null)}
            onClick={() => setOpen(open === f.doc ? null : f.doc)}
          >
            <div className="rank">{i + 1}</div>
            <div>
              <h4>{data.corpus.titles[f.doc] || `Document ${data.corpus.ids[f.doc]}`}</h4>
              <p>{highlight(data.corpus.texts[f.doc], terms)}</p>
              <div className="meta">
                {rel && <span className="tag good">✓ relevant (ground truth)</span>}
                {rr && rr.before !== rr.after && (
                  <span className={`tag ${rr.after < rr.before ? 'move-up' : 'move-down'}`}>
                    {rr.after < rr.before ? '▲' : '▼'} {Math.abs(rr.before - rr.after)} after rerank (was #{rr.before})
                  </span>
                )}
                <span className="num">
                  {rr ? `cross-encoder ${rr.ce.toFixed(2)} · blended ${rr.blended.toFixed(3)}` : `score ${f.score.toFixed(4)}`}
                </span>
                <span className="num">
                  bm25 #{rank(run.bm25, f.doc)} · dense #{rank(run.dense, f.doc)}
                </span>
                <span className="num">doc {data.corpus.ids[f.doc]}</span>
              </div>
            </div>
          </article>
        );
      })}
    </div>
  );
}

const rank = (list: { doc: number }[], doc: number) => {
  const i = list.findIndex((d) => d.doc === doc);
  return i < 0 ? '>100' : i + 1;
};
