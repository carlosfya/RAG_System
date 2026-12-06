// Binary-relevance IR metrics. Mirror of pipeline/rag/metrics.py.
export function recallAtK(ranking: number[], relevant: Set<number>, k: number): number {
  if (!relevant.size) return 0;
  return ranking.slice(0, k).filter((d) => relevant.has(d)).length / relevant.size;
}

export function mrrAtK(ranking: number[], relevant: Set<number>, k: number): number {
  const i = ranking.slice(0, k).findIndex((d) => relevant.has(d));
  return i < 0 ? 0 : 1 / (i + 1);
}

export function ndcgAtK(ranking: number[], relevant: Set<number>, k: number): number {
  let dcg = 0;
  ranking.slice(0, k).forEach((d, i) => {
    if (relevant.has(d)) dcg += 1 / Math.log2(i + 2);
  });
  let idcg = 0;
  for (let i = 0; i < Math.min(relevant.size, k); i++) idcg += 1 / Math.log2(i + 2);
  return idcg ? dcg / idcg : 0;
}
