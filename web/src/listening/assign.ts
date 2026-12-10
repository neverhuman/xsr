// Seeded trial assignment shared by the TypeScript scorer and the generated page (the page embeds
// the source of these functions via Function.prototype.toString; type annotations are stripped by
// Node, so the text is plain JavaScript). Keep them self-contained: no imports, no outer references.

export function hashSeed(seed: string): number {
  let h = 2166136261;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function mulberry32(a: number): () => number {
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface Trial {
  pair: string;
  /** Which side system A (first directory) is played on. */
  aOn: "left" | "right";
}

/** Shuffle the order and randomise which side system A is on, both from the seed. */
export function assignTrials(seed: string, pairs: string[]): Trial[] {
  const rnd = mulberry32(hashSeed(seed));
  const order = pairs.slice().sort();
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1));
    const t = order[i] as string;
    order[i] = order[j] as string;
    order[j] = t;
  }
  return order.map((pair) => ({ pair, aOn: rnd() < 0.5 ? "left" : "right" }));
}
