/**
 * Spotting the wake word in a transcribed window. Whisper writes what it
 * heard, so a word is matched on the normalized text (no case, accents or
 * punctuation), exactly or within a small edit distance that `sensitivity`
 * widens, and against the spellings an enrollment recorded for this voice.
 */

export function normalize(text: string): string {
  return text
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function editDistance(a: string, b: string): number {
  const row = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i += 1) {
    let previous = row[0];
    row[0] = i;
    for (let j = 1; j <= b.length; j += 1) {
      const kept = row[j];
      row[j] = Math.min(row[j] + 1, row[j - 1] + 1, previous + (a[i - 1] === b[j - 1] ? 0 : 1));
      previous = kept;
    }
  }
  return row[b.length];
}

/** How many edits a word of `length` letters tolerates. */
export function tolerance(length: number, sensitivity: number): number {
  return length < 4 ? 0 : Math.round(length * 0.25 * sensitivity);
}

export type Match = {
  /** The wake word (as configured) that matched. */
  word: string;
  /** What followed it in the same window: the start of the command. */
  rest: string;
};

/** The first wake word heard in `text`, if any. */
export function findWakeWord(text: string, words: string[], variants: string[], sensitivity: number): Match | null {
  // each normalized token remembers the original word it came from, so the
  // rest keeps the speaker's accents and punctuation
  const tokens: string[] = [];
  const origin: number[] = [];
  const original = text.trim().split(/\s+/);
  original.forEach((word, index) => {
    for (const piece of normalize(word).split(" ").filter(Boolean)) {
      tokens.push(piece);
      origin.push(index);
    }
  });
  const candidates = [
    ...words.map((word) => ({ word, phrase: normalize(word) })),
    ...variants.map((variant) => ({ word: words[0] ?? variant, phrase: normalize(variant) })),
  ].filter((c) => c.phrase);
  for (let at = 0; at < tokens.length; at += 1) {
    for (const { word, phrase } of candidates) {
      const size = phrase.split(" ").length;
      const heard = tokens.slice(at, at + size).join(" ");
      if (!heard) continue;
      if (heard === phrase || editDistance(heard, phrase) <= tolerance(phrase.length, sensitivity)) {
        const next = at + size < tokens.length ? origin[at + size] : original.length;
        const rest = original.slice(next).join(" ").replace(/^[\s,.;:!?-]+/, "");
        return { word, rest };
      }
    }
  }
  return null;
}

/** The spellings an enrollment collected: one per take, normalized, without repeats. */
export function variantsFrom(takes: string[], words: string[]): string[] {
  const known = new Set(words.map(normalize));
  const out: string[] = [];
  for (const take of takes) {
    const heard = normalize(take);
    // a short take is the wake word alone; keep at most three words of it
    const phrase = heard.split(" ").slice(0, 3).join(" ");
    if (phrase && !known.has(phrase) && !out.includes(phrase)) out.push(phrase);
  }
  return out;
}
