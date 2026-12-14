// Fastest top-10 word frequency: single byte pass, packed-key hash table.
//
// Words are runs of a-z separated by whitespace (space/tab/LF/CR), so any
// byte below 'a' is a separator. A word of at most 11 letters packs exactly
// into a double in base 27 (digits 1..26, so length is implicit and
// 27^11 < 2^53): the packed value is the hash-table key, so a repeat costs
// one numeric compare and no string is ever allocated per occurrence.
// Longer words key on their start offset (negated) and are compared byte
// by byte against the input buffer, so hash collisions can never merge
// distinct words. Counts are Int32 (past 65,535 is fine).
//
// Selection is two-phase: first the 10th-highest count by counts alone,
// then only words at that count compete lexicographically (byte compare
// in the buffer) for the remaining places. Ties therefore resolve in
// ascending byte order, prefix words first, exactly as specified.
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';

const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const name = readdirSync(inDir).find((f) => f.endsWith('.in'));
const buf = readFileSync(inDir + '/' + name);
const n = buf.length;
const imul = Math.imul;

// Table sized from the input, capped at 2^17 slots (the densest case,
// ~88k distinct in ~0.77MB, loads it to about two thirds); it still
// grows past that if distinct words ever exceed 85% of the slots.
let size = 4096;
while (size < 131072 && size * 8 < n) size <<= 1;
let mask = size - 1;
let keys = new Float64Array(size); // 0 empty, >0 packed word, <0 -(start+1)
let pos = new Float64Array(size); // start * 2^20 + len, exact in a double
let cnts = new Int32Array(size);
let slots = [];
let growAt = (size * 0.85) | 0;

let i = 0;
let c = 0;
while (i < n) {
  while (i < n && buf[i] < 97) i++;
  if (i >= n) break;
  const s = i;
  let pack = 0;
  const e11 = s + 11 < n ? s + 11 : n;
  while (i < e11 && (c = buf[i]) >= 97) {
    pack = pack * 27 + (c - 96);
    i++;
  }
  let key;
  let h;
  if (i < n && buf[i] >= 97) {
    // Long word: hash every remaining byte so shared-prefix families
    // still scatter; exactness comes from the byte compare below.
    h = pack | 0;
    while (i < n && (c = buf[i]) >= 97) {
      h = imul(h ^ c, 16777619);
      i++;
    }
    key = -(s + 1);
  } else {
    key = pack;
    h = imul(pack | 0, 2654435761);
  }
  const len = i - s;
  let idx = h & mask;
  for (;;) {
    const k = keys[idx];
    if (k === 0) {
      keys[idx] = key;
      pos[idx] = s * 1048576 + len;
      cnts[idx] = 1;
      slots.push(idx);
      if (slots.length > growAt) {
        const oK = keys, oP = pos, oC = cnts, oSlots = slots;
        size <<= 1;
        mask = size - 1;
        growAt = (size * 0.85) | 0;
        keys = new Float64Array(size);
        pos = new Float64Array(size);
        cnts = new Int32Array(size);
        slots = [];
        for (let a = 0; a < oSlots.length; a++) {
          const oi = oSlots[a];
          const ok = oK[oi];
          let oh;
          if (ok > 0) {
            oh = imul(ok | 0, 2654435761);
          } else {
            const olen = oP[oi] % 1048576;
            const os = (oP[oi] - olen) / 1048576;
            const oe = os + olen;
            let p = 0;
            const pe = os + 11 < oe ? os + 11 : oe;
            for (let j = os; j < pe; j++) p = p * 27 + (buf[j] - 96);
            oh = p | 0;
            for (let j = pe; j < oe; j++) oh = imul(oh ^ buf[j], 16777619);
          }
          let ni = oh & mask;
          while (keys[ni] !== 0) ni = (ni + 1) & mask;
          keys[ni] = ok;
          pos[ni] = oP[oi];
          cnts[ni] = oC[oi];
          slots.push(ni);
        }
      }
      break;
    }
    if (k === key && key > 0) {
      cnts[idx]++;
      break;
    }
    if (k < 0 && key < 0 && pos[idx] % 1048576 === len) {
      const ks = (pos[idx] - len) / 1048576;
      let j = 0;
      while (j < len && buf[ks + j] === buf[s + j]) j++;
      if (j === len) {
        cnts[idx]++;
        break;
      }
    }
    idx = (idx + 1) & mask;
  }
}

// Phase 1: the 10th-highest count, from counts alone.
const d = slots.length;
let threshold = 0;
if (d > 10) {
  const top = new Int32Array(10);
  for (let a = 0; a < d; a++) {
    const cnt = cnts[slots[a]];
    if (cnt > top[9]) {
      let j = 9;
      while (j > 0 && top[j - 1] < cnt) {
        top[j] = top[j - 1];
        j--;
      }
      top[j] = cnt;
    }
  }
  threshold = top[9];
}

// Phase 2: words above the threshold are in; words at it compete for
// the remaining places in ascending byte order.
const lexCmp = (x, y) => {
  const xl = pos[x] % 1048576;
  const yl = pos[y] % 1048576;
  const xs = (pos[x] - xl) / 1048576;
  const ys = (pos[y] - yl) / 1048576;
  const m = xl < yl ? xl : yl;
  for (let j = 0; j < m; j++) {
    const dlt = buf[xs + j] - buf[ys + j];
    if (dlt) return dlt;
  }
  return xl - yl;
};
const above = [];
const ties = [];
for (let a = 0; a < d; a++) {
  const idx = slots[a];
  const cnt = cnts[idx];
  if (cnt > threshold) above.push(idx);
  else if (cnt === threshold) ties.push(idx);
}
const need = Math.min(10 - above.length, ties.length);
const best = [];
for (const idx of ties) {
  if (best.length === need && need > 0 && lexCmp(idx, best[need - 1]) >= 0) continue;
  let j = best.length;
  while (j > 0 && lexCmp(best[j - 1], idx) > 0) j--;
  best.splice(j, 0, idx);
  if (best.length > need) best.pop();
}
const chosen = above.concat(best);
chosen.sort((x, y) => cnts[y] - cnts[x] || lexCmp(x, y));
let out = '';
for (const idx of chosen) {
  const len = pos[idx] % 1048576;
  const s = (pos[idx] - len) / 1048576;
  out += buf.toString('latin1', s, s + len) + ' ' + cnts[idx] + '\n';
}
writeFileSync(outDir + '/' + name.slice(0, -3) + '.out', out);
process.exit(0);
