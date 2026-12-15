// VisionForge core: real ML / computer-vision math, zero libraries.
// All functions operate on plain RGBA byte arrays so they are unit-testable.

export type RGB = [number, number, number];

export function rgbToHex([r, g, b]: RGB): string {
  const h = (n: number) => Math.max(0, Math.min(255, Math.round(n))).toString(16).padStart(2, "0");
  return `#${h(r)}${h(g)}${h(b)}`.toUpperCase();
}

export function luminance(r: number, g: number, b: number): number {
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** Deterministic PRNG so k-means results are reproducible. */
export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface Cluster { color: RGB; hex: string; share: number; count: number; }
export interface KMeansResult {
  clusters: Cluster[];
  labels: Uint16Array; // per sampled pixel
  iterations: number;
  inertia: number; // mean squared distance to assigned centroid
}

/**
 * K-means colour clustering with k-means++ seeding.
 * `pixels` is a flat RGB array (3 bytes per pixel).
 */
export function kmeans(pixels: Uint8ClampedArray | number[], k: number, seed = 42, maxIter = 40): KMeansResult {
  const n = Math.floor(pixels.length / 3);
  if (n === 0 || k < 1) return { clusters: [], labels: new Uint16Array(0), iterations: 0, inertia: 0 };
  k = Math.min(k, n);
  const rand = mulberry32(seed);
  const px = (i: number): RGB => [pixels[i * 3], pixels[i * 3 + 1], pixels[i * 3 + 2]];
  const dist2 = (a: RGB, b: RGB) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;

  // k-means++ seeding
  const centroids: RGB[] = [px(Math.floor(rand() * n))];
  while (centroids.length < k) {
    const d2 = new Float64Array(n);
    let total = 0;
    for (let i = 0; i < n; i++) {
      let best = Infinity;
      for (const c of centroids) best = Math.min(best, dist2(px(i), c));
      d2[i] = best; total += best;
    }
    if (total === 0) { centroids.push(px(Math.floor(rand() * n))); continue; }
    let r = rand() * total, idx = 0;
    while (idx < n - 1 && (r -= d2[idx]) > 0) idx++;
    centroids.push(px(idx));
  }

  const labels = new Uint16Array(n);
  let iterations = 0;
  for (let iter = 0; iter < maxIter; iter++) {
    iterations++;
    let changed = false;
    for (let i = 0; i < n; i++) {
      let best = 0, bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const d = dist2(px(i), centroids[c]);
        if (d < bestD) { bestD = d; best = c; }
      }
      if (labels[i] !== best) { labels[i] = best; changed = true; }
    }
    const sums = Array.from({ length: k }, () => [0, 0, 0, 0]);
    for (let i = 0; i < n; i++) {
      const p = px(i), s = sums[labels[i]];
      s[0] += p[0]; s[1] += p[1]; s[2] += p[2]; s[3]++;
    }
    for (let c = 0; c < k; c++) {
      if (sums[c][3] > 0) centroids[c] = [sums[c][0] / sums[c][3], sums[c][1] / sums[c][3], sums[c][2] / sums[c][3]];
      else centroids[c] = px(Math.floor(rand() * n)); // revive empty cluster
    }
    if (!changed && iter > 0) break;
  }

  const counts = new Array(k).fill(0);
  let inertiaSum = 0;
  for (let i = 0; i < n; i++) { counts[labels[i]]++; inertiaSum += dist2(px(i), centroids[labels[i]]); }
  const order = centroids.map((_, i) => i).sort((a, b) => counts[b] - counts[a]);
  const remap = new Array(k);
  order.forEach((old, i) => (remap[old] = i));
  for (let i = 0; i < n; i++) labels[i] = remap[labels[i]];
  const clusters = order.map((old) => ({
    color: centroids[old].map(Math.round) as RGB,
    hex: rgbToHex(centroids[old]),
    share: counts[old] / n,
    count: counts[old],
  }));
  return { clusters, labels, iterations, inertia: inertiaSum / n };
}

/** Sobel edge magnitude for a grayscale image. Returns 0-255 magnitudes. */
export function sobelEdges(gray: Float32Array | number[], w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  const at = (x: number, y: number) => gray[Math.max(0, Math.min(h - 1, y)) * w + Math.max(0, Math.min(w - 1, x))];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const gx = -at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1)
                 + at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1);
      const gy = -at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1)
                 + at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1);
      out[y * w + x] = Math.min(255, Math.sqrt(gx * gx + gy * gy) / 4);
    }
  }
  return out;
}

export interface ImageStats {
  brightness: number; // 0-255 mean luminance
  contrast: number;   // std-dev of luminance
  colorfulness: number; // Hasler & Süsstrunk metric, roughly 0-120
  edgeDensity: number;  // fraction of pixels that are strong edges
  verdict: string;
}

export function imageStats(rgba: Uint8ClampedArray, w: number, h: number): ImageStats {
  const n = w * h;
  const gray = new Float32Array(n);
  let sum = 0, rgSum = 0, ybSum = 0;
  const rg = new Float32Array(n), yb = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2];
    gray[i] = luminance(r, g, b); sum += gray[i];
    rg[i] = r - g; yb[i] = 0.5 * (r + g) - b;
    rgSum += rg[i]; ybSum += yb[i];
  }
  const mean = sum / n, rgMean = rgSum / n, ybMean = ybSum / n;
  let varSum = 0, rgVar = 0, ybVar = 0;
  for (let i = 0; i < n; i++) {
    varSum += (gray[i] - mean) ** 2;
    rgVar += (rg[i] - rgMean) ** 2;
    ybVar += (yb[i] - ybMean) ** 2;
  }
  const contrast = Math.sqrt(varSum / n);
  const colorfulness = Math.sqrt(rgVar / n + ybVar / n) + 0.3 * Math.sqrt(rgMean ** 2 + ybMean ** 2);
  const edges = sobelEdges(gray, w, h);
  let strong = 0;
  for (let i = 0; i < n; i++) if (edges[i] > 60) strong++;
  const edgeDensity = strong / n;
  const light = brightnessLabel(mean);
  const detail = edgeDensity > 0.18 ? "very detailed / busy" : edgeDensity > 0.07 ? "moderately detailed" : "smooth with soft shapes";
  const colour = colorfulness > 55 ? "vivid colours" : colorfulness > 25 ? "balanced colours" : "muted, near-monochrome colours";
  return { brightness: mean, contrast, colorfulness, edgeDensity, verdict: `${light}, ${detail}, ${colour}.` };
}

export function brightnessLabel(mean: number): string {
  if (mean < 60) return "Dark / low-key";
  if (mean < 110) return "Moody mid-tones";
  if (mean < 170) return "Bright and balanced";
  return "Very bright / high-key";
}

/** Sample up to `maxSamples` RGB pixels evenly from RGBA data (for fast k-means). */
export function samplePixels(rgba: Uint8ClampedArray, maxSamples = 12000): Uint8ClampedArray {
  const total = rgba.length / 4;
  const step = Math.max(1, Math.floor(total / maxSamples));
  const out: number[] = [];
  for (let i = 0; i < total; i += step) out.push(rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]);
  return new Uint8ClampedArray(out);
}

/** Map every pixel to its nearest cluster colour (posterize). Mutates a copy. */
export function posterize(rgba: Uint8ClampedArray, clusters: Cluster[]): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(new ArrayBuffer(rgba.length));
  out.set(rgba);
  if (!clusters.length) return out;
  for (let i = 0; i < out.length; i += 4) {
    let best = clusters[0].color, bestD = Infinity;
    for (const c of clusters) {
      const d = (out[i] - c.color[0]) ** 2 + (out[i + 1] - c.color[1]) ** 2 + (out[i + 2] - c.color[2]) ** 2;
      if (d < bestD) { bestD = d; best = c.color; }
    }
    out[i] = best[0]; out[i + 1] = best[1]; out[i + 2] = best[2];
  }
  return out;
}

export function paletteCss(clusters: Cluster[]): string {
  return ":root {\n" + clusters.map((c, i) => `  --vision-${i + 1}: ${c.hex}; /* ${(c.share * 100).toFixed(1)}% */`).join("\n") + "\n}";
}
