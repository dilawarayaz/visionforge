import { kmeans, sobelEdges, imageStats, rgbToHex, posterize, paletteCss, samplePixels } from "./lib/vision.ts";
let pass = 0, fail = 0;
const ok = (name: string, cond: boolean) => { cond ? pass++ : fail++; console.log(cond ? "PASS" : "FAIL", name); };
// two pure colours -> k=2 must find both, ~50/50
const px: number[] = [];
for (let i = 0; i < 500; i++) px.push(255, 0, 0);
for (let i = 0; i < 500; i++) px.push(0, 0, 255);
const km = kmeans(px, 2);
ok("kmeans finds 2 clusters", km.clusters.length === 2);
ok("clusters are red+blue", km.clusters.map(c => c.hex).sort().join() === "#0000FF,#FF0000");
ok("shares ~50/50", Math.abs(km.clusters[0].share - 0.5) < 0.01);
ok("inertia ~0 for pure colours", km.inertia < 1);
ok("iterations bounded", km.iterations >= 1 && km.iterations <= 40);
// single colour, k=4 -> all centroids that colour, no crash
const one = kmeans(new Array(300).fill(0).flatMap(() => [10, 200, 30]), 4);
ok("single colour stable", one.clusters.every(c => c.hex === "#0AC81E"));
// empty input
ok("empty input safe", kmeans([], 3).clusters.length === 0);
// sobel: vertical edge in 10x10 (left black, right white)
const gray = new Float32Array(100);
for (let y = 0; y < 10; y++) for (let x = 0; x < 10; x++) gray[y * 10 + x] = x < 5 ? 0 : 255;
const e = sobelEdges(gray, 10, 10);
ok("sobel strong at boundary", e[5 * 10 + 4] > 100 && e[5 * 10 + 5] > 100);
ok("sobel zero in flat area", e[5 * 10 + 0] === 0 && e[5 * 10 + 9] === 0);
// stats: solid white
const white = new Uint8ClampedArray(4 * 4 * 4).fill(255);
const s = imageStats(white, 4, 4);
ok("white brightness 255", Math.abs(s.brightness - 255) < 0.1);
ok("white contrast 0", s.contrast < 0.1);
ok("white edge density 0", s.edgeDensity === 0);
ok("hex format", rgbToHex([255, 171, 0]) === "#FFAB00");
const post = posterize(new Uint8ClampedArray([250, 10, 10, 255]), km.clusters);
ok("posterize maps to nearest", post[0] === 255 && post[1] === 0);
ok("palette css", paletteCss(km.clusters).includes("--vision-1:"));
ok("samplePixels caps", samplePixels(new Uint8ClampedArray(4 * 100000), 1000).length <= 3003);
console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
