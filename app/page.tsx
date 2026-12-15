"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { kmeans, sobelEdges, imageStats, samplePixels, posterize, paletteCss, luminance, type Cluster, type ImageStats } from "../lib/vision";

type Mode = "posterize" | "edges" | "pixel" | "segment" | "original";
const MODES: { id: Mode; label: string; desc: string }[] = [
  { id: "posterize", label: "🎨 K-Means Art", desc: "Real ML clustering squeezes the image into k colours" },
  { id: "edges", label: "✏️ Edge Sketch", desc: "Sobel operator finds every outline" },
  { id: "pixel", label: "👾 Pixel Art", desc: "Downsample into chunky retro pixels" },
  { id: "segment", label: "◐ Segmentation", desc: "Threshold splits foreground from background" },
  { id: "original", label: "🖼️ Original", desc: "The untouched image" },
];

export default function Home() {
  const srcRef = useRef<HTMLCanvasElement>(null);
  const outRef = useRef<HTMLCanvasElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [mode, setMode] = useState<Mode>("posterize");
  const [k, setK] = useState(6);
  const [block, setBlock] = useState(12);
  const [threshold, setThreshold] = useState(128);
  const [invert, setInvert] = useState(false);
  const [clusters, setClusters] = useState<Cluster[]>([]);
  const [stats, setStats] = useState<ImageStats | null>(null);
  const [meta, setMeta] = useState("");
  const [fileName, setFileName] = useState("Sample scene (generated in your browser)");
  const [copied, setCopied] = useState("");
  const [drag, setDrag] = useState(false);
  const stateRef = useRef({ mode, k, block, threshold, invert });
  stateRef.current = { mode, k, block, threshold, invert };

  const process = useCallback(() => {
    const src = srcRef.current, out = outRef.current;
    if (!src || !out || !src.width) return;
    const { mode, k, block, threshold, invert } = stateRef.current;
    const w = src.width, h = src.height;
    out.width = w; out.height = h;
    const sctx = src.getContext("2d")!, octx = out.getContext("2d")!;
    const img = sctx.getImageData(0, 0, w, h);
    const t0 = performance.now();

    // Always run k-means: it powers the palette + posterize mode.
    const samples = samplePixels(img.data, 12000);
    const km = kmeans(samples, k);
    setClusters(km.clusters);
    setStats(imageStats(img.data, w, h));

    if (mode === "original") {
      octx.putImageData(img, 0, 0);
    } else if (mode === "posterize") {
      octx.putImageData(new ImageData(posterize(img.data, km.clusters), w, h), 0, 0);
    } else if (mode === "edges") {
      const gray = new Float32Array(w * h);
      for (let i = 0; i < w * h; i++) gray[i] = luminance(img.data[i * 4], img.data[i * 4 + 1], img.data[i * 4 + 2]);
      const edges = sobelEdges(gray, w, h);
      const outImg = octx.createImageData(w, h);
      for (let i = 0; i < w * h; i++) {
        const v = invert ? edges[i] : 255 - edges[i];
        outImg.data[i * 4] = outImg.data[i * 4 + 1] = outImg.data[i * 4 + 2] = v;
        outImg.data[i * 4 + 3] = 255;
      }
      octx.putImageData(outImg, 0, 0);
    } else if (mode === "segment") {
      const outImg = octx.createImageData(w, h);
      for (let i = 0; i < w * h; i++) {
        const lum = luminance(img.data[i * 4], img.data[i * 4 + 1], img.data[i * 4 + 2]);
        const fg = invert ? lum < threshold : lum >= threshold;
        // Foreground keeps its colour, background goes dark — classic segmentation preview.
        outImg.data[i * 4] = fg ? img.data[i * 4] : 15;
        outImg.data[i * 4 + 1] = fg ? img.data[i * 4 + 1] : 23;
        outImg.data[i * 4 + 2] = fg ? img.data[i * 4 + 2] : 42;
        outImg.data[i * 4 + 3] = 255;
      }
      octx.putImageData(outImg, 0, 0);
    } else if (mode === "pixel") {
      const sw = Math.max(1, Math.floor(w / block)), sh = Math.max(1, Math.floor(h / block));
      const tmp = document.createElement("canvas"); tmp.width = sw; tmp.height = sh;
      tmp.getContext("2d")!.drawImage(src, 0, 0, sw, sh);
      octx.imageSmoothingEnabled = false;
      octx.clearRect(0, 0, w, h);
      octx.drawImage(tmp, 0, 0, sw, sh, 0, 0, w, h);
    }
    setMeta(`k-means: ${km.iterations} iterations · inertia ${km.inertia.toFixed(0)} · ${samples.length / 3} sampled pixels · processed in ${Math.max(1, Math.round(performance.now() - t0))} ms on your device`);
  }, []);

  const drawSample = useCallback(() => {
    const src = srcRef.current; if (!src) return;
    src.width = 720; src.height = 480;
    const c = src.getContext("2d")!;
    const sky = c.createLinearGradient(0, 0, 0, 480);
    sky.addColorStop(0, "#1e3a8a"); sky.addColorStop(0.55, "#f59e0b"); sky.addColorStop(1, "#7c2d12");
    c.fillStyle = sky; c.fillRect(0, 0, 720, 480);
    c.fillStyle = "#fde68a"; c.beginPath(); c.arc(540, 150, 62, 0, Math.PI * 2); c.fill();
    c.fillStyle = "#334155";
    c.beginPath(); c.moveTo(0, 480); c.lineTo(180, 210); c.lineTo(360, 480); c.closePath(); c.fill();
    c.fillStyle = "#1e293b";
    c.beginPath(); c.moveTo(240, 480); c.lineTo(470, 160); c.lineTo(720, 480); c.closePath(); c.fill();
    c.fillStyle = "#f8fafc";
    c.beginPath(); c.moveTo(425, 225); c.lineTo(470, 160); c.lineTo(518, 228); c.lineTo(488, 205); c.lineTo(468, 232); c.lineTo(448, 202); c.closePath(); c.fill();
    c.fillStyle = "#065f46"; c.fillRect(0, 420, 720, 60);
    for (let i = 0; i < 26; i++) {
      const x = (i * 97) % 720, y = 400 + ((i * 53) % 55);
      c.fillStyle = i % 2 ? "#047857" : "#022c22";
      c.beginPath(); c.moveTo(x, y - 46); c.lineTo(x - 13, y); c.lineTo(x + 13, y); c.closePath(); c.fill();
    }
    setFileName("Sample scene (generated in your browser)");
    process();
  }, [process]);

  useEffect(() => { drawSample(); }, [drawSample]);
  useEffect(() => { process(); }, [mode, k, block, threshold, invert, process]);

  const loadFile = (file: File) => {
    if (!file.type.startsWith("image/")) { alert("Please choose an image file (JPG, PNG, WebP…)."); return; }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const src = srcRef.current; if (!src) return;
      const scale = Math.min(1, 720 / img.width, 720 / img.height);
      src.width = Math.max(1, Math.round(img.width * scale));
      src.height = Math.max(1, Math.round(img.height * scale));
      src.getContext("2d")!.drawImage(img, 0, 0, src.width, src.height);
      URL.revokeObjectURL(url);
      setFileName(`${file.name} · ${img.width}×${img.height} (analysed at ${src.width}×${src.height})`);
      process();
    };
    img.onerror = () => alert("That image could not be read. Try a JPG or PNG.");
    img.src = url;
  };

  const copy = async (text: string, label: string) => {
    try { await navigator.clipboard.writeText(text); setCopied(label); setTimeout(() => setCopied(""), 1800); } catch { /* clipboard unavailable */ }
  };

  const download = () => {
    const out = outRef.current; if (!out) return;
    const a = document.createElement("a");
    a.download = `visionforge-${mode}.png`;
    a.href = out.toDataURL("image/png");
    a.click();
  };

  return (
    <main className="mx-auto max-w-6xl px-4 py-10">
      <header className="text-center">
        <div className="text-5xl">👁️</div>
        <h1 className="mt-2 text-4xl font-extrabold tracking-tight sm:text-5xl">Vision<span className="text-cyan-400">Forge</span></h1>
        <p className="mx-auto mt-3 max-w-2xl text-slate-300">
          A real AI image lab that runs <strong className="text-white">entirely in your browser</strong> — k-means colour
          clustering, Sobel edge detection and segmentation on any photo. No uploads, no API keys, nothing leaves your device.
        </p>
      </header>

      <div
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files[0]; if (f) loadFile(f); }}
        className={`mt-8 rounded-2xl border-2 border-dashed p-4 text-center transition ${drag ? "border-cyan-400 bg-cyan-400/10" : "border-slate-700 bg-slate-900"}`}
      >
        <p className="text-sm text-slate-300">Drag &amp; drop an image here, or</p>
        <div className="mt-2 flex flex-wrap justify-center gap-2">
          <button onClick={() => fileRef.current?.click()} className="rounded-lg bg-cyan-500 px-4 py-2 font-semibold text-slate-950 hover:bg-cyan-400">📁 Choose image</button>
          <button onClick={drawSample} className="rounded-lg bg-slate-800 px-4 py-2 font-semibold hover:bg-slate-700">🏔️ Use sample scene</button>
        </div>
        <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) loadFile(f); e.target.value = ""; }} />
        <p className="mt-2 text-xs text-slate-500">{fileName} · 🔒 processed locally, never uploaded</p>
      </div>

      <div className="mt-6 flex flex-wrap justify-center gap-2">
        {MODES.map((m) => (
          <button key={m.id} onClick={() => setMode(m.id)} title={m.desc}
            className={`rounded-full px-4 py-2 text-sm font-semibold transition ${mode === m.id ? "bg-cyan-500 text-slate-950" : "bg-slate-800 text-slate-200 hover:bg-slate-700"}`}>
            {m.label}
          </button>
        ))}
      </div>
      <p className="mt-2 text-center text-sm text-slate-400">{MODES.find((m) => m.id === mode)?.desc}</p>

      <section className="mt-6 grid gap-6 lg:grid-cols-[1fr_320px]">
        <div className="rounded-2xl bg-slate-900 p-4">
          <canvas ref={outRef} className="w-full rounded-xl bg-slate-950" />
          <canvas ref={srcRef} className="hidden" />
          <p className="mt-3 text-center text-xs text-slate-500">{meta}</p>
          <div className="mt-3 text-center">
            <button onClick={download} className="rounded-lg bg-emerald-500 px-5 py-2 font-semibold text-slate-950 hover:bg-emerald-400">⬇️ Download result PNG</button>
          </div>
        </div>

        <aside className="space-y-5">
          <div className="rounded-2xl bg-slate-900 p-4">
            <h2 className="font-bold">⚙️ Controls</h2>
            <label className="mt-4 block text-sm">Colours (k) — <strong className="text-cyan-300">{k}</strong></label>
            <input type="range" min={2} max={12} value={k} onChange={(e) => setK(+e.target.value)} className="w-full accent-cyan-400" />
            <label className="mt-3 block text-sm">Pixel block size — <strong className="text-cyan-300">{block}px</strong></label>
            <input type="range" min={4} max={40} value={block} onChange={(e) => setBlock(+e.target.value)} className="w-full accent-cyan-400" />
            <label className="mt-3 block text-sm">Segment threshold — <strong className="text-cyan-300">{threshold}</strong></label>
            <input type="range" min={0} max={255} value={threshold} onChange={(e) => setThreshold(+e.target.value)} className="w-full accent-cyan-400" />
            <label className="mt-3 flex items-center gap-2 text-sm">
              <input type="checkbox" checked={invert} onChange={(e) => setInvert(e.target.checked)} className="accent-cyan-400" />
              Invert edges / segmentation
            </label>
          </div>

          <div className="rounded-2xl bg-slate-900 p-4">
            <h2 className="font-bold">🎨 Dominant palette <span className="text-xs font-normal text-slate-500">(k-means clusters)</span></h2>
            <div className="mt-3 space-y-2">
              {clusters.map((c) => (
                <button key={c.hex} onClick={() => copy(c.hex, c.hex)} className="flex w-full items-center gap-3 rounded-lg bg-slate-800/60 p-2 text-left hover:bg-slate-800" title="Click to copy hex">
                  <span className="h-8 w-8 shrink-0 rounded-md border border-white/20" style={{ background: c.hex }} />
                  <span className="font-mono text-sm">{c.hex}</span>
                  <span className="ml-auto text-sm text-slate-400">{(c.share * 100).toFixed(1)}%</span>
                </button>
              ))}
            </div>
            <button onClick={() => copy(paletteCss(clusters), "CSS")} className="mt-3 w-full rounded-lg bg-slate-800 px-3 py-2 text-sm font-semibold hover:bg-slate-700">
              {copied === "CSS" ? "✅ Copied!" : "📋 Copy palette as CSS variables"}
            </button>
            {copied && copied !== "CSS" && <p className="mt-2 text-center text-xs text-emerald-400">✅ {copied} copied</p>}
          </div>

          {stats && (
            <div className="rounded-2xl bg-slate-900 p-4">
              <h2 className="font-bold">🔬 Image analysis</h2>
              <p className="mt-1 text-sm text-cyan-200">{stats.verdict}</p>
              <dl className="mt-3 space-y-2 text-sm">
                {[
                  ["Brightness", `${stats.brightness.toFixed(0)} / 255`, stats.brightness / 255],
                  ["Contrast (σ)", stats.contrast.toFixed(0), Math.min(1, stats.contrast / 110)],
                  ["Colourfulness", stats.colorfulness.toFixed(0), Math.min(1, stats.colorfulness / 110)],
                  ["Edge density", `${(stats.edgeDensity * 100).toFixed(1)}%`, Math.min(1, stats.edgeDensity * 3)],
                ].map(([label, val, frac]) => (
                  <div key={label as string}>
                    <div className="flex justify-between"><dt className="text-slate-400">{label}</dt><dd className="font-semibold">{val}</dd></div>
                    <div className="mt-1 h-1.5 rounded bg-slate-800"><div className="h-full rounded bg-cyan-400" style={{ width: `${(frac as number) * 100}%` }} /></div>
                  </div>
                ))}
              </dl>
            </div>
          )}
        </aside>
      </section>

      <section className="mt-10 grid gap-4 sm:grid-cols-3">
        {[
          ["1 · Sample", "Up to 12,000 pixels are sampled from your image so clustering stays instant, even on a phone."],
          ["2 · Cluster", "K-means++ seeding places k centroids, then Lloyd's algorithm repeats assign → update until the colours stop moving."],
          ["3 · Reveal", "Every pixel is repainted with its cluster colour, edges are traced with Sobel gradients — all on a local Canvas."],
        ].map(([t, d]) => (
          <div key={t} className="rounded-2xl bg-slate-900 p-5">
            <h3 className="font-bold text-cyan-300">{t}</h3>
            <p className="mt-1 text-sm text-slate-300">{d}</p>
          </div>
        ))}
      </section>

      <footer className="mt-10 text-center text-xs text-slate-500">
        Built with Next.js + TypeScript + Tailwind CSS · K-means, Sobel &amp; colourfulness metrics written from scratch · No image ever leaves your browser
      </footer>
    </main>
  );
}
