# VisionForge — AI Image Lab in Your Browser

Run real computer vision on any photo, **100% in your browser**. No uploads, no API keys — your image never leaves your device.

**Live demo:** https://visionforge-dilawars-projects-825d5766.vercel.app/

## What it does

- **K-Means Art** — real ML clustering (k-means++ seeding + Lloyd's algorithm, written from scratch in TypeScript) squeezes any image into 2–12 colours and repaints it as posterized art. Shows iterations and inertia live.
- **Dominant palette** — the cluster colours with their exact share of the image; click to copy a hex, or copy the whole palette as CSS variables.
- **Edge Sketch** — Sobel gradient operator traces every outline in the photo.
- **Pixel Art** — downsample into chunky retro pixels with adjustable block size.
- **Segmentation** — luminance threshold splits foreground from background, with invert.
- **Image analysis** — brightness, contrast (σ), Hasler–Süsstrunk colourfulness and edge density, plus a plain-English verdict.
- **Download** any result as a PNG. A generated sample scene is built in, so it works instantly with no photo handy.

Up to 12,000 pixels are sampled for clustering, so it stays fast even on a phone. Images are analysed at up to 720px on a local Canvas.

## Tech stack

- Next.js 14 (App Router) + React 18
- TypeScript (strict) — k-means, Sobel and colour metrics in `lib/vision.ts`, zero ML/CV libraries
- Tailwind CSS
- Canvas 2D API · fully client-side · deployed on Vercel

## Run locally

```bash
npm install
npm run dev
```

Then open http://localhost:3000. Core math is unit-tested (`test-lib.mts`, 16 tests).

---

Built by [Dilawar Ayaz](https://github.com/dilawarayaz) as part of a daily build-in-public portfolio series.
