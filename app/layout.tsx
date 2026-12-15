import type { Metadata } from "next";
import "./globals.css";
export const metadata: Metadata = {
  title: "VisionForge — AI Image Lab in Your Browser",
  description: "Run real computer vision on any photo, 100% in your browser: k-means colour clustering, Sobel edge detection, pixel art and segmentation. No uploads, no API keys.",
  keywords: ["k-means image", "edge detection online", "dominant colors extractor", "image segmentation", "computer vision browser", "pixel art generator"],
  openGraph: { title: "VisionForge — In-Browser AI Image Lab", description: "K-means clustering, edge detection and segmentation on any photo — nothing is uploaded.", type: "website" },
};
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (<html lang="en"><body className="bg-slate-950 text-slate-100 antialiased">{children}</body></html>);
}
