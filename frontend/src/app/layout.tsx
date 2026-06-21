import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "MediScope AI | Clinical Intelligence & Analytics Platform",
  description: "Portfolio-grade clinical intelligence platform for automated medical report analysis, multi-label disease prediction, risk assessments, SHAP/LIME explainable AI, and clinical RAG assistance.",
  keywords: ["MediScope AI", "Clinical AI", "Medical Report Analysis", "Explainable AI in Healthcare", "SHAP LIME Healthcare", "Clinical RAG"],
  authors: [{ name: "MediScope AI Engineering Team" }],
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
      suppressHydrationWarning
    >
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
