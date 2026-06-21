"use client";
import React, { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";

export default function RootPage() {
  const router = useRouter();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [pipelineStep, setPipelineStep] = useState(0);

  // Check login status for custom routing on button click
  const handleGetStarted = () => {
    const token = localStorage.getItem("mediscope_token");
    if (token) {
      router.push("/dashboard");
    } else {
      router.push("/login");
    }
  };

  // 1. Particle network animation (HTML5 Canvas)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animationFrameId: number;
    let width = (canvas.width = window.innerWidth);
    let height = (canvas.height = window.innerHeight);

    const particles: Array<{
      x: number;
      y: number;
      vx: number;
      vy: number;
      r: number;
    }> = [];

    const numParticles = Math.min(Math.floor((width * height) / 15000), 100);

    for (let i = 0; i < numParticles; i++) {
      particles.push({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * 0.5,
        vy: (Math.random() - 0.5) * 0.5,
        r: Math.random() * 2 + 1,
      });
    }

    let mouse = { x: -1000, y: -1000 };

    const handleMouseMove = (e: MouseEvent) => {
      mouse.x = e.clientX;
      mouse.y = e.clientY;
    };

    const handleMouseLeave = () => {
      mouse.x = -1000;
      mouse.y = -1000;
    };

    const handleResize = () => {
      if (!canvas) return;
      width = canvas.width = window.innerWidth;
      height = canvas.height = window.innerHeight;
    };

    window.addEventListener("mousemove", handleMouseMove);
    window.addEventListener("mouseleave", handleMouseLeave);
    window.addEventListener("resize", handleResize);

    const draw = () => {
      ctx.clearRect(0, 0, width, height);

      // Render connection lines
      for (let i = 0; i < particles.length; i++) {
        const p1 = particles[i];
        p1.x += p1.vx;
        p1.y += p1.vy;

        // Bounce boundaries
        if (p1.x < 0 || p1.x > width) p1.vx *= -1;
        if (p1.y < 0 || p1.y > height) p1.vy *= -1;

        // Draw particle node
        ctx.beginPath();
        ctx.arc(p1.x, p1.y, p1.r, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255, 255, 255, 0.15)";
        ctx.fill();

        // Draw connections
        for (let j = i + 1; j < particles.length; j++) {
          const p2 = particles[j];
          const dist = Math.hypot(p1.x - p2.x, p1.y - p2.y);
          if (dist < 120) {
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.strokeStyle = `rgba(255, 255, 255, ${0.1 * (1 - dist / 120)})`;
            ctx.lineWidth = 0.5;
            ctx.stroke();
          }
        }

        // Draw line to mouse
        const mouseDist = Math.hypot(p1.x - mouse.x, p1.y - mouse.y);
        if (mouseDist < 180) {
          ctx.beginPath();
          ctx.moveTo(p1.x, p1.y);
          ctx.lineTo(mouse.x, mouse.y);
          ctx.strokeStyle = `rgba(255, 255, 255, ${0.2 * (1 - mouseDist / 180)})`;
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
      }

      animationFrameId = requestAnimationFrame(draw);
    };

    draw();

    return () => {
      cancelAnimationFrame(animationFrameId);
      window.removeEventListener("mousemove", handleMouseMove);
      window.removeEventListener("mouseleave", handleMouseLeave);
      window.removeEventListener("resize", handleResize);
    };
  }, []);

  // 2. Loop simulation step for clinical pipeline animation
  useEffect(() => {
    const timer = setInterval(() => {
      setPipelineStep((prev) => (prev + 1) % 4);
    }, 3000);
    return () => clearInterval(timer);
  }, []);

  return (
    <main className="relative min-h-screen bg-slate-950 text-slate-100 flex flex-col items-center justify-center px-4 overflow-hidden select-none">
      <style>{`
        @keyframes fadeInUp {
          from {
            opacity: 0;
            transform: translateY(20px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }
        @keyframes reverse-spin {
          from {
            transform: rotate(360deg);
          }
          to {
            transform: rotate(0deg);
          }
        }
        @keyframes progress-bar {
          0% { width: 0%; }
          100% { width: 100%; }
        }
        .animate-fade-in-up {
          animation: fadeInUp 0.8s cubic-bezier(0.16, 1, 0.3, 1) forwards;
          opacity: 0;
        }
        .animate-reverse-spin {
          animation: reverse-spin 10s linear infinite;
        }
        .animate-progress-bar {
          animation: progress-bar 3s linear infinite;
        }
        .animate-fade-in {
          animation: fadeInUp 0.4s ease-out forwards;
        }
      `}</style>

      {/* Animated canvas grid background */}
      <canvas ref={canvasRef} className="absolute inset-0 pointer-events-none z-0" />

      {/* Decorative vertical/horizontal grids lines */}
      <div className="absolute inset-0 bg-[linear-gradient(to_right,#0f172a_1px,transparent_1px),linear-gradient(to_bottom,#0f172a_1px,transparent_1px)] bg-[size:4rem_4rem] [mask-image:radial-gradient(ellipse_60%_50%_at_50%_50%,#000_70%,transparent_100%)] opacity-35 pointer-events-none z-0" />

      {/* Content wrapper */}
      <div className="relative max-w-4xl w-full text-center space-y-12 z-10 py-16">
        
        {/* Animated Header & Logo */}
        <div className="flex flex-col items-center justify-center space-y-4">
          <div className="relative group">
            {/* Pulsing ring outline */}
            <div className="absolute inset-0 rounded-2xl bg-white/5 border border-white/20 scale-110 group-hover:scale-125 transition-all duration-700 animate-spin [animation-duration:15s]" />
            <div className="absolute inset-0 rounded-2xl bg-white/10 border border-white/40 scale-105 group-hover:scale-115 transition-all duration-500 animate-reverse-spin" />
            <img
              src="/mediscope.jpg"
              alt="MediScope Logo"
              className="relative w-24 h-24 rounded-2xl object-cover border border-slate-800 shadow-2xl scale-95 group-hover:scale-100 transition-transform duration-500"
            />
          </div>
          <h1 className="text-5xl md:text-7xl font-extrabold tracking-tighter text-white animate-fade-in-up mt-6 [animation-delay:0.1s]">
            <span className="block bg-gradient-to-b from-white to-slate-400 bg-clip-text text-transparent">
              MediScope AI
            </span>
          </h1>
          <p className="text-xs md:text-sm font-semibold tracking-widest text-slate-500 uppercase animate-fade-in-up [animation-delay:0.2s]">
            Clinical Intelligence & Analytics Platform
          </p>
        </div>

        {/* Short Project Description */}
        <div className="max-w-2xl mx-auto space-y-6">
          <p className="text-lg md:text-xl text-slate-400 leading-relaxed animate-fade-in-up [animation-delay:0.3s]">
            An elite diagnostic support and clinical decision intelligence system. MediScope AI automates medical report parsing, executes multi-label clinical predictions, computes SHAP visual explainability layers, and powers context-grounded retrieval-augmented clinical consultation.
          </p>
        </div>

        {/* Get Started CTA Button */}
        <div className="flex flex-col items-center justify-center animate-fade-in-up [animation-delay:0.4s]">
          <button
            onClick={handleGetStarted}
            className="group relative inline-flex items-center justify-center bg-white hover:bg-slate-100 text-slate-950 font-bold px-10 py-4 rounded-xl active:scale-[0.98] transition-all duration-300 shadow-xl overflow-hidden"
          >
            {/* Sliding background hover transition */}
            <span className="absolute inset-0 rounded-xl bg-slate-200 opacity-0 group-hover:opacity-100 transition-opacity duration-350 pointer-events-none" />
            <span className="relative flex items-center gap-2">
              Access Practitioner Interface
              <svg className="w-5 h-5 group-hover:translate-x-1 transition-transform" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M14 5l7 7m0 0l-7 7m7-7H3" />
              </svg>
            </span>
          </button>
        </div>

        {/* Pipeline Simulation / Interactive Diagnostics Panel */}
        <div className="w-full max-w-2xl mx-auto bg-slate-900/40 border border-slate-900 rounded-2xl p-6 text-left space-y-4 backdrop-blur shadow-2xl animate-fade-in-up [animation-delay:0.5s]">
          <div className="flex justify-between items-center border-b border-slate-900 pb-3">
            <span className="text-xs font-mono text-slate-500 uppercase tracking-widest">Real-time Pipeline Stream</span>
            <div className="flex gap-1.5">
              <div className="w-2 h-2 rounded-full bg-slate-700" />
              <div className="w-2 h-2 rounded-full bg-slate-600" />
              <div className="w-2 h-2 rounded-full bg-slate-500" />
            </div>
          </div>
          
          <div className="min-h-[140px] flex flex-col justify-center space-y-3 font-mono text-xs">
            {pipelineStep === 0 && (
              <div className="space-y-2 animate-fade-in">
                <div className="text-white flex justify-between items-center">
                  <span>&gt; STAGE_01: INGESTING CLINIC CHART FILE</span>
                  <span className="animate-pulse">PROCESSING...</span>
                </div>
                <p className="text-slate-500 text-[11px] leading-relaxed">
                  "Patient presenting for metabolic follow-up. Blood chemistry: fasting glucose 192 mg/dL, HbA1c 8.7%. BP measured at 168/102 mmHg."
                </p>
                <div className="w-full bg-slate-950 h-1.5 rounded overflow-hidden">
                  <div className="h-full bg-white rounded animate-progress-bar" />
                </div>
              </div>
            )}
            {pipelineStep === 1 && (
              <div className="space-y-2 animate-fade-in">
                <div className="text-white flex justify-between items-center">
                  <span>&gt; STAGE_02: EXTRACTING CLINICAL METRICS</span>
                  <span className="text-slate-400">DONE</span>
                </div>
                <div className="grid grid-cols-2 gap-2 text-slate-400">
                  <div>• HbA1c: <strong className="text-white">8.7%</strong></div>
                  <div>• BP Systolic: <strong className="text-white">168 mmHg</strong></div>
                  <div>• Glucose: <strong className="text-white">192 mg/dL</strong></div>
                  <div>• BP Diastolic: <strong className="text-white">102 mmHg</strong></div>
                </div>
              </div>
            )}
            {pipelineStep === 2 && (
              <div className="space-y-2 animate-fade-in">
                <div className="text-white flex justify-between items-center">
                  <span>&gt; STAGE_03: ML DISEASE PREDICTION & RISK SHAP</span>
                  <span className="text-slate-400">PLOTTING</span>
                </div>
                <div className="space-y-1.5">
                  <div className="flex justify-between">
                    <span className="text-slate-400">• Diabetes Mellitus Risk</span>
                    <span className="text-white font-bold">93.5%</span>
                  </div>
                  <div className="w-full bg-slate-950 h-2 rounded-full overflow-hidden">
                    <div className="h-full bg-white rounded-full" style={{ width: "93.5%" }} />
                  </div>
                </div>
              </div>
            )}
            {pipelineStep === 3 && (
              <div className="space-y-2 animate-fade-in">
                <div className="text-white flex justify-between items-center">
                  <span>&gt; STAGE_04: RETRIEVAL-AUGMENTED CONTEXT SEARCH</span>
                  <span className="text-slate-400">READY</span>
                </div>
                <p className="text-slate-400 italic text-[11px] leading-relaxed">
                  "Assistant: Fasting glucose (192) and HbA1c (8.7%) meet standard ADA criteria for Type 2 Diabetes. Recommend immediate lifestyle modifications and Metformin prescription guidelines check."
                </p>
              </div>
            )}
          </div>
        </div>

      </div>
    </main>
  );
}
