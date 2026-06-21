"use client";

import React, { useState, useEffect, useRef } from "react";
import { useRouter } from "next/navigation";
import { patientsApi, reportsApi, predictionsApi, assistantApi } from "@/lib/api";

interface Patient {
  id: string;
  first_name: string;
  last_name: string;
  date_of_birth: string;
  gender: string;
  height: number;
  weight: number;
}

interface Report {
  id: string;
  report_type: string;
  file_path: string;
  extracted_text: string;
  uploaded_at: string;
  original_filename?: string;
  ocr_status?: string;
  summaries: Array<{ summary: string }>;
  entities: Array<{ entity_text: string; entity_type: string; confidence: number }>;
}

interface Prediction {
  predicted_diseases: Record<string, number>;
  overall_risk_score: number;
  risk_category: string;
  explanation?: {
    shap_values: Record<string, Record<string, number>>;
    lime_explanation: Record<string, Record<string, number>>;
    feature_importances: Record<string, number>;
  };
}

interface ChatMsg {
  sender: string;
  message: string;
  created_at: string;
}

export default function DashboardPage() {
  const router = useRouter();
  const [practitionerName, setPractitionerName] = useState("");
  
  // State variables
  const [patients, setPatients] = useState<Patient[]>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedPatient, setSelectedPatient] = useState<Patient | null>(null);
  
  // Add Patient Dialog State
  const [showAddPatient, setShowAddPatient] = useState(false);
  const [pFirstName, setPFirstName] = useState("");
  const [pLastName, setPLastName] = useState("");
  const [pDOB, setPDOB] = useState("");
  const [pGender, setPGender] = useState("male");
  const [pHeight, setPHeight] = useState("");
  const [pWeight, setPWeight] = useState("");
  
  // Reports & Analytics State
  const [reports, setReports] = useState<Report[]>([]);
  const [selectedReport, setSelectedReport] = useState<Report | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [predictionFailed, setPredictionFailed] = useState(false);

  
  // File Upload State
  const [uploadType, setUploadType] = useState("blood");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  
  // Chat RAG State
  const [chatLog, setChatLog] = useState<ChatMsg[]>([]);
  const [chatQuery, setChatQuery] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const chatBottomRef = useRef<HTMLDivElement>(null);
  const welcomeCanvasRef = useRef<HTMLCanvasElement>(null);

  // Global triggers
  const [actionError, setActionError] = useState("");
  const [actionSuccess, setActionSuccess] = useState("");

  // Welcome panel connection network canvas animation
  useEffect(() => {
    if (selectedPatient) return;
    const canvas = welcomeCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animationFrameId: number;
    let width = (canvas.width = canvas.parentElement?.clientWidth || 600);
    let height = (canvas.height = canvas.parentElement?.clientHeight || 500);

    const particles: Array<{
      x: number;
      y: number;
      vx: number;
      vy: number;
      r: number;
    }> = [];

    const numParticles = 40;

    for (let i = 0; i < numParticles; i++) {
      particles.push({
        x: Math.random() * width,
        y: Math.random() * height,
        vx: (Math.random() - 0.5) * 0.4,
        vy: (Math.random() - 0.5) * 0.4,
        r: Math.random() * 1.5 + 1,
      });
    }

    let mouse = { x: -1000, y: -1000 };

    const handleMouseMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();
      mouse.x = e.clientX - rect.left;
      mouse.y = e.clientY - rect.top;
    };

    const handleMouseLeave = () => {
      mouse.x = -1000;
      mouse.y = -1000;
    };

    const handleResize = () => {
      if (!canvas) return;
      width = canvas.width = canvas.parentElement?.clientWidth || 600;
      height = canvas.height = canvas.parentElement?.clientHeight || 500;
    };

    canvas.addEventListener("mousemove", handleMouseMove);
    canvas.addEventListener("mouseleave", handleMouseLeave);
    window.addEventListener("resize", handleResize);

    const draw = () => {
      ctx.clearRect(0, 0, width, height);

      for (let i = 0; i < particles.length; i++) {
        const p1 = particles[i];
        p1.x += p1.vx;
        p1.y += p1.vy;

        if (p1.x < 0 || p1.x > width) p1.vx *= -1;
        if (p1.y < 0 || p1.y > height) p1.vy *= -1;

        ctx.beginPath();
        ctx.arc(p1.x, p1.y, p1.r, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255, 255, 255, 0.08)";
        ctx.fill();

        for (let j = i + 1; j < particles.length; j++) {
          const p2 = particles[j];
          const dist = Math.hypot(p1.x - p2.x, p1.y - p2.y);
          if (dist < 120) {
            ctx.beginPath();
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.strokeStyle = `rgba(255, 255, 255, ${0.05 * (1 - dist / 120)})`;
            ctx.lineWidth = 0.5;
            ctx.stroke();
          }
        }

        const mouseDist = Math.hypot(p1.x - mouse.x, p1.y - mouse.y);
        if (mouseDist < 150) {
          ctx.beginPath();
          ctx.moveTo(p1.x, p1.y);
          ctx.lineTo(mouse.x, mouse.y);
          ctx.strokeStyle = `rgba(255, 255, 255, ${0.1 * (1 - mouseDist / 150)})`;
          ctx.lineWidth = 0.7;
          ctx.stroke();
        }
      }

      animationFrameId = requestAnimationFrame(draw);
    };

    draw();

    return () => {
      cancelAnimationFrame(animationFrameId);
      if (canvas) {
        canvas.removeEventListener("mousemove", handleMouseMove);
        canvas.removeEventListener("mouseleave", handleMouseLeave);
      }
      window.removeEventListener("resize", handleResize);
    };
  }, [selectedPatient]);

  // Authenticate user on load
  useEffect(() => {
    const token = localStorage.getItem("mediscope_token");
    const name = localStorage.getItem("mediscope_user_name");
    if (!token) {
      router.push("/login");
    } else {
      setPractitionerName(name || "Medical Practitioner");
      fetchPatients();
    }
  }, [router]);

  // Scroll RAG chat to bottom
  useEffect(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatLog]);

  // Load report analytics if a report is selected
  useEffect(() => {
    if (selectedReport) {
      setPrediction(null);
      setPredictionFailed(false);
      if (selectedReport.ocr_status === "failed") {
        setPredictionFailed(true);
      } else {
        fetchReportPrediction(selectedReport.id);
      }
    } else {
      setPrediction(null);
      setPredictionFailed(false);
    }
  }, [selectedReport]);

  useEffect(() => {
    if (!selectedReport || prediction || predictionFailed || selectedReport.ocr_status === "failed") {
      return;
    }

    let pollCount = 0;
    const interval = setInterval(async () => {
      pollCount += 1;
      if (pollCount >= 15) { // 15 attempts * 2 seconds = 30 seconds
        clearInterval(interval);
        setPredictionFailed(true);
        return;
      }
      try {
        const pred = await predictionsApi.getForReport(selectedReport.id);
        if (pred) {
          setPrediction(pred);
          clearInterval(interval);
        }
      } catch (err) {
        // Keep polling
      }
    }, 2000);

    return () => clearInterval(interval);
  }, [selectedReport, prediction, predictionFailed]);


  const fetchPatients = async () => {
    try {
      const list = await patientsApi.list();
      setPatients(list);
    } catch (err: any) {
      setActionError(err.message || "Failed to load patients");
    }
  };

  const handlePatientSelect = async (patient: Patient) => {
    setSelectedPatient(patient);
    setSelectedReport(null);
    setPrediction(null);
    setChatLog([]);
    try {
      const reportsList = await reportsApi.listForPatient(patient.id);
      setReports(reportsList);
      
      const chatHistory = await assistantApi.getHistory(patient.id);
      setChatLog(chatHistory);
    } catch (err: any) {
      setActionError("Failed to fetch records for the selected patient");
    }
  };

  const handleAddPatient = async (e: React.FormEvent) => {
    e.preventDefault();
    setActionError("");
    setActionSuccess("");
    try {
      const newPatient = await patientsApi.create({
        first_name: pFirstName,
        last_name: pLastName,
        date_of_birth: pDOB,
        gender: pGender,
        height: parseFloat(pHeight),
        weight: parseFloat(pWeight),
      });
      setPatients([newPatient, ...patients]);
      setSelectedPatient(newPatient);
      setReports([]);
      setPrediction(null);
      
      setShowAddPatient(false);
      setPFirstName("");
      setPLastName("");
      setPDOB("");
      setPHeight("");
      setPWeight("");
      setActionSuccess("Patient registered successfully!");
    } catch (err: any) {
      setActionError(err.message || "Failed to register patient");
    }
  };

  const handleFileUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedPatient || !selectedFile) return;

    setUploading(true);
    setActionError("");
    setActionSuccess("");
    
    try {
      const uploadedReport = await reportsApi.upload(
        selectedPatient.id,
        uploadType,
        selectedFile
      );
      setReports([uploadedReport, ...reports]);
      setSelectedReport(uploadedReport);
      setSelectedFile(null);
      // Reset input element
      const fileInput = document.getElementById("file-input") as HTMLInputElement;
      if (fileInput) fileInput.value = "";
      
      setActionSuccess("Report uploaded. Background analytics scheduled.");
      
      // Poll prediction after 3 seconds to let background pipeline finish
      setTimeout(async () => {
        try {
          const reportsList = await reportsApi.listForPatient(selectedPatient.id);
          setReports(reportsList);
          const updatedReport = reportsList.find((r: any) => r.id === uploadedReport.id);
          if (updatedReport) {
            setSelectedReport(updatedReport);
          }
        } catch (e) {}
      }, 3500);

    } catch (err: any) {
      setActionError(err.message || "Report upload failed");
    } finally {
      setUploading(false);
    }
  };

  const fetchReportPrediction = async (reportId: string) => {
    try {
      const pred = await predictionsApi.getForReport(reportId);
      setPrediction(pred);
    } catch (err) {
      // In case background execution is still running
      setPrediction(null);
    }
  };

  const handleSendChat = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedPatient || !chatQuery.trim()) return;

    const userMessage = chatQuery;
    setChatQuery("");
    
    // Optimistic update
    const tempMsg: ChatMsg = {
      sender: "user",
      message: userMessage,
      created_at: new Date().toISOString()
    };
    setChatLog((prev) => [...prev, tempMsg]);
    setChatLoading(true);

    try {
      const answerMsg = await assistantApi.chat(selectedPatient.id, userMessage);
      setChatLog((prev) => [...prev, answerMsg]);
    } catch (err: any) {
      setActionError("Clinical Assistant failed to answer");
    } finally {
      setChatLoading(false);
    }
  };

  const handleLogout = () => {
    localStorage.clear();
    router.push("/login");
  };

  // Filter patients based on query
  const filteredPatients = patients.filter((p) =>
    `${p.first_name} ${p.last_name}`.toLowerCase().includes(searchQuery.toLowerCase())
  );

  return (
    <div className="flex h-screen bg-slate-950 text-slate-100 font-sans overflow-hidden">
      <style>{`
        @keyframes fadeInUp {
          from {
            opacity: 0;
            transform: translateY(12px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }
        @keyframes reverse-spin {
          from { transform: rotate(360deg); }
          to { transform: rotate(0deg); }
        }
        .animate-fade-in-up {
          animation: fadeInUp 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
          opacity: 0;
        }
        .animate-reverse-spin {
          animation: reverse-spin 10s linear infinite;
        }
      `}</style>
      {/* 1. LEFT SIDEBAR: PATIENTS & SETTINGS */}
      <aside className="w-80 border-r border-slate-900 bg-slate-900/40 flex flex-col h-full shrink-0">
        {/* Sidebar Header */}
        <div className="p-6 border-b border-slate-900 flex justify-between items-center bg-slate-950/20">
          <div className="flex items-center gap-2">
            <img 
              src="/mediscope.jpg" 
              alt="MediScope AI Logo" 
              className="w-8 h-8 rounded-lg object-cover border border-slate-800"
            />
            <span className="font-bold text-lg tracking-tight text-white">
              MediScope AI
            </span>
          </div>
          <button 
            onClick={handleLogout}
            className="text-slate-500 hover:text-red-400 transition-colors p-1.5 hover:bg-slate-900 rounded-lg"
            title="Log Out"
          >
            <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M17 16l4-4m0 0l-4-4m4 4H7m6 4v1a3 3 0 01-3 3H6a3 3 0 01-3-3V7a3 3 0 013-3h4a3 3 0 013 3v1" />
            </svg>
          </button>
        </div>

        {/* Search & Action Bar */}
        <div className="p-4 space-y-3">
          <button
            onClick={() => setShowAddPatient(true)}
            className="w-full flex items-center justify-center gap-2 bg-white hover:bg-slate-200 text-slate-950 font-bold py-2.5 px-4 rounded-xl active:scale-[0.98] transition-all text-sm"
          >
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
            </svg>
            <span>Register New Patient</span>
          </button>
          
          <div className="relative">
            <input
              type="text"
              placeholder="Search patient file..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full bg-slate-950/80 border border-slate-800 rounded-xl pl-10 pr-4 py-2 text-sm text-slate-200 placeholder-slate-600 focus:outline-none focus:border-white transition-colors"
            />
            <svg className="w-4 h-4 text-slate-600 absolute left-3.5 top-3" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
            </svg>
          </div>
        </div>

        {/* Patients List */}
        <div className="flex-1 overflow-y-auto px-2 space-y-1">
          {filteredPatients.map((patient) => {
            const isSelected = selectedPatient?.id === patient.id;
            return (
              <button
                key={patient.id}
                onClick={() => handlePatientSelect(patient)}
                className={`w-full text-left p-3.5 rounded-xl transition-all flex items-center gap-3 border ${
                  isSelected
                    ? "bg-slate-850 border-slate-700 text-slate-100"
                    : "border-transparent text-slate-400 hover:bg-slate-900/60 hover:text-slate-200"
                }`}
              >
                <div className={`p-2 rounded-lg ${isSelected ? "bg-slate-800 text-white" : "bg-slate-950 text-slate-500"}`}>
                  <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
                  </svg>
                </div>
                <div>
                  <h4 className="font-semibold text-sm">{patient.first_name} {patient.last_name}</h4>
                  <p className="text-xs opacity-75 mt-0.5 capitalize">{patient.gender} • DOB {new Date(patient.date_of_birth).toLocaleDateString()}</p>
                </div>
              </button>
            );
          })}
          {filteredPatients.length === 0 && (
            <div className="text-center py-8 text-slate-600 text-sm">
              No patients registered matching search.
            </div>
          )}
        </div>

        {/* Practitioner footer info */}
        <div className="p-4 border-t border-slate-900 bg-slate-950/20 text-xs text-slate-500 flex items-center gap-2">
          <div className="w-2.5 h-2.5 rounded-full bg-white animate-pulse" />
          <span>Active: {practitionerName}</span>
        </div>
      </aside>

      {/* 2. MIDDLE PANEL: PATIENT FILE & ANALYSIS */}
      <section className="flex-1 flex flex-col h-full bg-slate-950 relative overflow-y-auto">
        {/* Banner errors/successes */}
        {actionError && (
          <div className="m-4 p-4 bg-red-500/10 border border-red-500/20 text-red-400 rounded-xl text-sm flex justify-between items-center">
            <span>{actionError}</span>
            <button onClick={() => setActionError("")} className="hover:text-red-300">✕</button>
          </div>
        )}
        {actionSuccess && (
          <div className="m-4 p-4 bg-slate-800 border border-slate-700 text-slate-200 rounded-xl text-sm flex justify-between items-center">
            <span>{actionSuccess}</span>
            <button onClick={() => setActionSuccess("")} className="hover:text-slate-400">✕</button>
          </div>
        )}

        {selectedPatient ? (
          <div className="p-8 space-y-8 flex-1 pb-16 animate-fade-in-up">
            {/* Patient Header Details */}
            <div className="bg-slate-900/40 border border-slate-900 rounded-2xl p-6 flex flex-wrap justify-between items-center gap-6 backdrop-blur">
              <div>
                <span className="text-xs font-semibold text-slate-400 uppercase tracking-widest">Selected Clinical Record</span>
                <h2 className="text-2xl font-bold mt-1 text-slate-100">{selectedPatient.first_name} {selectedPatient.last_name}</h2>
                <div className="flex gap-4 text-sm text-slate-400 mt-2">
                  <span>Gender: <strong className="text-slate-200 capitalize">{selectedPatient.gender}</strong></span>
                  <span>Height: <strong className="text-slate-200">{selectedPatient.height} cm</strong></span>
                  <span>Weight: <strong className="text-slate-200">{selectedPatient.weight} kg</strong></span>
                  <span>BMI: <strong className="text-slate-200">{(selectedPatient.weight / ((selectedPatient.height / 100) ** 2)).toFixed(1)}</strong></span>
                </div>
              </div>
              <div className="flex gap-2">
                <button
                  onClick={() => {
                    const fileInput = document.getElementById("file-input");
                    fileInput?.click();
                  }}
                  className="bg-slate-900 border border-slate-800 hover:border-slate-700 text-slate-300 py-2 px-4 rounded-xl text-sm transition-all"
                >
                  Quick Upload Report
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
              {/* Left column: Reports history & File uploader (size 5) */}
              <div className="lg:col-span-5 space-y-6">
                {/* File Upload card */}
                <div className="bg-slate-900/20 border border-slate-900 rounded-2xl p-6">
                  <h3 className="text-lg font-bold mb-4">Upload Medical Report</h3>
                  <form onSubmit={handleFileUpload} className="space-y-4">
                    <div>
                      <label className="block text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2">Report Type</label>
                      <select
                        value={uploadType}
                        onChange={(e) => setUploadType(e.target.value)}
                        className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-sm text-slate-200"
                      >
                        <option value="blood">Blood Panel Analysis</option>
                        <option value="mri">MRI Report</option>
                        <option value="ct">CT Scan Report</option>
                        <option value="x-ray">Chest X-Ray findings</option>
                        <option value="doctor_notes">Physician Clinical Notes</option>
                      </select>
                    </div>
                    <div>
                      <label className="block text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2">Select File (TXT, PDF, PNG, JPG)</label>
                      <input
                        type="file"
                        id="file-input"
                        required
                        onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                        className="w-full text-sm text-slate-500 file:mr-4 file:py-2 file:px-4 file:rounded-xl file:border-0 file:text-sm file:font-semibold file:bg-slate-800 file:text-white file:cursor-pointer hover:file:bg-slate-700 file:transition-colors"
                      />
                    </div>
                    <button
                      type="submit"
                      disabled={uploading || !selectedFile}
                      className="w-full bg-slate-800 hover:bg-slate-700 text-white border border-slate-700 font-medium py-2 px-4 rounded-xl text-sm transition-all flex items-center justify-center gap-2 disabled:opacity-50"
                    >
                      {uploading ? "Analyzing Report OCR..." : "Process Report"}
                    </button>
                  </form>
                </div>

                {/* Reports History */}
                <div className="bg-slate-900/20 border border-slate-900 rounded-2xl p-6">
                  <h3 className="text-lg font-bold mb-4">Patient Charts & Reports</h3>
                  <div className="space-y-3">
                    {reports.map((report) => {
                      const isSelected = selectedReport?.id === report.id;
                      return (
                        <button
                          key={report.id}
                          onClick={() => setSelectedReport(report)}
                          className={`w-full text-left p-4 rounded-xl border transition-all flex justify-between items-center ${
                            isSelected
                              ? "bg-slate-900 border-slate-700 text-slate-100"
                              : "bg-slate-950/40 border-slate-900 hover:border-slate-800 text-slate-400 hover:text-slate-200"
                          }`}
                        >
                          <div>
                            <span className="text-xs text-slate-400 font-medium uppercase tracking-wider capitalize">{report.report_type} Report</span>
                            <h4 className="font-semibold text-sm text-slate-200 mt-0.5">Uploaded {new Date(report.uploaded_at).toLocaleDateString()}</h4>
                          </div>
                          <svg className="w-5 h-5 text-slate-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                          </svg>
                        </button>
                      );
                    })}
                    {reports.length === 0 && (
                      <div className="text-center py-8 text-slate-600 text-sm">
                        No medical reports found. Upload a report to generate AI insights.
                      </div>
                    )}
                  </div>
                </div>
              </div>

              {/* Right column: Analytics display (size 7) */}
              <div className="lg:col-span-7 space-y-6">
                {selectedReport ? (
                  <div className="space-y-6 animate-fade-in-up">
                    {/* Report NLP Summary */}
                    {selectedReport.summaries && selectedReport.summaries.length > 0 && (
                      <div className="bg-slate-900/40 border border-slate-900 rounded-2xl p-6 relative overflow-hidden">
                        <div className="absolute top-0 right-0 bg-slate-800 border-l border-b border-slate-700 rounded-bl-xl px-3 py-1 text-xs text-slate-200 font-semibold uppercase tracking-wider">
                          NLP Summary
                        </div>
                        <h4 className="text-sm font-semibold text-slate-400 uppercase tracking-widest mb-3">Clinical Interpretation</h4>
                        <p className="text-slate-200 text-sm leading-relaxed italic">
                          "{selectedReport.summaries[0].summary}"
                        </p>
                      </div>
                    )}

                    {/* Multi-label Disease Predictions & Risk Gauge */}
                    {prediction ? (
                      <div className="bg-slate-900/20 border border-slate-900 rounded-2xl p-6 space-y-6">
                        <div className="flex justify-between items-center">
                          <h3 className="text-lg font-bold">Clinical Prediction & Disease Risk</h3>
                          <div className={`px-3 py-1 rounded-full text-xs font-bold uppercase tracking-wider ${
                            prediction.risk_category === "high" 
                              ? "bg-red-500/10 text-red-400 border border-red-500/20" 
                              : (prediction.risk_category === "medium" 
                                  ? "bg-amber-500/10 text-amber-400 border border-amber-500/20" 
                                  : "bg-slate-800 text-slate-200 border border-slate-700")
                          }`}>
                            {prediction.risk_category} Risk
                          </div>
                        </div>

                        {/* Progress bars */}
                        <div className="space-y-4">
                          {Object.entries(prediction.predicted_diseases).map(([disease, prob]) => {
                            const percent = (prob * 100).toFixed(0);
                            return (
                              <div key={disease} className="space-y-1.5">
                                <div className="flex justify-between text-sm">
                                  <span className="capitalize font-semibold text-slate-300">{disease.replace("_", " ")}</span>
                                  <span className="text-white font-bold">{percent}%</span>
                                </div>
                                <div className="w-full bg-slate-950 rounded-full h-2 border border-slate-900 overflow-hidden">
                                  <div
                                    className={`h-full rounded-full transition-all duration-500 ${
                                      prob > 0.6 
                                        ? "bg-red-500" 
                                        : (prob > 0.3 
                                            ? "bg-amber-500" 
                                            : "bg-white")
                                    }`}
                                    style={{ width: `${percent}%` }}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>

                        {/* Explainable AI Visualizer (SHAP surrogate bars) */}
                        {prediction.explanation && (
                          <div className="mt-8 border-t border-slate-900 pt-6 space-y-4">
                            <div>
                              <h4 className="text-sm font-semibold text-slate-300">Explainable AI (XAI) Insight</h4>
                              <p className="text-xs text-slate-500 mt-1">SHAP Feature Impact weights detailing positive/negative class contribution factors.</p>
                            </div>
                            
                            <div className="space-y-3 bg-slate-950/60 p-4 border border-slate-900 rounded-xl">
                              {Object.entries(prediction.explanation.feature_importances)
                                .sort((a, b) => b[1] - a[1]) // Sort descending
                                .slice(0, 5) // Top 5
                                .map(([feat, imp]) => {
                                  const widthPercent = Math.min(Math.max(imp * 100 * 2, 5), 100); // Scale up for visual impact
                                  return (
                                    <div key={feat} className="flex items-center gap-3 text-xs">
                                      <span className="w-24 text-slate-400 uppercase tracking-wider text-right font-medium">{feat.replace("_", " ")}</span>
                                      <div className="flex-1 bg-slate-900 h-3 rounded overflow-hidden relative">
                                        <div
                                          className="h-full bg-white rounded"
                                          style={{ width: `${widthPercent}%` }}
                                        />
                                      </div>
                                      <span className="w-10 text-white font-bold text-left">{imp.toFixed(3)}</span>
                                    </div>
                                  );
                                })}
                            </div>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="text-center py-6 text-slate-600 text-sm">
                        {predictionFailed ? (
                          <span className="text-red-400 font-semibold">Prediction generation failed</span>
                        ) : (
                          "Calculating risk predictions... (please wait if report is recently uploaded)."
                        )}
                      </div>
                    )}


                    {/* Report Entities */}
                    {selectedReport.entities && selectedReport.entities.length > 0 && (
                      <div className="bg-slate-900/20 border border-slate-900 rounded-2xl p-6">
                        <h3 className="text-lg font-bold mb-4">Extracted Medical Entities</h3>
                        <div className="flex flex-wrap gap-2">
                          {selectedReport.entities.map((ent, idx) => {
                            let badgeColor = "bg-slate-800 text-slate-400 border-slate-700";
                            if (ent.entity_type === "Disease") badgeColor = "bg-red-500/10 text-red-400 border-red-500/20";
                            else if (ent.entity_type === "Symptom") badgeColor = "bg-amber-500/10 text-amber-400 border-amber-500/20";
                            else if (ent.entity_type === "Medication") badgeColor = "bg-blue-500/10 text-blue-400 border-blue-500/20";
                            else if (ent.entity_type === "LabValue") badgeColor = "bg-slate-800 text-slate-200 border-slate-700";
                            else if (ent.entity_type === "Procedure") badgeColor = "bg-indigo-500/10 text-indigo-400 border-indigo-500/20";

                            return (
                              <span
                                key={idx}
                                className={`inline-flex items-center px-3 py-1 rounded-lg text-xs font-semibold border ${badgeColor}`}
                                title={`Confidence: ${(ent.confidence * 100).toFixed(0)}%`}
                              >
                                {ent.entity_text}
                                <span className="opacity-60 font-normal ml-1.5 uppercase text-[9px]">{ent.entity_type}</span>
                              </span>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {/* Extracted Report Text Preview */}
                    <div className="bg-slate-900/20 border border-slate-900 rounded-2xl p-6">
                      <h3 className="text-lg font-bold mb-3">Extracted Document Text</h3>
                      {selectedReport.ocr_status === "failed" && (
                        <div className="mb-4 p-4 bg-red-500/10 border border-red-500/20 text-red-400 rounded-xl text-sm font-semibold flex items-center gap-2">
                          <svg className="w-5 h-5 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                          </svg>
                          <span>OCR extraction failed</span>
                        </div>
                      )}
                      <div className="bg-slate-950 border border-slate-900 rounded-xl p-4 max-h-60 overflow-y-auto text-sm text-slate-400 font-mono leading-relaxed whitespace-pre-line">
                        {selectedReport.extracted_text}
                      </div>
                    </div>

                  </div>
                ) : (
                  <div className="bg-slate-900/10 border border-dashed border-slate-800 rounded-2xl p-12 text-center text-slate-500 flex flex-col items-center justify-center min-h-[400px]">
                    <svg className="w-12 h-12 text-slate-700 mb-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                    </svg>
                    <h4 className="font-bold text-slate-400 text-lg">No Active Report Selected</h4>
                    <p className="text-sm max-w-sm mt-1">Select a report from the patient's record sidebar on the left, or upload a new clinic file to compute predictive diagnostics.</p>
                  </div>
                )}
              </div>
            </div>
          </div>
        ) : (
          <div className="flex-1 flex flex-col items-center justify-center p-12 text-center text-slate-500 min-h-[500px] relative overflow-hidden">
            {/* Interactive Welcome Canvas */}
            <canvas ref={welcomeCanvasRef} className="absolute inset-0 pointer-events-none z-0" />
            <div className="absolute inset-0 bg-[linear-gradient(to_right,#0f172a_1px,transparent_1px),linear-gradient(to_bottom,#0f172a_1px,transparent_1px)] bg-[size:3rem_3rem] opacity-20 pointer-events-none z-0" />
            
            <div className="relative z-10 flex flex-col items-center justify-center space-y-4 animate-fade-in-up">
              <div className="relative group mb-2">
                <div className="absolute inset-0 rounded-2xl bg-white/5 border border-white/10 scale-125 animate-spin [animation-duration:15s]" />
                <div className="absolute inset-0 rounded-2xl bg-white/10 border border-white/20 scale-112 animate-reverse-spin" />
                <img 
                  src="/mediscope.jpg" 
                  alt="MediScope AI Logo" 
                  className="relative w-20 h-20 rounded-2xl object-cover border border-slate-800 shadow-xl"
                />
              </div>
              <h3 className="text-2xl font-bold text-white tracking-tight">Welcome to MediScope AI Portal</h3>
              <p className="text-sm text-slate-400 max-w-md mt-1 leading-relaxed">
                Please select a patient from the registry sidebar on the left, or register a new patient chart to access multimodal prediction metrics, explainable AI diagnostics, and the Retrieval-Augmented Clinical Assistant.
              </p>
            </div>
          </div>
        )}
      </section>

      {/* 3. RIGHT PANEL: CLINICAL RAG ASSISTANT */}
      {selectedPatient && (
        <aside className="w-96 border-l border-slate-900 bg-slate-900/40 flex flex-col h-full shrink-0">
          <div className="p-6 border-b border-slate-900 bg-slate-950/20">
            <h3 className="font-bold text-sm text-slate-400 uppercase tracking-widest">Clinical RAG Assistant</h3>
            <h2 className="text-lg font-bold text-slate-100 mt-1">AI Consultation</h2>
            <p className="text-xs text-slate-500 mt-0.5">Chatbot assistant querying this patient's indexed chart evidence.</p>
          </div>

          {/* Chat Messages Log */}
          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            <div className="p-3 bg-slate-900 border border-slate-800 text-slate-300 rounded-xl text-xs leading-relaxed">
              Ask anything regarding the patient's records. For example: 
              <ul className="list-disc list-inside mt-1 font-semibold space-y-0.5">
                <li>"Why is diabetes risk high?"</li>
                <li>"What evidence supports the predictions?"</li>
                <li>"Is Lisinopril mentioned in the reports?"</li>
              </ul>
            </div>
            
            {chatLog.map((msg, idx) => {
              const isUser = msg.sender === "user";
              return (
                <div key={idx} className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
                  <div className={`max-w-[85%] rounded-2xl p-4 text-sm border ${
                    isUser
                      ? "bg-slate-800 border-slate-700 text-slate-100 rounded-tr-none"
                      : "bg-slate-900 border-slate-800 text-slate-300 rounded-tl-none"
                  }`}>
                    <p className="whitespace-pre-line leading-relaxed">{msg.message}</p>
                    <span className="text-[10px] text-slate-500 mt-1.5 block text-right">
                      {new Date(msg.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                    </span>
                  </div>
                </div>
              );
            })}
            
            {chatLoading && (
              <div className="flex justify-start">
                <div className="bg-slate-900 border border-slate-800 text-slate-500 rounded-2xl rounded-tl-none p-4 text-sm flex items-center gap-2">
                  <div className="w-1.5 h-1.5 rounded-full bg-white animate-bounce" />
                  <div className="w-1.5 h-1.5 rounded-full bg-white animate-bounce [animation-delay:0.2s]" />
                  <div className="w-1.5 h-1.5 rounded-full bg-white animate-bounce [animation-delay:0.4s]" />
                  <span>Reviewing evidence...</span>
                </div>
              </div>
            )}
            
            <div ref={chatBottomRef} />
          </div>

          {/* Chat Form Input */}
          <div className="p-4 border-t border-slate-900 bg-slate-950/20">
            <form onSubmit={handleSendChat} className="flex gap-2">
              <input
                type="text"
                value={chatQuery}
                onChange={(e) => setChatQuery(e.target.value)}
                placeholder="Ask assistant regarding chart..."
                className="flex-1 bg-slate-950 border border-slate-850 rounded-xl px-4 py-2 text-sm text-slate-200 placeholder-slate-600 focus:outline-none focus:border-white transition-colors"
              />
              <button
                type="submit"
                disabled={chatLoading || !chatQuery.trim()}
                className="bg-white hover:bg-slate-200 text-slate-950 font-bold p-2.5 rounded-xl transition-all disabled:opacity-50"
              >
                <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M14 5l7 7m0 0l-7 7m7-7H3" />
                </svg>
              </button>
            </form>
          </div>
        </aside>
      )}

      {/* 4. MODAL DIALOG: ADD PATIENT REGISTRY */}
      {showAddPatient && (
        <div className="fixed inset-0 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4 z-50 animate-fade-in">
          <div className="bg-slate-900 border border-slate-800 rounded-2xl max-w-md w-full p-6 shadow-2xl space-y-6">
            <div>
              <h3 className="text-xl font-bold text-slate-100">Register Patient Record</h3>
              <p className="text-xs text-slate-400 mt-1">Initiate a new patient file database entry.</p>
            </div>
            
            <form onSubmit={handleAddPatient} className="space-y-4">
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">First Name</label>
                  <input
                    type="text"
                    required
                    value={pFirstName}
                    onChange={(e) => setPFirstName(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-sm text-slate-200 placeholder-slate-650"
                    placeholder="John"
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">Last Name</label>
                  <input
                    type="text"
                    required
                    value={pLastName}
                    onChange={(e) => setPLastName(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-sm text-slate-200 placeholder-slate-650"
                    placeholder="Doe"
                  />
                </div>
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">Date of Birth</label>
                <input
                  type="date"
                  required
                  value={pDOB}
                  onChange={(e) => setPDOB(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-sm text-slate-200"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">Gender</label>
                <select
                  value={pGender}
                  onChange={(e) => setPGender(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-sm text-slate-200"
                >
                  <option value="male">Male</option>
                  <option value="female">Female</option>
                  <option value="other">Other</option>
                </select>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">Height (cm)</label>
                  <input
                    type="number"
                    step="0.1"
                    required
                    value={pHeight}
                    onChange={(e) => setPHeight(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-sm text-slate-200 placeholder-slate-650"
                    placeholder="175"
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">Weight (kg)</label>
                  <input
                    type="number"
                    step="0.1"
                    required
                    value={pWeight}
                    onChange={(e) => setPWeight(e.target.value)}
                    className="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-sm text-slate-200 placeholder-slate-650"
                    placeholder="75"
                  />
                </div>
              </div>

              <div className="flex gap-3 justify-end pt-2">
                <button
                  type="button"
                  onClick={() => setShowAddPatient(false)}
                  className="bg-slate-950 hover:bg-slate-900 border border-slate-800 hover:border-slate-700 text-slate-400 hover:text-slate-300 py-2 px-4 rounded-xl text-sm transition-all"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="bg-white hover:bg-slate-200 text-slate-950 font-bold py-2 px-6 rounded-xl text-sm transition-all"
                >
                  Register Chart
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

// Extension to Number to clip values
declare global {
  interface Number {
    clip(min: number, max: number): number;
  }
}
Number.prototype.clip = function (min: number, max: number): number {
  return Math.min(Math.max(this.valueOf(), min), max);
};
