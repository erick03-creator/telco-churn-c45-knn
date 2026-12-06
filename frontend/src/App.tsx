import React, { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';

interface CustomerFormData {
  gender: string;
  SeniorCitizen: number;
  Partner: string;
  Dependents: string;
  tenure: number;
  PhoneService: string;
  MultipleLines: string;
  InternetService: string;
  OnlineSecurity: string;
  OnlineBackup: string;
  DeviceProtection: string;
  TechSupport: string;
  StreamingTV: string;
  StreamingMovies: string;
  Contract: string;
  PaperlessBilling: string;
  PaymentMethod: string;
  MonthlyCharges: number;
  TotalCharges: number;
}

interface PredictionResponse {
  prediction: 'Yes' | 'No';
  risk_label: string;
  path: string[];
  knn_prediction?: 'Yes' | 'No';
  knn_risk_label?: string;
  knn_votes?: string;
}

interface ModelComparisonItem {
  name: string;
  accuracy: number;
  precision_yes: number;
  recall_yes: number;
  f1_yes: number;
  kappa: number;
  test_time_sec: number;
}

const API_BASE = 'http://127.0.0.1:8000';

const DEFAULT_MODELS: ModelComparisonItem[] = [
  {
    name: 'C4.5 (Python)',
    accuracy: 74.95,
    precision_yes: 52.48,
    recall_yes: 59.36,
    f1_yes: 55.71,
    kappa: 0.3833,
    test_time_sec: 0.1,
  },
  {
    name: 'KNN K=5 / IBk (WEKA)',
    accuracy: 75.02,
    precision_yes: 52.8,
    recall_yes: 55.1,
    f1_yes: 53.9,
    kappa: 0.368,
    test_time_sec: 1.6,
  },
];

const ZERO_FORM: CustomerFormData = {
  gender: 'Female',
  SeniorCitizen: 0,
  Partner: 'Yes',
  Dependents: 'No',
  tenure: 0,
  PhoneService: 'Yes',
  MultipleLines: 'No',
  InternetService: 'Fiber optic',
  OnlineSecurity: 'No internet service',
  OnlineBackup: 'No',
  DeviceProtection: 'No',
  TechSupport: 'No',
  StreamingTV: 'No',
  StreamingMovies: 'No',
  Contract: 'Month-to-month',
  PaperlessBilling: 'Yes',
  PaymentMethod: 'Electronic check',
  MonthlyCharges: 0,
  TotalCharges: 0,
};

const fieldClass =
  'w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs sm:text-sm text-slate-900 shadow-2xs transition focus:border-[#0F294A] focus:ring-3 focus:ring-[#0F294A]/15 focus:outline-none';

const numberFieldClass = `${fieldClass} [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none`;

const labelClass = 'block text-xs font-bold text-slate-700';

function parseNonNegativeNumber(raw: string): number {
  const normalized = raw.trim().replace(',', '.');
  if (normalized === '') return 0;
  const parsed = Number(normalized);
  return Number.isFinite(parsed) ? Math.max(0, parsed) : 0;
}

export const App: React.FC = () => {
  const [form, setForm] = useState<CustomerFormData>(ZERO_FORM);
  const [tenureInput, setTenureInput] = useState<string>('');
  const [monthlyInput, setMonthlyInput] = useState<string>('');
  const [totalInput, setTotalInput] = useState<string>('');

  const [autoTotalCharges, setAutoTotalCharges] = useState(false);
  const [hasPredicted, setHasPredicted] = useState(false);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [models, setModels] = useState<ModelComparisonItem[]>(DEFAULT_MODELS);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [treeError, setTreeError] = useState(false);
  const [treeTick, setTreeTick] = useState(0);
  const [isTreeModalOpen, setIsTreeModalOpen] = useState(false);
  const [fitToScreen, setFitToScreen] = useState(true);
  const [isCursorInside, setIsCursorInside] = useState(false);
  const [isScrolled, setIsScrolled] = useState(false);

  const glowMainRef = useRef<HTMLDivElement | null>(null);
  const glowTrail1Ref = useRef<HTMLDivElement | null>(null);
  const glowTrail2Ref = useRef<HTMLDivElement | null>(null);
  const glowTrail3Ref = useRef<HTMLDivElement | null>(null);

  const targetPos = useRef({ x: 0, y: 0 });
  const posMain = useRef({ x: 0, y: 0 });
  const posTrail1 = useRef({ x: 0, y: 0 });
  const posTrail2 = useRef({ x: 0, y: 0 });
  const posTrail3 = useRef({ x: 0, y: 0 });

  const muatPerbandingan = useCallback(() => {
    fetch(`${API_BASE}/comparison`)
      .then((res) => res.json())
      .then((data: { models?: ModelComparisonItem[] }) => {
        if (data.models && data.models.length > 0) {
          setModels(data.models);
        }
      })
      .catch(() => {
        // Pertahankan DEFAULT_MODELS bila backend belum merespons
      });
  }, []);

  useEffect(() => {
    const handleScroll = () => {
      setIsScrolled(window.scrollY > 20);
    };
    handleScroll();
    window.addEventListener('scroll', handleScroll, { passive: true });
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  useEffect(() => {
    muatPerbandingan();
    window.addEventListener('focus', muatPerbandingan);
    return () => window.removeEventListener('focus', muatPerbandingan);
  }, [muatPerbandingan]);

  useEffect(() => {
    if (!isTreeModalOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIsTreeModalOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isTreeModalOpen]);

  useEffect(() => {
    let animationFrameId: number;

    const animateGlow = () => {
      posMain.current.x += (targetPos.current.x - posMain.current.x) * 0.14;
      posMain.current.y += (targetPos.current.y - posMain.current.y) * 0.14;

      posTrail1.current.x += (posMain.current.x - posTrail1.current.x) * 0.16;
      posTrail1.current.y += (posMain.current.y - posTrail1.current.y) * 0.16;

      posTrail2.current.x += (posTrail1.current.x - posTrail2.current.x) * 0.16;
      posTrail2.current.y += (posTrail1.current.y - posTrail2.current.y) * 0.16;

      posTrail3.current.x += (posTrail2.current.x - posTrail3.current.x) * 0.16;
      posTrail3.current.y += (posTrail2.current.y - posTrail3.current.y) * 0.16;

      if (glowMainRef.current) {
        glowMainRef.current.style.transform = `translate3d(${posMain.current.x - 40}px, ${posMain.current.y - 40}px, 0)`;
      }
      if (glowTrail1Ref.current) {
        glowTrail1Ref.current.style.transform = `translate3d(${posTrail1.current.x - 30}px, ${posTrail1.current.y - 30}px, 0)`;
      }
      if (glowTrail2Ref.current) {
        glowTrail2Ref.current.style.transform = `translate3d(${posTrail2.current.x - 22}px, ${posTrail2.current.y - 22}px, 0)`;
      }
      if (glowTrail3Ref.current) {
        glowTrail3Ref.current.style.transform = `translate3d(${posTrail3.current.x - 14}px, ${posTrail3.current.y - 14}px, 0)`;
      }

      animationFrameId = requestAnimationFrame(animateGlow);
    };

    animationFrameId = requestAnimationFrame(animateGlow);
    return () => cancelAnimationFrame(animationFrameId);
  }, []);

  const handleHeroMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    if (!isCursorInside) {
      posMain.current = { x, y };
      posTrail1.current = { x, y };
      posTrail2.current = { x, y };
      posTrail3.current = { x, y };
      setIsCursorInside(true);
    }
    targetPos.current = { x, y };
  };

  const handleHeroMouseLeave = () => {
    setIsCursorInside(false);
  };

  const handleFieldChange = <K extends keyof CustomerFormData>(
    key: K,
    value: CustomerFormData[K]
  ) => {
    setForm((prev) => {
      const next = { ...prev, [key]: value };
      if (autoTotalCharges && (key === 'tenure' || key === 'MonthlyCharges')) {
        const estimated = Number((next.tenure * next.MonthlyCharges).toFixed(2));
        const safeEst = Number.isFinite(estimated) ? Math.max(0, estimated) : 0;
        next.TotalCharges = safeEst;
        setTotalInput(String(safeEst));
      }
      return next;
    });
  };

  const handleTenureChange = (raw: string) => {
    if (raw !== '' && !/^\d*$/.test(raw)) return;
    setTenureInput(raw);
    const num = Math.floor(parseNonNegativeNumber(raw));
    handleFieldChange('tenure', num);
  };

  const handleMonthlyChange = (raw: string) => {
    if (raw !== '' && !/^\d*([.,]\d*)?$/.test(raw)) return;
    setMonthlyInput(raw);
    const num = parseNonNegativeNumber(raw);
    handleFieldChange('MonthlyCharges', num);
  };

  const handleTotalChange = (raw: string) => {
    if (raw !== '' && !/^\d*([.,]\d*)?$/.test(raw)) return;
    setTotalInput(raw);
    const num = parseNonNegativeNumber(raw);
    handleFieldChange('TotalCharges', num);
  };

  const buildPayloadFromInputs = (): CustomerFormData => {
    const tenureNum = Math.floor(parseNonNegativeNumber(tenureInput));
    const monthlyNum = parseNonNegativeNumber(monthlyInput);
    const totalNum = autoTotalCharges
      ? Number(Math.max(0, tenureNum * monthlyNum).toFixed(2))
      : parseNonNegativeNumber(totalInput);

    return {
      ...form,
      tenure: tenureNum,
      MonthlyCharges: monthlyNum,
      TotalCharges: Number.isFinite(totalNum) ? totalNum : 0,
    };
  };

  const runPrediction = async (payload: CustomerFormData) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = (await res.json()) as PredictionResponse;
      setResult(data);
      setHasPredicted(true);
      setTreeError(false);
      setTreeTick((t) => t + 1);
    } catch {
      setErrorMsg(
        'Gagal terhubung ke API FastAPI (http://127.0.0.1:8000). Pastikan server uvicorn masih berjalan.'
      );
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setForm(ZERO_FORM);
    setTenureInput('');
    setMonthlyInput('');
    setTotalInput('');
    setAutoTotalCharges(false);
    setHasPredicted(false);
    setResult(null);
    setErrorMsg(null);
    setTreeError(false);
    setTreeTick((t) => t + 1);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const payload = buildPayloadFromInputs();
    setForm(payload);
    setTenureInput(tenureInput === '' ? '' : String(payload.tenure));
    setMonthlyInput(monthlyInput === '' ? '' : String(payload.MonthlyCharges));
    setTotalInput(
      autoTotalCharges
        ? String(payload.TotalCharges)
        : totalInput === ''
        ? ''
        : String(payload.TotalCharges)
    );
    await runPrediction(payload);
  };

  const openTreePopup = () => {
    setTreeError(false);
    setFitToScreen(true);
    setIsTreeModalOpen(true);
  };

  const treeSvgUrl = useMemo(() => {
    if (!hasPredicted) {
      return '';
    }
    const params = new URLSearchParams({
      Contract: form.Contract,
      InternetService: form.InternetService,
      tenure: String(form.tenure),
      MonthlyCharges: String(form.MonthlyCharges),
      TotalCharges: String(form.TotalCharges),
      TechSupport: form.TechSupport,
      OnlineSecurity: form.OnlineSecurity,
      PaymentMethod: form.PaymentMethod,
      PaperlessBilling: form.PaperlessBilling,
      SeniorCitizen: String(form.SeniorCitizen),
      _t: String(treeTick),
    });
    return `${API_BASE}/tree-svg?${params.toString()}`;
  }, [form, hasPredicted, treeTick]);

  const isChurn = result?.prediction === 'Yes';
  const isKnnChurn = result?.knn_prediction === 'Yes';

  return (
    <div className="min-h-screen bg-[#F4F7FC] flex flex-col font-sans text-gray-800 overflow-x-hidden">
      {/* Header */}
      <header
        className={`fixed top-0 left-0 right-0 z-40 border-b transition-all duration-300 ${
          isScrolled
            ? 'bg-[#0B1E36]/90 backdrop-blur-xl border-white/15 shadow-[0_8px_32px_rgba(11,30,54,0.35)]'
            : 'bg-transparent border-white/10'
        }`}
      >
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 min-h-16 py-2.5 lg:py-0 flex items-center justify-between gap-3">
          <button
            type="button"
            onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
            className="px-2 sm:px-3 py-1.5 rounded-xl border border-transparent hover:border-white/20 hover:bg-white/10 transition min-w-0 text-left cursor-pointer"
          >
            <span className="text-[9px] sm:text-[10px] text-blue-200 font-bold uppercase tracking-wider block truncate">
              TELCO CUSTOMER CHURN ANALYTICS
            </span>
            <span className="text-xs sm:text-sm font-extrabold text-white tracking-tight block truncate">
              C4.5 &amp; KNN (K=5)
            </span>
          </button>

          <nav className="flex items-center gap-2 text-xs font-semibold shrink-0">
            <button
              type="button"
              onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
              className="px-4 py-2 bg-white text-[#0B1E36] font-bold rounded-xl shadow-sm transition cursor-pointer"
            >
              Simulasi
            </button>
          </nav>
        </div>
      </header>

      {/* Hero Section */}
      <div
        onMouseMove={handleHeroMouseMove}
        onMouseLeave={handleHeroMouseLeave}
        className="relative overflow-hidden bg-linear-to-b from-[#0B1E36] via-[#0F294A] to-[#12365F] text-white pt-20 lg:pt-16"
      >
        <div className="pointer-events-none absolute inset-0 overflow-hidden">
          <div
            className="absolute inset-0 opacity-[0.06]"
            style={{
              backgroundImage:
                'linear-gradient(to right, #ffffff 1px, transparent 1px), linear-gradient(to bottom, #ffffff 1px, transparent 1px)',
              backgroundSize: '40px 40px',
            }}
          />
          <div
            ref={glowTrail3Ref}
            className="absolute top-0 left-0 w-[28px] h-[28px] rounded-full blur-sm transition-opacity duration-500 will-change-transform"
            style={{
              opacity: isCursorInside ? 1 : 0,
              background: 'radial-gradient(circle, rgba(255, 255, 255, 0.28) 0%, transparent 75%)',
            }}
          />
          <div
            ref={glowTrail2Ref}
            className="absolute top-0 left-0 w-[44px] h-[44px] rounded-full blur-sm transition-opacity duration-500 will-change-transform"
            style={{
              opacity: isCursorInside ? 1 : 0,
              background: 'radial-gradient(circle, rgba(255, 255, 255, 0.34) 0%, transparent 75%)',
            }}
          />
          <div
            ref={glowTrail1Ref}
            className="absolute top-0 left-0 w-[60px] h-[60px] rounded-full blur-md transition-opacity duration-500 will-change-transform"
            style={{
              opacity: isCursorInside ? 1 : 0,
              background:
                'radial-gradient(circle, rgba(255, 255, 255, 0.4) 0%, rgba(255, 255, 255, 0.1) 55%, transparent 75%)',
            }}
          />
          <div
            ref={glowMainRef}
            className="absolute top-0 left-0 w-[80px] h-[80px] rounded-full blur-md transition-opacity duration-500 will-change-transform"
            style={{
              opacity: isCursorInside ? 1 : 0,
              background:
                'radial-gradient(circle, rgba(255, 255, 255, 0.5) 0%, rgba(255, 255, 255, 0.15) 50%, transparent 75%)',
            }}
          />
        </div>

        <section className="relative z-10 py-9 sm:py-11 px-4 sm:px-6 lg:px-8">
          <div className="max-w-7xl mx-auto">
            <div className="max-w-4xl space-y-2.5">
              <span className="inline-block px-3.5 py-1 bg-amber-400/20 text-amber-300 border border-amber-400/30 rounded-full text-xs font-extrabold uppercase tracking-wider">
                ✦ PREDIKSI CHURN TELEKOMUNIKASI · DATASET KAGGLE
              </span>
              <h1 className="text-xl sm:text-2xl lg:text-3xl font-bold tracking-tight leading-snug">
                Klasifikasi Status Berlangganan Customer pada Layanan Telekomunikasi Menggunakan Algoritma C4.5
              </h1>
              <p className="text-xs sm:text-sm text-blue-100/85 leading-relaxed max-w-2xl">
                Uji profil pelanggan telekomunikasi untuk memprediksi potensi{' '}
                <span className="font-semibold text-white">churn</span> melalui aturan pohon{' '}
                <span className="font-semibold text-white">C4.5</span> serta membandingkan
                performanya dengan <span className="font-semibold text-white">KNN (K=5 / IBk)</span>.
              </p>
            </div>
          </div>
        </section>
      </div>

      {/* Section 1: Form Data Pelanggan & Hasil Prediksi */}
      <section
        id="area-simulasi"
        className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 sm:py-10 w-full"
      >
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-end gap-3 mb-6">
          <div>
            <h2 className="text-xl sm:text-2xl font-bold text-gray-900">
              Simulasi Profil Pelanggan &amp; Perbandingan C4.5 vs KNN (K=5)
            </h2>
            <p className="text-xs text-gray-500 mt-1">
              Masukkan parameter kontrak, layanan internet, dan tagihan pelanggan lalu jalankan
              prediksi.
            </p>
          </div>
          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={openTreePopup}
              className="px-3.5 py-2 bg-[#0F294A] hover:bg-[#163B6B] text-white rounded-xl text-xs font-bold shadow-sm transition cursor-pointer"
            >
              Lihat Pohon C4.5
            </button>
            <span className="px-3 py-2 bg-white border border-slate-200 rounded-xl text-[11px] font-bold text-[#0F294A] shadow-2xs">
              10 Fitur Utama Telco
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Form Input */}
          <form
            onSubmit={handleSubmit}
            className="lg:col-span-7 bg-white rounded-2xl border border-slate-200/80 p-5 sm:p-6 shadow-sm space-y-5"
          >
            <div className="flex items-center justify-between border-b border-gray-100 pb-3.5">
              <div>
                <h3 className="text-base font-bold text-gray-900">Data Pelanggan</h3>
                <p className="text-xs text-gray-500">
                  Isi angka secara manual atau aktifkan estimasi TotalCharges
                </p>
              </div>
              <span className="px-2.5 py-1 rounded-lg bg-[#0F294A]/8 text-[#0F294A] text-[11px] font-bold">
                Input Aktif
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <label className="space-y-1.5">
                <span className={labelClass}>Contract</span>
                <select
                  value={form.Contract}
                  onChange={(e) => handleFieldChange('Contract', e.target.value)}
                  className={fieldClass}
                >
                  <option value="Month-to-month">Month-to-month</option>
                  <option value="One year">One year</option>
                  <option value="Two year">Two year</option>
                </select>
              </label>

              <label className="space-y-1.5">
                <span className={labelClass}>InternetService</span>
                <select
                  value={form.InternetService}
                  onChange={(e) => handleFieldChange('InternetService', e.target.value)}
                  className={fieldClass}
                >
                  <option value="Fiber optic">Fiber optic</option>
                  <option value="DSL">DSL</option>
                  <option value="No">No</option>
                </select>
              </label>

              <label className="space-y-1.5">
                <span className={labelClass}>tenure (bulan)</span>
                <input
                  type="text"
                  inputMode="numeric"
                  placeholder=""
                  value={tenureInput}
                  onChange={(e) => handleTenureChange(e.target.value)}
                  className={numberFieldClass}
                />
              </label>

              <label className="space-y-1.5">
                <span className={labelClass}>MonthlyCharges ($)</span>
                <input
                  type="text"
                  inputMode="decimal"
                  placeholder=""
                  value={monthlyInput}
                  onChange={(e) => handleMonthlyChange(e.target.value)}
                  className={numberFieldClass}
                />
              </label>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className={labelClass}>TotalCharges ($)</span>
                  <label className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[#12365F] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={autoTotalCharges}
                      onChange={(e) => {
                        const checked = e.target.checked;
                        setAutoTotalCharges(checked);
                        if (checked) {
                          const t = Math.floor(parseNonNegativeNumber(tenureInput));
                          const m = parseNonNegativeNumber(monthlyInput);
                          const estimated = Number((t * m).toFixed(2));
                          const safeEst = Number.isFinite(estimated) ? Math.max(0, estimated) : 0;
                          setForm((prev) => ({
                            ...prev,
                            tenure: t,
                            MonthlyCharges: m,
                            TotalCharges: safeEst,
                          }));
                          setTotalInput(String(safeEst));
                        }
                      }}
                      className="rounded border-slate-300 text-[#0F294A] focus:ring-[#0F294A]"
                    />
                    <span>Hitung otomatis</span>
                  </label>
                </div>
                <input
                  type="text"
                  inputMode="decimal"
                  placeholder=""
                  value={totalInput}
                  onChange={(e) => handleTotalChange(e.target.value)}
                  className={numberFieldClass}
                />
              </div>

              <label className="space-y-1.5">
                <span className={labelClass}>TechSupport</span>
                <select
                  value={form.TechSupport}
                  onChange={(e) => handleFieldChange('TechSupport', e.target.value)}
                  className={fieldClass}
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </label>

              <label className="space-y-1.5">
                <span className={labelClass}>OnlineSecurity</span>
                <select
                  value={form.OnlineSecurity}
                  onChange={(e) => handleFieldChange('OnlineSecurity', e.target.value)}
                  className={fieldClass}
                >
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </label>

              <label className="space-y-1.5">
                <span className={labelClass}>PaymentMethod</span>
                <select
                  value={form.PaymentMethod}
                  onChange={(e) => handleFieldChange('PaymentMethod', e.target.value)}
                  className={fieldClass}
                >
                  <option value="Electronic check">Electronic check</option>
                  <option value="Mailed check">Mailed check</option>
                  <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                  <option value="Credit card (automatic)">Credit card (automatic)</option>
                </select>
              </label>

              <label className="space-y-1.5">
                <span className={labelClass}>PaperlessBilling</span>
                <select
                  value={form.PaperlessBilling}
                  onChange={(e) => handleFieldChange('PaperlessBilling', e.target.value)}
                  className={fieldClass}
                >
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                </select>
              </label>

              <label className="space-y-1.5">
                <span className={labelClass}>SeniorCitizen</span>
                <select
                  value={form.SeniorCitizen}
                  onChange={(e) => handleFieldChange('SeniorCitizen', Number(e.target.value))}
                  className={fieldClass}
                >
                  <option value={0}>0 (Bukan Lansia)</option>
                  <option value={1}>1 (Lansia)</option>
                </select>
              </label>
            </div>

            <div className="rounded-xl border border-slate-200/80 bg-[#F4F7FC]/80 p-3.5 text-xs text-slate-600 space-y-1">
              <p className="font-bold text-[#0F294A]">Note Referensi Dataset Telco Kaggle</p>
              <ul className="list-disc pl-4 space-y-1">
                <li>
                  Rentang umum data Kaggle: <span className="font-semibold text-slate-800">tenure</span>{' '}
                  0–72 bulan dan <span className="font-semibold text-slate-800">MonthlyCharges</span>{' '}
                  sekitar $18–$120 (nilai di luar rentang tetap bisa disimulasikan).
                </li>
                <li>
                  Jika <span className="font-semibold text-slate-800">Hitung otomatis</span>{' '}
                  diaktifkan, <span className="font-semibold text-slate-800">TotalCharges</span>{' '}
                  dihitung dari <span className="font-semibold text-slate-800">tenure × MonthlyCharges</span>.
                </li>
                <li>
                  Jika <span className="font-semibold text-slate-800">InternetService = &quot;No&quot;</span>,{' '}
                  <span className="font-semibold text-slate-800">TechSupport</span> dan{' '}
                  <span className="font-semibold text-slate-800">OnlineSecurity</span> pada data Kaggle
                  umumnya bernilai <span className="font-semibold text-slate-800">&quot;No internet service&quot;</span>.
                </li>
              </ul>
            </div>

            <div className="pt-4 border-t border-gray-100 flex flex-wrap gap-3">
              <button
                type="submit"
                disabled={loading}
                className="flex-1 py-2.5 px-5 bg-[#0F294A] hover:bg-[#163B6B] text-white rounded-xl text-xs sm:text-sm font-bold shadow-sm transition cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed"
              >
                {loading ? 'Memproses Prediksi...' : 'Prediksi Churn'}
              </button>
              <button
                type="button"
                onClick={handleReset}
                className="py-2.5 px-4 bg-white hover:bg-slate-50 text-gray-700 border border-slate-200 rounded-xl text-xs sm:text-sm font-bold transition cursor-pointer"
              >
                Reset
              </button>
            </div>
          </form>

          {/* Kartu Hasil Prediksi C4.5 vs KNN (K=5) */}
          <div
            id="area-hasil"
            className="lg:col-span-5 bg-white rounded-2xl border border-slate-200/80 p-5 sm:p-6 shadow-sm space-y-4"
          >
            <div className="flex items-center justify-between border-b border-gray-100 pb-3.5">
              <div>
                <h3 className="text-base font-bold text-gray-900">
                  Hasil Prediksi: C4.5 vs KNN (K=5)
                </h3>
                <p className="text-xs text-gray-500">
                  Perbandingan klasifikasi profil pelanggan &amp; jalur aturan C4.5
                </p>
              </div>
              {result && (
                <span className="px-2.5 py-1 rounded-md text-[10px] font-bold uppercase tracking-wider bg-[#0F294A] text-white">
                  {result.prediction === result.knn_prediction ? 'Sepakat' : 'Berbeda'}
                </span>
              )}
            </div>

            {errorMsg && (
              <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">
                {errorMsg}
              </div>
            )}

            {!result && !errorMsg && (
              <div className="rounded-xl bg-[#F4F7FC] border border-slate-200/70 p-4 text-xs text-gray-600 leading-relaxed">
                Isi data pelanggan lalu klik <strong className="text-[#0F294A]">Prediksi Churn</strong>{' '}
                untuk melihat perbandingan hasil klasifikasi <strong>C4.5</strong> dan{' '}
                <strong>KNN (K=5)</strong> beserta jalur keputusan pohon C4.5.
              </div>
            )}

            {result && (
              <div className="space-y-4">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div
                    className={`rounded-xl border p-3.5 ${
                      isChurn
                        ? 'border-rose-200 bg-rose-50/80 text-rose-950'
                        : 'border-emerald-200 bg-emerald-50/80 text-emerald-950'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-[10px] font-extrabold uppercase tracking-wider opacity-75">
                        Algoritma C4.5
                      </span>
                      <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-white/80">
                        Churn = {result.prediction}
                      </span>
                    </div>
                    <p className="text-base font-black mt-1.5">{result.risk_label}</p>
                  </div>

                  {result.knn_prediction && (
                    <div
                      className={`rounded-xl border p-3.5 ${
                        isKnnChurn
                          ? 'border-rose-200 bg-rose-50/80 text-rose-950'
                          : 'border-blue-200 bg-blue-50/70 text-slate-900'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="text-[10px] font-extrabold uppercase tracking-wider opacity-75">
                          KNN (K=5)
                        </span>
                        <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-white/80">
                          Churn = {result.knn_prediction}
                        </span>
                      </div>
                      <p className="text-base font-black mt-1.5">
                        {result.knn_risk_label ??
                          (isKnnChurn ? 'Berisiko Churn' : 'Pelanggan Bertahan')}
                      </p>
                      {result.knn_votes && (
                        <p className="text-[11px] opacity-75 mt-1 leading-normal">
                          {result.knn_votes}
                        </p>
                      )}
                    </div>
                  )}
                </div>

                <div>
                  <div className="flex items-center justify-between gap-2 mb-2.5">
                    <h4 className="text-xs font-extrabold text-[#0F294A] uppercase tracking-wider">
                      Jalur Keputusan Pohon C4.5
                    </h4>
                    <button
                      type="button"
                      onClick={openTreePopup}
                      className="text-[11px] font-bold text-[#12365F] hover:underline cursor-pointer"
                    >
                      Lihat Diagram Pohon →
                    </button>
                  </div>
                  <ol className="space-y-2 rounded-xl border border-slate-200/80 bg-[#F4F7FC]/80 p-3.5 text-xs text-gray-700">
                    {result.path.map((step, idx) => {
                      const isFinal = idx === result.path.length - 1;
                      return (
                        <li
                          key={idx}
                          className={`flex items-start gap-2.5 ${
                            isFinal ? 'font-bold text-gray-900' : ''
                          }`}
                        >
                          <span
                            className={`mt-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-bold ${
                              isFinal
                                ? isChurn
                                  ? 'bg-rose-600 text-white'
                                  : 'bg-[#0F294A] text-white'
                                : 'bg-white text-[#0F294A] border border-slate-200'
                            }`}
                          >
                            {idx + 1}
                          </span>
                          <span className="leading-snug">{step}</span>
                        </li>
                      );
                    })}
                  </ol>
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Section 2: Perbandingan C4.5 vs KNN (K=5) */}
      <section
        id="area-perbandingan"
        className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-8 sm:pt-10 pb-12 w-full border-t border-slate-200"
      >
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-end gap-4 mb-5">
          <div>
            <h2 className="text-xl sm:text-2xl font-bold text-gray-900">
              Perbandingan C4.5 vs KNN (K=5)
            </h2>
            <p className="text-xs text-gray-500 mt-1">
              Metrik evaluasi keseluruhan model pada 1.409 data uji (split 80:20).
            </p>
          </div>
          <span className="px-3.5 py-2 bg-[#0F294A] text-white rounded-xl text-xs font-bold shadow-sm">
            Python vs WEKA IBk
          </span>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200/80 p-5 sm:p-6 shadow-sm">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs sm:text-sm">
              <thead>
                <tr className="border-b border-gray-200 text-[11px] font-extrabold uppercase tracking-wider text-[#0F294A]">
                  <th className="py-3 pr-4">Model</th>
                  <th className="px-4 py-3">Akurasi</th>
                  <th className="px-4 py-3">Precision (Yes)</th>
                  <th className="px-4 py-3">Recall (Yes)</th>
                  <th className="px-4 py-3">F1-Score (Yes)</th>
                  <th className="px-4 py-3">Kappa</th>
                  <th className="py-3 pl-4">Waktu Uji</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-100">
                {models.map((m) => (
                  <tr key={m.name} className="text-gray-700 hover:bg-[#F4F7FC]/70 transition">
                    <td className="py-3.5 pr-4 font-bold text-gray-900 whitespace-nowrap">
                      {m.name}
                    </td>
                    <td className="px-4 py-3.5 tabular-nums">{m.accuracy.toFixed(2)}%</td>
                    <td className="px-4 py-3.5 tabular-nums">{m.precision_yes.toFixed(2)}%</td>
                    <td className="px-4 py-3.5 font-bold text-[#12365F] tabular-nums">
                      {m.recall_yes.toFixed(2)}%
                    </td>
                    <td className="px-4 py-3.5 tabular-nums">{m.f1_yes.toFixed(2)}%</td>
                    <td className="px-4 py-3.5 tabular-nums">{m.kappa.toFixed(4)}</td>
                    <td className="py-3.5 pl-4 tabular-nums whitespace-nowrap">
                      {m.test_time_sec.toFixed(2)}s
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Pop-up Modal: Struktur Gambar Pohon Keputusan C4.5 */}
      {isTreeModalOpen && (
        <div
          onClick={() => setIsTreeModalOpen(false)}
          className="fixed inset-0 z-50 bg-slate-950/65 backdrop-blur-xs flex items-center justify-center p-3 sm:p-6"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="bg-white w-full max-w-6xl max-h-[92vh] rounded-2xl border border-slate-200 shadow-2xl flex flex-col overflow-hidden"
          >
            {/* Header Modal */}
            <div className="px-5 sm:px-6 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3 bg-white">
              <div>
                <h3 className="text-base sm:text-lg font-bold text-gray-900">
                  Struktur Gambar Pohon Keputusan C4.5
                </h3>
                <p className="text-xs text-gray-500">
                  {hasPredicted
                    ? 'Jalur biru menandai percabangan yang dilewati input pelanggan saat ini.'
                    : 'Jalankan prediksi terlebih dahulu untuk menampilkan diagram pohon keputusan C4.5.'}
                </p>
              </div>

              <div className="flex items-center gap-2">
                {hasPredicted && (
                  <button
                    type="button"
                    onClick={() => setFitToScreen((prev) => !prev)}
                    className="px-3 py-1.5 rounded-xl border border-slate-200 hover:bg-slate-50 text-xs font-bold text-[#0F294A] transition cursor-pointer"
                  >
                    {fitToScreen ? 'Ukuran Asli (100%)' : 'Pas Layar'}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setIsTreeModalOpen(false)}
                  className="px-3.5 py-1.5 rounded-xl bg-[#0F294A] hover:bg-[#163B6B] text-xs font-bold text-white transition cursor-pointer"
                >
                  Tutup
                </button>
              </div>
            </div>

            {/* Body Modal */}
            <div className="p-4 sm:p-6 bg-[#F8FAFC] overflow-auto flex-1 flex items-center justify-center">
              {!hasPredicted ? (
                <div className="text-center max-w-md space-y-2 rounded-xl border border-slate-200 bg-white p-6">
                  <p className="text-sm font-bold text-[#0F294A]">
                    Belum Ada Prediksi yang Dijalankan
                  </p>
                  <p className="text-xs text-gray-500 leading-relaxed">
                    Isi data pelanggan lalu klik <strong>Prediksi Churn</strong> terlebih dahulu untuk
                    menampilkan struktur pohon keputusan C4.5 beserta jalur percabangannya.
                  </p>
                </div>
              ) : treeError ? (
                <p className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-xl p-4">
                  Gambar pohon belum dapat dimuat. Pastikan server <strong>uvicorn</strong> menyala dan{' '}
                  <strong>Graphviz (`dot`)</strong> terbaca di terminal tempat uvicorn dijalankan.
                </p>
              ) : (
                <img
                  src={treeSvgUrl}
                  alt="Struktur Gambar Pohon Keputusan C4.5"
                  className={
                    fitToScreen
                      ? 'w-full h-auto max-h-[74vh] object-contain mx-auto'
                      : 'max-w-none h-auto mx-auto'
                  }
                  onError={() => setTreeError(true)}
                />
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default App;