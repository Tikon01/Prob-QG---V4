import { Award, Compass, Cpu, Layers, RefreshCw, Shield, TrendingUp } from 'lucide-react';
import type { EngineConfig, TrackRecordSummary } from '../types/turf';

interface V3ProEnginePanelProps {
  config: EngineConfig;
  summary: TrackRecordSummary;
  busy: boolean;
  onUpdateConfig: (updater: (prev: EngineConfig) => EngineConfig) => void;
  onRecalculate: () => void;
  onOpenHippodromes?: () => void;
}

interface V3Preset {
  id: 'prudent' | 'balanced' | 'alpha';
  label: string;
  badge: string;
  description: string;
  metricsHint: string;
  icon: typeof Shield;
  patch: Partial<EngineConfig>;
  matches: (c: EngineConfig) => boolean;
}

const LOCKED_CORE_ML: Partial<EngineConfig> = {
  l2Lambda: 0.14,
  learningRate: 0.0035,
  calibrationMode: 'PLATT',
  maxStakePct: 0.03,
  maxRaceExposurePct: 0.07,
  antiLateDriftFilter: false,
  focusTopModelHighHit: false,
  prioritizeHighHitFormats: true,
  excludeUnpredictableRaces: false,
  excludeForeignRaces: false,
  targetRacesPerDay: 0,
  enableEnsembleModel: true,
  ensembleWeight: 0.20,
  enablePariMutuelPoolModel: true,
  enablePortfolioKelly: true,
  enableRegimeFilter: true,
  enableClvCalibration: true,
  enableHippodromeBias: true,
  hippodromeBiasOnlyConfirmed: true,
};

const V3_PRESETS: V3Preset[] = [
  {
    id: 'prudent',
    label: 'Prudent / Régulier',
    badge: 'DD réduit',
    description: 'Sélection plus stricte (EV +2 %, ouverture 75 %, Kelly 15 %) pour lisser les écarts.',
    metricsHint: 'Drawdown réduit · Haute régularité',
    icon: Shield,
    patch: {
      ...LOCKED_CORE_ML,
      minEvWin: 0.02,
      minEvPlace: 0.01,
      minEvExotic: 0.07,
      recommendationOpenness: 75,
      minBetWinProb: 0,
      kellyFraction: 0.15,
      stakeScalePct: 100,
      dynamicBankrollCompounding: true,
    },
    matches: (c) =>
      Math.round(c.recommendationOpenness ?? 88) <= 78 &&
      c.kellyFraction <= 0.18 &&
      c.minEvWin >= 0.015,
  },
  {
    id: 'balanced',
    label: 'Équilibré Pro',
    badge: 'Recommandé',
    description: 'Réglage calibré 2026 (EV 1,0 % / 0,5 %, ouverture 88 %, Kelly 25 %, capitalisation active).',
    metricsHint: 'Meilleur compromis volume / ROI',
    icon: Award,
    patch: {
      ...LOCKED_CORE_ML,
      minEvWin: 0.01,
      minEvPlace: 0.005,
      minEvExotic: 0.06,
      recommendationOpenness: 88,
      minBetWinProb: 0,
      kellyFraction: 0.25,
      stakeScalePct: 100,
      dynamicBankrollCompounding: true,
    },
    matches: (c) =>
      Math.round(c.recommendationOpenness ?? 88) >= 84 &&
      Math.round(c.recommendationOpenness ?? 88) <= 90 &&
      Math.abs(c.kellyFraction - 0.25) < 0.02 &&
      Math.abs(c.minEvWin - 0.01) < 0.006,
  },
  {
    id: 'alpha',
    label: 'Rendement & Volume',
    badge: 'Dynamique',
    description: 'Ouverture 95 %, seuils EV abaissés et Kelly 30 % pour maximiser le nombre de paris et le gain net.',
    metricsHint: 'Volume & gain net max',
    icon: TrendingUp,
    patch: {
      ...LOCKED_CORE_ML,
      minEvWin: 0.005,
      minEvPlace: 0.005,
      minEvExotic: 0.05,
      recommendationOpenness: 95,
      minBetWinProb: 0,
      kellyFraction: 0.30,
      stakeScalePct: 100,
      dynamicBankrollCompounding: true,
    },
    matches: (c) =>
      Math.round(c.recommendationOpenness ?? 88) >= 92 &&
      c.kellyFraction >= 0.28,
  },
];

export function V3ProEnginePanel({
  config,
  summary,
  busy,
  onUpdateConfig,
  onRecalculate,
  onOpenHippodromes,
}: V3ProEnginePanelProps) {
  const dynamicCompounding = config.dynamicBankrollCompounding !== false;
  const qh = summary.v3QuantHealth;

  const hasUnrecalculatedDiff =
    Boolean(summary.recalibratedConfigDirty) ||
    (config.dynamicBankrollCompounding !== false) !== (summary.config.dynamicBankrollCompounding !== false) ||
    Math.abs((config.recommendationOpenness ?? 88) - (summary.config.recommendationOpenness ?? 88)) >= 1 ||
    Math.abs(config.minEvWin - summary.config.minEvWin) >= 0.001 ||
    Math.abs(config.minEvPlace - summary.config.minEvPlace) >= 0.001 ||
    Math.abs(config.kellyFraction - summary.config.kellyFraction) >= 0.01;

  return (
    <section className="border border-teal-200 dark:border-teal-900/70 rounded-xl bg-white dark:bg-slate-900 overflow-hidden shadow-xs">
      {/* Header */}
      <div className="px-5 py-4 bg-slate-50 dark:bg-slate-900/80 border-b border-slate-200 dark:border-slate-800 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div className="flex items-start gap-3">
          <div className="w-9 h-9 rounded-lg bg-teal-700 text-white flex items-center justify-center shrink-0 mt-0.5">
            <Cpu className="w-4.5 h-4.5" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Moteur Quantitatif Prob QG — Cœur calibré en interne
              </h2>
              <span className="px-2 py-0.5 text-[11px] font-mono-num font-semibold rounded bg-teal-100 dark:bg-teal-950 text-teal-800 dark:text-teal-300 border border-teal-300/70 dark:border-teal-800">
                Calibrage auto 2026
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-600 dark:text-slate-400">
              Les réglages mathématiques internes (L2, Platt, modèle de masse Placé, biais hippodrome, Portfolio Kelly) sont verrouillés sur leurs valeurs optimales pour éviter tout dérèglement.
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {onOpenHippodromes && (
            <button
              type="button"
              onClick={onOpenHippodromes}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-teal-800 dark:text-teal-300 bg-teal-50 dark:bg-teal-950/60 border border-teal-300 dark:border-teal-800 rounded-md hover:bg-teal-100 dark:hover:bg-teal-900/60 whitespace-nowrap cursor-pointer"
            >
              <Compass className="w-3.5 h-3.5" />
              Audit Hippodromes
            </button>
          )}
          {hasUnrecalculatedDiff && (
            <button
              type="button"
              disabled={busy}
              onClick={onRecalculate}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-teal-700 hover:bg-teal-800 rounded-md disabled:opacity-50 whitespace-nowrap cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${busy ? 'animate-spin' : ''}`} />
              Recalculer l’impact
            </button>
          )}
        </div>
      </div>

      <div className="p-5 space-y-5">
        {/* Quant Health KPI Strip */}
        {qh && (
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3 text-xs font-mono-num">
            <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40 px-3 py-2.5">
              <div className="text-[11px] font-sans text-slate-500 dark:text-slate-400">T-Stat ROI (OOS)</div>
              <div className="mt-0.5 flex items-baseline gap-1.5">
                <span
                  className={`text-sm font-semibold ${
                    qh.tStatRoi >= 2.0
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : qh.tStatRoi >= 1.0
                        ? 'text-amber-700 dark:text-amber-400'
                        : 'text-slate-700 dark:text-slate-300'
                  }`}
                >
                  t = {qh.tStatRoi.toFixed(2)}
                </span>
                <span className="text-[10px] font-sans text-slate-500 dark:text-slate-400">
                  {qh.tStatRoi >= 3.0 ? 'p < 0.001' : qh.tStatRoi >= 1.96 ? 'p < 0.05' : 'non signif. (<1.96)'}
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40 px-3 py-2.5">
              <div className="text-[11px] font-sans text-slate-500 dark:text-slate-400">CLV moyen (T-5 vs SP)</div>
              <div className="mt-0.5 flex items-baseline gap-1.5">
                {(qh.clvSampleSize ?? 0) > 0 ? (
                  <>
                    <span
                      className={`text-sm font-semibold ${
                        (qh.avgClvPct ?? 0) >= 0
                          ? 'text-emerald-700 dark:text-emerald-400'
                          : 'text-amber-700 dark:text-amber-400'
                      }`}
                    >
                      {(qh.avgClvPct ?? 0) >= 0 ? '+' : ''}
                      {(qh.avgClvPct ?? 0).toFixed(1)} %
                    </span>
                    <span className="text-[10px] font-sans text-slate-500 dark:text-slate-400">
                      {(qh.beatSpRatePct ?? 0).toFixed(0)} % SP (n={qh.clvSampleSize})
                    </span>
                  </>
                ) : (
                  <span className="text-xs font-sans text-slate-500 dark:text-slate-400">
                    — (en attente T-5 figés)
                  </span>
                )}
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40 px-3 py-2.5">
              <div className="text-[11px] font-sans text-slate-500 dark:text-slate-400">Brier Gagnant vs Marché</div>
              <div className="mt-0.5 flex items-baseline gap-1.5">
                <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                  {qh.v3BrierWin.toFixed(5)}
                </span>
                <span
                  className={`text-[10px] ${
                    qh.brierVsMarketGainPct >= 0
                      ? 'text-emerald-700 dark:text-emerald-400'
                      : 'text-amber-700 dark:text-amber-400'
                  }`}
                >
                  ({qh.brierVsMarketGainPct >= 0 ? '+' : ''}
                  {qh.brierVsMarketGainPct.toFixed(2)} %)
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40 px-3 py-2.5">
              <div className="text-[11px] font-sans text-slate-500 dark:text-slate-400">Convergence Modèle</div>
              <div className="mt-0.5 text-sm font-semibold text-teal-700 dark:text-teal-400">
                {qh.avgEnsembleAgreementPct.toFixed(1)} %
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/40 px-3 py-2.5">
              <div className="text-[11px] font-sans text-slate-500 dark:text-slate-400">
                {dynamicCompounding && typeof qh.compoundedFinalBankroll === 'number'
                  ? 'Bankroll capitalisée'
                  : 'Courses plafonnées Kelly'}
              </div>
              <div className="mt-0.5 text-sm font-semibold text-slate-900 dark:text-slate-100">
                {dynamicCompounding && typeof qh.compoundedFinalBankroll === 'number' ? (
                  <>
                    {qh.compoundedFinalBankroll.toFixed(0)} €{' '}
                    <span className="text-[10px] font-sans font-normal text-slate-500 dark:text-slate-400">
                      ({qh.portfolioKellyCappedRaces} cap.)
                    </span>
                  </>
                ) : (
                  <>
                    {qh.portfolioKellyCappedRaces}{' '}
                    <span className="text-[10px] font-sans font-normal text-slate-500 dark:text-slate-400">
                      plafonnées
                    </span>
                  </>
                )}
              </div>
            </div>
          </div>
        )}

        {/* 3 One-Click Strategy Presets */}
        <div className="space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-teal-600 dark:text-teal-400" />
              Choisir un profil de jeu (1 clic)
            </span>
            <span className="text-[11px] text-slate-500 dark:text-slate-400">
              Sauvegarde cloud automatique
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            {V3_PRESETS.map((preset) => {
              const Icon = preset.icon;
              const isActive = preset.matches(config);
              return (
                <button
                  key={preset.id}
                  type="button"
                  disabled={busy}
                  onClick={() => onUpdateConfig((prev) => ({ ...prev, ...preset.patch }))}
                  className={`text-left p-3.5 rounded-lg border transition-all cursor-pointer disabled:opacity-50 ${
                    isActive
                      ? 'border-teal-600 dark:border-teal-500 bg-teal-50/80 dark:bg-teal-950/40 ring-1 ring-teal-600/30'
                      : 'border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 hover:border-teal-400 dark:hover:border-teal-700 hover:bg-slate-50/60 dark:hover:bg-slate-800/40'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 font-semibold text-xs text-slate-900 dark:text-slate-100">
                      <Icon
                        className={`w-3.5 h-3.5 shrink-0 ${
                          isActive ? 'text-teal-700 dark:text-teal-400' : 'text-slate-500 dark:text-slate-400'
                        }`}
                      />
                      <span>{preset.label}</span>
                    </div>
                    <span
                      className={`text-[10px] font-medium px-1.5 py-0.5 rounded ${
                        isActive
                          ? 'bg-teal-700 text-white'
                          : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                      }`}
                    >
                      {preset.badge}
                    </span>
                  </div>
                  <p className="mt-1.5 text-[11px] leading-snug text-slate-600 dark:text-slate-400">
                    {preset.description}
                  </p>
                  <div className="mt-2 pt-1.5 border-t border-slate-200/70 dark:border-slate-800 text-[10px] font-mono-num font-medium text-teal-800 dark:text-teal-300">
                    {preset.metricsHint}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}
