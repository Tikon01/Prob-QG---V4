import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { TrackRecordSummary } from '../types/turf';
import { fmtBrier, fmtEur, fmtInt, fmtPct } from '../lib/api';

interface OverviewViewProps {
  summary: TrackRecordSummary;
  onNavigate: (tab: 'multibet' | 'races' | 'audit' | 'lab' | 'simulator') => void;
}

export function OverviewView({ summary, onNavigate }: OverviewViewProps) {
  const { headline, datasetStats, equityCurve, v3QuantHealth } = summary;
  const hasLegacyV1 = headline.legacyStake > 0;
  const roiDeltaVsLegacy = headline.v2CalRoiPct - headline.legacyRoiPct;
  const brierDeltaVsLegacy =
    headline.legacyBrier > 0
      ? ((headline.legacyBrier - headline.v2CalBrierWin) / headline.legacyBrier) * 100
      : 0;

  return (
    <div className="space-y-8">
      {/* Scope & Dataset Provenance */}
      <div className="flex flex-col gap-2 md:flex-row md:items-end md:justify-between border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Track-Record Walk-Forward hors-échantillon
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Entraînement strict jusqu’à J-1, évaluation sur J · {fmtInt(datasetStats.totalRaces)} courses ·{' '}
            {fmtInt(datasetStats.totalRunners)} partants · {datasetStats.dateStart} au {datasetStats.dateEnd} ·{' '}
            {datasetStats.frozenBeforeStartPct}% verrouillés avant départ
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => onNavigate('multibet')}
            className="px-3.5 py-2 text-xs font-medium text-teal-800 dark:text-teal-200 bg-teal-50 dark:bg-teal-950/60 border border-teal-300 dark:border-teal-700 rounded-md hover:bg-teal-100 dark:hover:bg-teal-900/60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Multi-Paris &amp; Scénarios
          </button>
          <button
            type="button"
            onClick={() => onNavigate('audit')}
            className="px-3.5 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Audit avant / après
          </button>
          <button
            type="button"
            onClick={() => onNavigate('races')}
            className="px-3.5 py-2 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Explorer les courses
          </button>
        </div>
      </div>

      {/* 4 Primary Quantitative KPIs — single flat bordered strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 divide-y sm:divide-y-0 sm:divide-x divide-slate-200 dark:divide-slate-800">
        <div className="p-5">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">ROI Walk-Forward calibré</p>
          <p
            className={`mt-2 text-3xl font-semibold font-mono-num tracking-tight ${
              headline.v2CalRoiPct >= 0
                ? 'text-emerald-700 dark:text-emerald-400'
                : 'text-rose-700 dark:text-rose-400'
            }`}
          >
            {fmtPct(headline.v2CalRoiPct, true)}
          </p>
          <p className="mt-2 text-xs text-slate-600 dark:text-slate-400 font-mono-num">
            {hasLegacyV1 ? (
              <>
                {fmtPct(roiDeltaVsLegacy, true)} pts vs V1 ({fmtPct(headline.legacyRoiPct, true)}) · Brut{' '}
                {fmtPct(headline.v2RawRoiPct, true)}
              </>
            ) : (
              <>
                Brut {fmtPct(headline.v2RawRoiPct, true)} · Réussite {(headline.v2CalHitRatePct ?? 0).toFixed(1)} %
              </>
            )}
          </p>
        </div>

        <div className="p-5">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">Score de Brier Gagnant</p>
          <p className="mt-2 text-3xl font-semibold font-mono-num tracking-tight text-slate-900 dark:text-slate-100">
            {fmtBrier(headline.v2CalBrierWin)}
          </p>
          <p className="mt-2 text-xs text-emerald-700 dark:text-emerald-400 font-mono-num">
            {hasLegacyV1
              ? `-${brierDeltaVsLegacy.toFixed(2)} % d’erreur vs V1 (${fmtBrier(headline.legacyBrier)})`
              : `Brut ${fmtBrier(headline.v2RawBrierWin)} · Marché ${fmtBrier(v3QuantHealth?.marketBrierWin ?? headline.legacyBrier)}`}
          </p>
        </div>

        <div className="p-5">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">Score de Brier Placé (modèle dédié)</p>
          <p className="mt-2 text-3xl font-semibold font-mono-num tracking-tight text-slate-900 dark:text-slate-100">
            {fmtBrier(headline.v2CalBrierPlace)}
          </p>
          <p className="mt-2 text-xs text-slate-600 dark:text-slate-400 font-mono-num">
            Brut {fmtBrier(headline.v2RawBrierPlace)} · Gain calibration {fmtPct(headline.brierPlaceGainPct, true)}
          </p>
        </div>

        <div className="p-5">
          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">Profit net Kelly & risque</p>
          <p
            className={`mt-2 text-3xl font-semibold font-mono-num tracking-tight ${
              headline.v2CalNetProfit >= 0
                ? 'text-emerald-700 dark:text-emerald-400'
                : 'text-rose-700 dark:text-rose-400'
            }`}
          >
            {fmtEur(headline.v2CalNetProfit, true)}
          </p>
          <p className="mt-2 text-xs text-slate-600 dark:text-slate-400 font-mono-num">
            Sharpe {headline.sharpeRatio.toFixed(2)} · Max DD {headline.maxDrawdownPct.toFixed(1)} % ·{' '}
            {fmtInt(headline.v2BetsCount)} tickets
          </p>
        </div>
      </div>

      {/* Equity Curve Comparison Chart */}
      <section className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 p-6">
        <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between mb-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Courbe de profit cumulé hors-échantillon (Walk-Forward)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {hasLegacyV1
                ? 'Comparaison du profit net cumulé (€) entre V2 Calibré (Platt + Isotonique), V2 Brut (sans calibration) et historique V1'
                : 'Évolution du profit net cumulé (€) hors-échantillon sur rapports officiels PMU réels (V3 Pro calibré vs brut)'}
            </p>
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 font-mono-num">
            Mises : {fmtEur(headline.v2CalStake)} · Retour : {fmtEur(headline.v2CalReturn)}
          </div>
        </div>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={equityCurve} margin={{ top: 8, right: 16, left: 4, bottom: 0 }}>
              <defs>
                <linearGradient id="calProfitGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#0f766e" stopOpacity={0.22} />
                  <stop offset="95%" stopColor="#0f766e" stopOpacity={0.01} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.22)" />
              <XAxis
                dataKey="period"
                tick={{ fontSize: 11, fill: '#64748b' }}
                tickLine={false}
                axisLine={{ stroke: '#cbd5e1' }}
              />
              <YAxis
                tick={{ fontSize: 11, fill: '#64748b' }}
                tickFormatter={(v) =>
                  Math.abs(Number(v)) >= 1000 ? `${(Number(v) / 1000).toFixed(1)}k€` : `${Math.round(Number(v))}€`
                }
                tickLine={false}
                axisLine={false}
                width={56}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  border: '1px solid #334155',
                  borderRadius: '6px',
                  fontSize: '12px',
                  color: '#f8fafc',
                }}
                formatter={(value: unknown, name: unknown) => [fmtEur(Number(value), true), String(name)]}
              />
              <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '8px' }} />
              <Area
                type="monotone"
                dataKey="calCumProfit"
                name="V3 Pro Calibré (Platt+Iso)"
                stroke="#0f766e"
                strokeWidth={2.2}
                fill="url(#calProfitGrad)"
              />
              <Area
                type="monotone"
                dataKey="rawCumProfit"
                name="Brut (avant calibration)"
                stroke="#d97706"
                strokeWidth={1.6}
                strokeDasharray="4 4"
                fill="none"
              />
              {hasLegacyV1 && (
                <Area
                  type="monotone"
                  dataKey="legacyCumProfit"
                  name="Historique V1"
                  stroke="#64748b"
                  strokeWidth={1.5}
                  fill="none"
                />
              )}
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  );
}
