import { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  ArrowUpRight,
  Compass,
  Filter,
  MapPin,
  RefreshCw,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';
import type {
  Discipline,
  EngineConfig,
  HippodromeBiasEntry,
  HippodromeBiasReport,
  RaceStartType,
} from '../types/turf';
import { DISCIPLINE_LABELS, fetchHippodromeBiases, fmtInt, fmtPct } from '../lib/api';

interface HippodromeBiasesViewProps {
  config: EngineConfig;
  busy?: boolean;
  onToggleHippodromeBias: (nextEnabled: boolean, nextOnlyConfirmed: boolean) => Promise<void> | void;
  onNavigateToLab: () => void;
}

const START_TYPE_LABELS: Record<RaceStartType, string> = {
  TROT_AUTOSTART: 'Trot · Autostart',
  TROT_VOLTE_RECUL: 'Trot · Volte avec recul',
  TROT_VOLTE: 'Trot · Volte (1 poteau)',
  PLAT_STALLES: 'Plat · Stalles (Corde)',
  OBSTACLE: 'Obstacle · Peloton',
};

const SHORT_START_LABELS: Record<RaceStartType, string> = {
  TROT_AUTOSTART: 'Autostart',
  TROT_VOLTE_RECUL: 'Volte recul',
  TROT_VOLTE: 'Volte',
  PLAT_STALLES: 'Stalles',
  OBSTACLE: 'Obstacle',
};

function getDominantZ(row: HippodromeBiasEntry): number {
  return Math.abs(row.zWin) >= Math.abs(row.zPlace) ? row.zWin : row.zPlace;
}

function verdictBadgeClasses(verdict: HippodromeBiasEntry['verdict']): string {
  if (verdict === 'AVANTAGE_FORT') {
    return 'bg-emerald-50 dark:bg-emerald-950/60 text-emerald-800 dark:text-emerald-300 border-emerald-200 dark:border-emerald-800';
  }
  if (verdict === 'AVANTAGE_MODERE') {
    return 'bg-teal-50 dark:bg-teal-950/50 text-teal-800 dark:text-teal-300 border-teal-200 dark:border-teal-800';
  }
  if (verdict === 'PIEGE_FORT') {
    return 'bg-rose-50 dark:bg-rose-950/60 text-rose-800 dark:text-rose-300 border-rose-200 dark:border-rose-800';
  }
  if (verdict === 'PIEGE_MODERE') {
    return 'bg-amber-50 dark:bg-amber-950/50 text-amber-800 dark:text-amber-300 border-amber-200 dark:border-amber-800';
  }
  return 'bg-slate-50 dark:bg-slate-800/60 text-slate-600 dark:text-slate-400 border-slate-200 dark:border-slate-700';
}

function verdictLabel(verdict: HippodromeBiasEntry['verdict']): string {
  if (verdict === 'AVANTAGE_FORT') return 'Favorable confirmé';
  if (verdict === 'AVANTAGE_MODERE') return 'Tendance favorable';
  if (verdict === 'PIEGE_FORT') return 'Piège confirmé';
  if (verdict === 'PIEGE_MODERE') return 'Tendance défavorable';
  return 'Neutre';
}

export function HippodromeBiasesView({
  config,
  busy = false,
  onToggleHippodromeBias,
  onNavigateToLab,
}: HippodromeBiasesViewProps) {
  const [report, setReport] = useState<HippodromeBiasReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Global chart metric
  const [globalMetric, setGlobalMetric] = useState<'place' | 'win'>('place');
  const [globalStartFilter, setGlobalStartFilter] = useState<'ALL' | RaceStartType>('ALL');

  // Table filters
  const [countryFilter, setCountryFilter] = useState<'ALL' | 'FRA'>('FRA');
  const [disciplineFilter, setDisciplineFilter] = useState<'ALL' | Discipline>('ALL');
  const [startTypeFilter, setStartTypeFilter] = useState<'ALL' | RaceStartType>('ALL');
  const [granularityFilter, setGranularityFilter] = useState<'ALL' | 'NUMBER' | 'ZONE'>('ALL');
  const [verdictFilter, setVerdictFilter] = useState<'ALL' | 'POSITIVE' | 'NEGATIVE'>('ALL');
  const [searchQuery, setSearchQuery] = useState('');

  // Track explorer state
  const [selectedHippodrome, setSelectedHippodrome] = useState<string>('');
  const [explorerStartType, setExplorerStartType] = useState<'ALL' | RaceStartType>('ALL');

  const enableHippodromeBias = config.enableHippodromeBias !== false;
  const onlyConfirmed = config.hippodromeBiasOnlyConfirmed !== false;

  const loadReport = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchHippodromeBiases();
      setReport(data);
      if (data.hippodromes.length > 0) {
        setSelectedHippodrome((prev) => {
          if (prev && data.hippodromes.some((h) => h.hippodrome === prev)) return prev;
          const vincennes = data.hippodromes.find((h) => h.hippodrome.toUpperCase().includes('VINCENNES'));
          return vincennes ? vincennes.hippodrome : data.hippodromes[0].hippodrome;
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erreur de chargement des biais hippodromes.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadReport();
  }, []);

  const allSignificantBiases = useMemo<HippodromeBiasEntry[]>(() => {
    if (!report) return [];
    const combined = [...report.significantNumberBiases, ...report.significantZoneBiases];
    return combined.sort((a, b) => Math.abs(getDominantZ(b)) - Math.abs(getDominantZ(a)));
  }, [report]);

  const globalChartData = useMemo(() => {
    if (!report) return [];
    return report.globalStartZones
      .filter((row) => globalStartFilter === 'ALL' || row.startType === globalStartFilter)
      .map((row) => ({
        key: `${row.discipline}|${row.startType}|${row.segmentLabel}`,
        label: `${
          row.startType === 'TROT_VOLTE' || row.startType === 'TROT_VOLTE_RECUL'
            ? `${row.discipline === 'MONTE' ? 'Monté' : 'Attelé'} ${SHORT_START_LABELS[row.startType]}`
            : SHORT_START_LABELS[row.startType]
        } · ${row.segmentLabel}`,
        shortLabel: row.segmentLabel,
        startTypeLabel: row.startTypeLabel || START_TYPE_LABELS[row.startType],
        starts: row.starts,
        obsPct: globalMetric === 'win' ? row.winRatePct : row.placeRatePct,
        expPct: globalMetric === 'win' ? row.expectedWinRatePct : row.expectedPlaceRatePct,
        liftPct: globalMetric === 'win' ? row.winLiftPct : row.placeLiftPct,
        zScore: globalMetric === 'win' ? row.zWin : row.zPlace,
        realRoi: globalMetric === 'win' ? row.sgRoiPct : row.spRoiPct,
      }));
  }, [report, globalMetric, globalStartFilter]);

  const filteredBiases = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return allSignificantBiases.filter((row) => {
      if (countryFilter === 'FRA' && row.country.toUpperCase() !== 'FRA') return false;
      if (disciplineFilter !== 'ALL' && row.discipline !== disciplineFilter) return false;
      if (startTypeFilter !== 'ALL' && row.startType !== startTypeFilter) return false;
      if (granularityFilter !== 'ALL' && row.segmentKind !== granularityFilter) return false;
      if (
        verdictFilter === 'POSITIVE' &&
        row.verdict !== 'AVANTAGE_FORT' &&
        row.verdict !== 'AVANTAGE_MODERE'
      ) {
        return false;
      }
      if (
        verdictFilter === 'NEGATIVE' &&
        row.verdict !== 'PIEGE_FORT' &&
        row.verdict !== 'PIEGE_MODERE'
      ) {
        return false;
      }
      if (q) {
        const hay = `${row.hippodrome} ${row.segmentLabel} ${row.startTypeLabel || START_TYPE_LABELS[row.startType]}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [allSignificantBiases, countryFilter, disciplineFilter, startTypeFilter, granularityFilter, verdictFilter, searchQuery]);

  const featuredHippodromes = useMemo(() => {
    if (!report) return [];
    const fr = report.hippodromes.filter((h) => h.country.toUpperCase() === 'FRA');
    return (fr.length >= 6 ? fr : report.hippodromes).slice(0, 10);
  }, [report]);

  const selectedTrackProfile = useMemo(() => {
    if (!report || !selectedHippodrome) return null;
    return report.hippodromes.find((h) => h.hippodrome === selectedHippodrome) ?? null;
  }, [report, selectedHippodrome]);

  const selectedTrackEntries = useMemo<HippodromeBiasEntry[]>(() => {
    if (!selectedTrackProfile) return [];
    const entries = [...selectedTrackProfile.numbers, ...selectedTrackProfile.zones];
    return entries.filter((b) => explorerStartType === 'ALL' || b.startType === explorerStartType);
  }, [selectedTrackProfile, explorerStartType]);

  const topPositiveBias = useMemo<HippodromeBiasEntry | null>(() => {
    const pos = selectedTrackEntries
      .filter((b) => b.verdict === 'AVANTAGE_FORT' || b.verdict === 'AVANTAGE_MODERE')
      .sort((a, b) => getDominantZ(b) - getDominantZ(a));
    return pos[0] ?? null;
  }, [selectedTrackEntries]);

  const topNegativeBias = useMemo<HippodromeBiasEntry | null>(() => {
    const neg = selectedTrackEntries
      .filter((b) => b.verdict === 'PIEGE_FORT' || b.verdict === 'PIEGE_MODERE')
      .sort((a, b) => getDominantZ(a) - getDominantZ(b));
    return neg[0] ?? null;
  }, [selectedTrackEntries]);

  const selectedTrackNumberChart = useMemo(() => {
    if (!selectedTrackProfile) return [];
    return selectedTrackProfile.numbers
      .filter(
        (b) =>
          (explorerStartType === 'ALL' || b.startType === explorerStartType) &&
          typeof b.numberPos === 'number',
      )
      .sort((a, b) => (a.numberPos ?? 0) - (b.numberPos ?? 0))
      .map((b) => ({
        name: b.segmentLabel,
        liftPct: Number(((b.winLiftPct + b.placeLiftPct) / 2).toFixed(1)),
        winLiftPct: b.winLiftPct,
        placeLiftPct: b.placeLiftPct,
        starts: b.starts,
        zScore: getDominantZ(b),
        sgRoi: b.sgRoiPct,
        spRoi: b.spRoiPct,
        startTypeLabel: b.startTypeLabel || START_TYPE_LABELS[b.startType],
      }));
  }, [selectedTrackProfile, explorerStartType]);

  if (loading && !report) {
    return (
      <div className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 p-10 text-center space-y-3">
        <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
          Audit statistique des hippodromes, types de départ et numéros 2026…
        </p>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Calcul des écarts Observé vs Attendu Marché (z-score) et ROI réels PMU sur l’année complète.
        </p>
      </div>
    );
  }

  if (error || !report) {
    return (
      <div className="border border-rose-300 dark:border-rose-800 bg-rose-50 dark:bg-rose-950/30 rounded-lg p-6 flex items-center justify-between gap-4">
        <span className="text-sm text-rose-800 dark:text-rose-200">{error || 'Données indisponibles.'}</span>
        <button
          type="button"
          onClick={() => void loadReport()}
          className="px-3 py-1.5 text-xs font-medium rounded-md bg-rose-700 text-white hover:bg-rose-800 cursor-pointer"
        >
          Réessayer
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Page Header & Direct Engine Toggle */}
      <div className="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Compass className="w-5 h-5 text-teal-700 dark:text-teal-400 shrink-0" />
            <h1 className="font-display text-xl sm:text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-100">
              Hippodromes, Départs & Biais Numéros (2026)
            </h1>
          </div>
          <p className="text-sm text-slate-600 dark:text-slate-400 max-w-3xl">
            Analyse factuelle sur les{' '}
            <span className="font-mono-num font-semibold text-slate-900 dark:text-slate-100">
              {fmtInt(report.analyzedRaces)}
            </span>{' '}
            courses PMU 2026 ({fmtInt(report.analyzedRunners)} partants) comparant les taux réels de victoire et de
            podium aux probabilités implicites du marché par hippodrome, type de départ (Autostart, Volte, Stalles) et
            numéro.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            disabled={busy}
            onClick={() => void onToggleHippodromeBias(!enableHippodromeBias, onlyConfirmed)}
            className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold rounded-md border transition-colors cursor-pointer disabled:opacity-50 ${
              enableHippodromeBias
                ? 'bg-teal-700 hover:bg-teal-800 text-white border-teal-700'
                : 'bg-white dark:bg-slate-900 hover:bg-slate-50 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700'
            }`}
          >
            <ShieldCheck className="w-3.5 h-3.5" />
            <span>Facteur Hippodrome : {enableHippodromeBias ? 'ACTIF' : 'INACTIF'}</span>
          </button>

          {enableHippodromeBias && (
            <button
              type="button"
              disabled={busy}
              onClick={() => void onToggleHippodromeBias(true, !onlyConfirmed)}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors cursor-pointer disabled:opacity-50"
            >
              <Filter className="w-3.5 h-3.5 text-teal-600 dark:text-teal-400" />
              <span>{onlyConfirmed ? 'Mode Strict (p < 0.05)' : 'Mode Étendu (z ≥ 1.35)'}</span>
            </button>
          )}

          <button
            type="button"
            onClick={onNavigateToLab}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors cursor-pointer"
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span>Réglages moteur</span>
          </button>

          <button
            type="button"
            disabled={loading}
            onClick={() => void loadReport()}
            className="p-2 rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 hover:bg-slate-50 dark:hover:bg-slate-800 cursor-pointer disabled:opacity-50"
            aria-label="Rafraîchir l'analyse"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 p-4">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400">Base PMU 2026 auditée</div>
          <div className="mt-1 font-mono-num text-xl font-bold text-slate-900 dark:text-slate-100">
            {fmtInt(report.analyzedRaces)} courses
          </div>
          <div className="mt-1 text-[11px] font-mono-num text-slate-500 dark:text-slate-400">
            {fmtInt(report.analyzedRunners)} partants · {report.dateStart} → {report.dateEnd}
          </div>
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 p-4">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400">Hippodromes analysés</div>
          <div className="mt-1 font-mono-num text-xl font-bold text-slate-900 dark:text-slate-100">
            {fmtInt(report.totalHippodromes)} pistes
          </div>
          <div className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
            Apprentissage Walk-Forward sans fuite future (&lt; Jour J)
          </div>
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 p-4">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
            <TrendingUp className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" />
            Biais positifs confirmés
          </div>
          <div className="mt-1 font-mono-num text-xl font-bold text-emerald-700 dark:text-emerald-400">
            +{fmtInt(report.confirmedPositiveBiases)}
          </div>
          <div className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
            Facteur positif Empirical-Bayes (jusqu’à +8,5 % de proba relative)
          </div>
        </div>

        <div className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 p-4">
          <div className="text-xs font-medium text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
            <TrendingDown className="w-3.5 h-3.5 text-rose-600 dark:text-rose-400" />
            Zones / Numéros pièges
          </div>
          <div className="mt-1 font-mono-num text-xl font-bold text-rose-700 dark:text-rose-400">
            {fmtInt(report.confirmedNegativeBiases)}
          </div>
          <div className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
            Malus appliqué en amont (jusqu’à -6,0 % de proba relative)
          </div>
        </div>
      </div>

      {/* Section 1: Structural Start-Type x Zone Chart */}
      <section className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Biais structurels globaux par type de départ & zone (tous hippodromes 2026)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Écart en % relatif entre le taux réel observé et l’attente implicite des cotes PMU. Un lift positif prouve
              que le marché sous-estime cette position de départ.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={globalStartFilter}
              onChange={(e) => setGlobalStartFilter(e.target.value as 'ALL' | RaceStartType)}
              className="px-2.5 py-1.5 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200"
            >
              <option value="ALL">Tous types de départ</option>
              <option value="TROT_AUTOSTART">Trot · Autostart</option>
              <option value="TROT_VOLTE_RECUL">Trot · Volte avec recul</option>
              <option value="TROT_VOLTE">Trot · Volte (1 poteau)</option>
              <option value="PLAT_STALLES">Plat · Stalles (Corde)</option>
              <option value="OBSTACLE">Obstacle · Peloton</option>
            </select>
            <div className="inline-flex rounded-md border border-slate-300 dark:border-slate-700 overflow-hidden text-xs">
              <button
                type="button"
                onClick={() => setGlobalMetric('place')}
                className={`px-3 py-1.5 font-medium cursor-pointer ${
                  globalMetric === 'place'
                    ? 'bg-teal-700 text-white'
                    : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300'
                }`}
              >
                Placé (Top 3)
              </button>
              <button
                type="button"
                onClick={() => setGlobalMetric('win')}
                className={`px-3 py-1.5 font-medium cursor-pointer ${
                  globalMetric === 'win'
                    ? 'bg-teal-700 text-white'
                    : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300'
                }`}
              >
                Victoire (1er)
              </button>
            </div>
          </div>
        </div>

        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={globalChartData}
              layout="vertical"
              margin={{ top: 4, right: 24, left: 16, bottom: 4 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} horizontal={false} />
              <XAxis
                type="number"
                tickFormatter={(v) => `${v > 0 ? '+' : ''}${v}%`}
                tick={{ fontSize: 11, fill: '#64748b' }}
              />
              <YAxis
                type="category"
                dataKey="label"
                width={235}
                tick={{ fontSize: 11, fill: '#475569' }}
              />
              <ReferenceLine x={0} stroke="#64748b" strokeWidth={1} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0f172a',
                  borderColor: '#334155',
                  borderRadius: '8px',
                  fontSize: '12px',
                  color: '#f8fafc',
                }}
                formatter={(_value, _name, item) => {
                  const p = item?.payload as (typeof globalChartData)[number] | undefined;
                  if (!p) return ['', ''];
                  return [
                    `${p.liftPct >= 0 ? '+' : ''}${p.liftPct.toFixed(1)} % (Obs ${p.obsPct.toFixed(1)}% vs Marché ${p.expPct.toFixed(1)}% · z=${p.zScore >= 0 ? '+' : ''}${p.zScore.toFixed(2)} · n=${fmtInt(p.starts)})`,
                    globalMetric === 'win' ? 'Lift Victoire' : 'Lift Placé',
                  ];
                }}
              />
              <Bar dataKey="liftPct" radius={[0, 4, 4, 0]}>
                {globalChartData.map((entry) => (
                  <Cell
                    key={entry.key}
                    fill={
                      entry.liftPct >= 2.0
                        ? '#0d9488'
                        : entry.liftPct > 0
                          ? '#14b8a6'
                          : entry.liftPct <= -3.0
                            ? '#e11d48'
                            : '#f59e0b'
                    }
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Section 2: Interactive Track Explorer */}
      <section className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <MapPin className="w-4 h-4 text-teal-700 dark:text-teal-400" />
              Explorer un hippodrome spécifique
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Sélectionnez une piste pour inspecter ses numéros / stalles de corde les plus rentables et ses zones à
              éviter.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={selectedHippodrome}
              onChange={(e) => {
                setSelectedHippodrome(e.target.value);
                setExplorerStartType('ALL');
              }}
              className="px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100"
            >
              {report.hippodromes.map((h) => (
                <option key={h.hippodrome} value={h.hippodrome}>
                  {h.hippodrome} ({h.country}) — {h.racesCount} courses
                </option>
              ))}
            </select>
            <select
              value={explorerStartType}
              onChange={(e) => setExplorerStartType(e.target.value as 'ALL' | RaceStartType)}
              className="px-2.5 py-1.5 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200"
            >
              <option value="ALL">Tous départs</option>
              <option value="TROT_AUTOSTART">Autostart</option>
              <option value="TROT_VOLTE_RECUL">Volte avec recul</option>
              <option value="TROT_VOLTE">Volte (1 poteau)</option>
              <option value="PLAT_STALLES">Stalles Plat</option>
              <option value="OBSTACLE">Obstacle</option>
            </select>
          </div>
        </div>

        {/* Quick-access major French tracks */}
        <div className="flex flex-wrap gap-1.5">
          {featuredHippodromes.map((h) => {
            const active = h.hippodrome === selectedHippodrome;
            return (
              <button
                key={h.hippodrome}
                type="button"
                onClick={() => {
                  setSelectedHippodrome(h.hippodrome);
                  setExplorerStartType('ALL');
                }}
                className={`px-2.5 py-1 text-xs rounded-md border transition-colors cursor-pointer ${
                  active
                    ? 'bg-teal-700 text-white border-teal-700 font-semibold'
                    : 'bg-slate-50 dark:bg-slate-800/50 text-slate-700 dark:text-slate-300 border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800'
                }`}
              >
                {h.hippodrome}
                <span className="ml-1 font-mono-num opacity-75">({h.racesCount})</span>
              </button>
            );
          })}
        </div>

        {selectedTrackProfile && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 pt-2 border-t border-slate-200 dark:border-slate-800">
            <div className="space-y-3">
              <div className="p-3.5 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/30 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-bold text-slate-900 dark:text-slate-100">
                    {selectedTrackProfile.hippodrome}
                  </span>
                  <span className="text-xs font-mono-num text-slate-500 dark:text-slate-400">
                    {selectedTrackProfile.country}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2 text-xs font-mono-num">
                  <div>
                    <div className="text-[11px] font-sans text-slate-500">Courses 2026</div>
                    <div className="font-semibold text-slate-900 dark:text-slate-100">
                      {fmtInt(selectedTrackProfile.racesCount)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-sans text-slate-500">Partants</div>
                    <div className="font-semibold text-slate-900 dark:text-slate-100">
                      {fmtInt(selectedTrackProfile.runnersCount)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-sans text-slate-500">Disciplines</div>
                    <div className="font-sans font-medium text-slate-700 dark:text-slate-300">
                      {selectedTrackProfile.disciplines.map((d) => DISCIPLINE_LABELS[d] || d).join(', ')}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-sans text-slate-500">Biais détectés</div>
                    <div className="font-semibold text-teal-700 dark:text-teal-400">
                      +{selectedTrackProfile.positiveBiasesCount} / -{selectedTrackProfile.negativeBiasesCount}
                    </div>
                  </div>
                </div>
              </div>

              {topPositiveBias && (
                <div className="p-3.5 rounded-lg border border-emerald-200 dark:border-emerald-900/70 bg-emerald-50/60 dark:bg-emerald-950/20 space-y-1">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-emerald-800 dark:text-emerald-300">
                    Meilleur levier positif détecté
                  </div>
                  <div className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                    {topPositiveBias.startTypeLabel || START_TYPE_LABELS[topPositiveBias.startType]} ·{' '}
                    {topPositiveBias.segmentLabel}
                  </div>
                  <div className="text-xs font-mono-num text-emerald-800 dark:text-emerald-300">
                    n={topPositiveBias.starts} · Lift Gagnant {fmtPct(topPositiveBias.winLiftPct, true, 1)} · z=
                    {getDominantZ(topPositiveBias) >= 0 ? '+' : ''}
                    {getDominantZ(topPositiveBias).toFixed(2)} · ROI SG {fmtPct(topPositiveBias.sgRoiPct, true, 1)}
                  </div>
                </div>
              )}

              {topNegativeBias && (
                <div className="p-3.5 rounded-lg border border-rose-200 dark:border-rose-900/70 bg-rose-50/60 dark:bg-rose-950/20 space-y-1">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-rose-800 dark:text-rose-300">
                    Principal piège statistique
                  </div>
                  <div className="text-xs font-semibold text-slate-900 dark:text-slate-100">
                    {topNegativeBias.startTypeLabel || START_TYPE_LABELS[topNegativeBias.startType]} ·{' '}
                    {topNegativeBias.segmentLabel}
                  </div>
                  <div className="text-xs font-mono-num text-rose-800 dark:text-rose-300">
                    n={topNegativeBias.starts} · Lift Placé {fmtPct(topNegativeBias.placeLiftPct, true, 1)} · z=
                    {getDominantZ(topNegativeBias).toFixed(2)} · ROI SP {fmtPct(topNegativeBias.spRoiPct, true, 1)}
                  </div>
                </div>
              )}
            </div>

            <div className="lg:col-span-2 space-y-2">
              <div className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                Lift moyen (Victoire & Placé) par numéro / corde sur {selectedTrackProfile.hippodrome}
              </div>
              {selectedTrackNumberChart.length === 0 ? (
                <div className="h-56 rounded-lg border border-dashed border-slate-300 dark:border-slate-700 flex items-center justify-center p-6 text-center text-xs text-slate-500 dark:text-slate-400">
                  Aucun numéro isolé n’atteint encore un écart statistique significatif sur ce filtre — le marché est
                  globalement efficient sur cette piste et le moteur reste neutre.
                </div>
              ) : (
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={selectedTrackNumberChart} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" opacity={0.2} vertical={false} />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#64748b' }} />
                      <YAxis
                        tickFormatter={(v) => `${v > 0 ? '+' : ''}${v}%`}
                        tick={{ fontSize: 11, fill: '#64748b' }}
                      />
                      <ReferenceLine y={0} stroke="#64748b" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          borderColor: '#334155',
                          borderRadius: '8px',
                          fontSize: '12px',
                          color: '#f8fafc',
                        }}
                        formatter={(_v, _n, item) => {
                          const p = item?.payload as (typeof selectedTrackNumberChart)[number] | undefined;
                          if (!p) return ['', ''];
                          return [
                            `Gagnant ${p.winLiftPct >= 0 ? '+' : ''}${p.winLiftPct.toFixed(1)}% · Placé ${p.placeLiftPct >= 0 ? '+' : ''}${p.placeLiftPct.toFixed(1)}% · z=${p.zScore >= 0 ? '+' : ''}${p.zScore.toFixed(2)} · ROI SG ${p.sgRoi >= 0 ? '+' : ''}${p.sgRoi.toFixed(1)}% (n=${p.starts})`,
                            p.startTypeLabel,
                          ];
                        }}
                      />
                      <Bar dataKey="liftPct" radius={[4, 4, 0, 0]}>
                        {selectedTrackNumberChart.map((entry, idx) => (
                          <Cell key={`${entry.name}-${idx}`} fill={entry.liftPct >= 0 ? '#0d9488' : '#e11d48'} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>
        )}
      </section>

      {/* Section 3: Full Factual Biases Table */}
      <section className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 overflow-hidden">
        <div className="p-5 border-b border-slate-200 dark:border-slate-800 space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Classement factuel des biais Hippodrome × Type de départ × Numéro / Zone
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Seuls les segments avec un échantillon suffisant et un z-score significatif sont listés et utilisés par
                le moteur (avec rétrécissement bayésien pour éviter tout sur-apprentissage).
              </p>
            </div>
            <span className="text-xs font-mono-num font-semibold text-slate-600 dark:text-slate-300 shrink-0">
              {filteredBiases.length} biais affichés
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
            <div className="relative col-span-2 sm:col-span-1">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Hippodrome ou N°…"
                className="w-full pl-8 pr-2.5 py-1.5 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100"
              />
            </div>

            <select
              value={countryFilter}
              onChange={(e) => setCountryFilter(e.target.value as 'ALL' | 'FRA')}
              className="px-2.5 py-1.5 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200"
            >
              <option value="FRA">France (PMU FR)</option>
              <option value="ALL">Tous pays (PMU+)</option>
            </select>

            <select
              value={disciplineFilter}
              onChange={(e) => setDisciplineFilter(e.target.value as 'ALL' | Discipline)}
              className="px-2.5 py-1.5 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200"
            >
              <option value="ALL">Toutes disciplines</option>
              <option value="ATTELE">Trot Attelé</option>
              <option value="MONTE">Trot Monté</option>
              <option value="PLAT">Galop Plat</option>
              <option value="OBSTACLE">Obstacles</option>
            </select>

            <select
              value={startTypeFilter}
              onChange={(e) => setStartTypeFilter(e.target.value as 'ALL' | RaceStartType)}
              className="px-2.5 py-1.5 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200"
            >
              <option value="ALL">Tous départs</option>
              <option value="TROT_AUTOSTART">Autostart</option>
              <option value="TROT_VOLTE_RECUL">Volte avec recul</option>
              <option value="TROT_VOLTE">Volte (1 poteau)</option>
              <option value="PLAT_STALLES">Stalles Plat</option>
              <option value="OBSTACLE">Obstacle</option>
            </select>

            <select
              value={granularityFilter}
              onChange={(e) => setGranularityFilter(e.target.value as 'ALL' | 'NUMBER' | 'ZONE')}
              className="px-2.5 py-1.5 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200"
            >
              <option value="ALL">Numéros & Zones</option>
              <option value="NUMBER">Numéros / Cordes exacts</option>
              <option value="ZONE">Zones de départ</option>
            </select>

            <select
              value={verdictFilter}
              onChange={(e) => setVerdictFilter(e.target.value as 'ALL' | 'POSITIVE' | 'NEGATIVE')}
              className="px-2.5 py-1.5 text-xs rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200"
            >
              <option value="ALL">Tous verdicts</option>
              <option value="POSITIVE">Favorables (+)</option>
              <option value="NEGATIVE">Défavorables (-)</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/40 text-[11px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
                <th className="py-2.5 px-4">Hippodrome</th>
                <th className="py-2.5 px-3">Type de course</th>
                <th className="py-2.5 px-3">Numéro / Zone</th>
                <th className="py-2.5 px-3 text-right">Partants</th>
                <th className="py-2.5 px-3 text-right">Gagnant (Obs / Mkt)</th>
                <th className="py-2.5 px-3 text-right">Placé (Obs / Mkt)</th>
                <th className="py-2.5 px-3 text-right">Score z</th>
                <th className="py-2.5 px-3 text-right">ROI Réel SG / SP</th>
                <th className="py-2.5 px-3 text-right">Facteur moteur</th>
                <th className="py-2.5 px-4">Verdict</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
              {filteredBiases.length === 0 ? (
                <tr>
                  <td colSpan={10} className="py-8 text-center text-slate-500 dark:text-slate-400">
                    Aucun biais ne correspond aux filtres sélectionnés.
                  </td>
                </tr>
              ) : (
                filteredBiases.slice(0, 120).map((row) => {
                  const domZ = getDominantZ(row);
                  return (
                    <tr
                      key={`${row.hippodrome}|${row.discipline}|${row.startType}|${row.segmentKind}|${row.segmentLabel}`}
                      className="hover:bg-slate-50/80 dark:hover:bg-slate-800/40 transition-colors"
                    >
                      <td className="py-2.5 px-4">
                        <button
                          type="button"
                          onClick={() => {
                            setSelectedHippodrome(row.hippodrome);
                            setExplorerStartType(row.startType);
                          }}
                          className="font-semibold text-slate-900 dark:text-slate-100 hover:text-teal-700 dark:hover:text-teal-400 inline-flex items-center gap-1 cursor-pointer text-left"
                        >
                          <span>{row.hippodrome}</span>
                          <ArrowUpRight className="w-3 h-3 opacity-50" />
                        </button>
                        <span className="ml-1.5 text-[10px] font-mono-num text-slate-400">{row.country}</span>
                      </td>
                      <td className="py-2.5 px-3 text-slate-600 dark:text-slate-300 whitespace-nowrap">
                        {row.startTypeLabel || START_TYPE_LABELS[row.startType]}
                      </td>
                      <td className="py-2.5 px-3 font-medium text-slate-900 dark:text-slate-100 whitespace-nowrap">
                        {row.segmentLabel}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num text-slate-700 dark:text-slate-300">
                        {fmtInt(row.starts)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num whitespace-nowrap">
                        <span className="font-semibold text-slate-900 dark:text-slate-100">
                          {row.winRatePct.toFixed(1)}%
                        </span>
                        <span className="text-slate-400"> / {row.expectedWinRatePct.toFixed(1)}%</span>
                        <span
                          className={`ml-1.5 text-[11px] ${
                            row.winLiftPct >= 0
                              ? 'text-emerald-700 dark:text-emerald-400'
                              : 'text-rose-700 dark:text-rose-400'
                          }`}
                        >
                          ({row.winLiftPct >= 0 ? '+' : ''}
                          {row.winLiftPct.toFixed(0)}%)
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num whitespace-nowrap">
                        <span className="font-semibold text-slate-900 dark:text-slate-100">
                          {row.placeRatePct.toFixed(1)}%
                        </span>
                        <span className="text-slate-400"> / {row.expectedPlaceRatePct.toFixed(1)}%</span>
                      </td>
                      <td
                        className={`py-2.5 px-3 text-right font-mono-num font-semibold ${
                          domZ >= 1.95
                            ? 'text-emerald-700 dark:text-emerald-400'
                            : domZ <= -1.95
                              ? 'text-rose-700 dark:text-rose-400'
                              : 'text-slate-700 dark:text-slate-300'
                        }`}
                      >
                        {domZ >= 0 ? '+' : ''}
                        {domZ.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num whitespace-nowrap">
                        <span
                          className={
                            row.sgRoiPct >= 0
                              ? 'text-emerald-700 dark:text-emerald-400 font-semibold'
                              : 'text-slate-500 dark:text-slate-400'
                          }
                        >
                          {fmtPct(row.sgRoiPct, true, 1)}
                        </span>
                        <span className="text-slate-400"> / </span>
                        <span
                          className={
                            row.spRoiPct >= 0
                              ? 'text-emerald-700 dark:text-emerald-400 font-semibold'
                              : 'text-slate-500 dark:text-slate-400'
                          }
                        >
                          {fmtPct(row.spRoiPct, true, 1)}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono-num">
                        <span
                          className={
                            row.engineFactorPct > 0
                              ? 'text-teal-700 dark:text-teal-400 font-semibold'
                              : row.engineFactorPct < 0
                                ? 'text-rose-700 dark:text-rose-400 font-semibold'
                                : 'text-slate-400'
                          }
                        >
                          {row.engineFactorPct > 0 ? '+' : ''}
                          {row.engineFactorPct.toFixed(1)}%
                        </span>
                      </td>
                      <td className="py-2.5 px-4 whitespace-nowrap">
                        <span
                          className={`inline-block px-2 py-0.5 text-[11px] font-medium rounded border ${verdictBadgeClasses(row.verdict)}`}
                        >
                          {verdictLabel(row.verdict)}
                        </span>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
