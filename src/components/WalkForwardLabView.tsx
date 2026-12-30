import { useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronUp, RefreshCw, RotateCcw, Save, Sparkles } from 'lucide-react';
import type {
  BetFormat,
  EngineConfig,
  MultiBetRiskProfile,
  TrackRecordSummary,
  WalkForwardOptimizationResult,
} from '../types/turf';
import {
  autoOptimizeEngine,
  fetchSimulationBets,
  FORMAT_LABELS,
  fmtBrier,
  fmtEur,
  fmtInt,
  fmtLastSync,
  fmtPct,
  loadLocalEngineConfig,
  recalibrateEngine,
  resetEngine,
  resetSimulationLossLimit,
  saveEngineConfig,
  saveLocalEngineConfig,
} from '../lib/api';
import { PreStartTruthArchiveCard } from './PreStartTruthArchiveCard';
import { V3ProEnginePanel } from './V3ProEnginePanel';

interface WalkForwardLabViewProps {
  summary: TrackRecordSummary;
  onConfigDraftSaved: (cfg: EngineConfig, nextSummary?: TrackRecordSummary | null) => void;
  onNotify?: (message: string) => void;
  onSummaryUpdated: (next: TrackRecordSummary, message: string) => void;
  onOpenHippodromes?: () => void;
}

const ALL_FORMATS: BetFormat[] = [
  'SIMPLE_GAGNANT',
  'SIMPLE_PLACE',
  'COUPLE_GAGNANT',
  'COUPLE_PLACE',
  'DEUX_SUR_QUATRE',
  'TRIO',
  'MULTI',
  'PICK5',
  'QUINTE',
];

export function WalkForwardLabView({
  summary,
  onConfigDraftSaved,
  onNotify,
  onSummaryUpdated,
  onOpenHippodromes,
}: WalkForwardLabViewProps) {
  const [config, setConfig] = useState<EngineConfig>(() => {
    const local = loadLocalEngineConfig();
    if (local && local.userCustomized && !summary.configUserCustomized) {
      return { ...local.config };
    }
    return { ...summary.config };
  });
  const [running, setRunning] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedAt, setSavedAt] = useState<string | null>(
    () => summary.configSavedAt ?? loadLocalEngineConfig()?.savedAt ?? null,
  );
  const [error, setError] = useState<string | null>(null);
  const [simWalletBankroll, setSimWalletBankroll] = useState<number>(200);
  const [simLossLocked, setSimLossLocked] = useState<boolean>(false);
  const [simLossBaseline, setSimLossBaseline] = useState<number>(200);
  const [simLossCurrent, setSimLossCurrent] = useState<number>(0);
  const [simLossTriggerFloor, setSimLossTriggerFloor] = useState<number | null>(null);
  const [resettingLossLimit, setResettingLossLimit] = useState<boolean>(false);
  const [optimizing, setOptimizing] = useState<boolean>(false);
  const [engineStatsBanner, setEngineStatsBanner] = useState<{
    subtitle: string;
    before?: {
      roiPct: number;
      hitRatePct: number;
      racesPerDay?: number;
      betsPerDay?: number;
    };
    changedParams?: Array<{ label: string; before: string; after: string }>;
  } | null>(null);
  const [multiBetExpanded, setMultiBetExpanded] = useState<boolean>(false);
  const saveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const saveSeqRef = useRef(0);
  const pendingSaveRef = useRef(false);
  const latestDraftRef = useRef<EngineConfig>(config);
  const onConfigDraftSavedRef = useRef(onConfigDraftSaved);

  const extractSummaryMetrics = (s: TrackRecordSummary) => {
    const totalFormatBets = s.byFormat.reduce((acc, r) => acc + r.betsCount, 0);
    const totalFormatHits = s.byFormat.reduce((acc, r) => acc + r.hitsCount, 0);
    const fallbackHitRate = totalFormatBets > 0 ? (totalFormatHits / totalFormatBets) * 100 : 0;
    const hitRatePct =
      typeof s.headline.v2CalHitRatePct === 'number' ? s.headline.v2CalHitRatePct : Number(fallbackHitRate.toFixed(2));
    const racesPerDay = typeof s.headline.racesPerDay === 'number' ? s.headline.racesPerDay : undefined;
    const betsPerDay = typeof s.headline.betsPerDay === 'number' ? s.headline.betsPerDay : undefined;
    const liveRacesPerDay =
      typeof s.headline.liveRacesPerDay === 'number' ? s.headline.liveRacesPerDay : undefined;
    const liveBetsPerDay =
      typeof s.headline.liveBetsPerDay === 'number' ? s.headline.liveBetsPerDay : undefined;
    const liveDaysCount =
      typeof s.headline.liveDaysCount === 'number' ? s.headline.liveDaysCount : undefined;
    const todayPlayedRaces =
      typeof s.headline.todayPlayedRaces === 'number' ? s.headline.todayPlayedRaces : undefined;
    const todayBetsCount =
      typeof s.headline.todayBetsCount === 'number' ? s.headline.todayBetsCount : undefined;
    return {
      roiPct: s.headline.v2CalRoiPct,
      hitRatePct,
      racesPerDay,
      betsPerDay,
      liveRacesPerDay,
      liveBetsPerDay,
      liveDaysCount,
      todayPlayedRaces,
      todayBetsCount,
      sharpeRatio: s.headline.sharpeRatio,
      maxDrawdownPct: s.headline.maxDrawdownPct,
      betsCount: s.headline.v2BetsCount,
      netProfit: s.headline.v2CalNetProfit,
    };
  };

  const computeConfigDiff = (prevCfg: EngineConfig, nextCfg: EngineConfig) => {
    const diffs: Array<{ label: string; before: string; after: string }> = [];
    const pushDiff = (label: string, bVal: string, aVal: string) => {
      if (bVal !== aVal) diffs.push({ label, before: bVal, after: aVal });
    };
    pushDiff(
      'Ouverture',
      `${Math.round(prevCfg.recommendationOpenness ?? 88)} %`,
      `${Math.round(nextCfg.recommendationOpenness ?? 88)} %`,
    );
    pushDiff(
      'Proba min pari',
      `${Math.round((prevCfg.minBetWinProb ?? 0) * 100)} %`,
      `${Math.round((nextCfg.minBetWinProb ?? 0) * 100)} %`,
    );
    pushDiff(
      'Proba min scénario',
      `${Math.round((prevCfg.minScenarioHitProb ?? 0.4) * 100)} %`,
      `${Math.round((nextCfg.minScenarioHitProb ?? 0.4) * 100)} %`,
    );
    pushDiff(
      'Kelly (α)',
      `${Math.round(prevCfg.kellyFraction * 100)} %`,
      `${Math.round(nextCfg.kellyFraction * 100)} %`,
    );
    pushDiff(
      'Ajustement mises',
      `${Math.round(prevCfg.stakeScalePct ?? 100)} %`,
      `${Math.round(nextCfg.stakeScalePct ?? 100)} %`,
    );
    pushDiff(
      'Capitalisation',
      prevCfg.dynamicBankrollCompounding !== false ? 'Dynamique' : 'Fixe',
      nextCfg.dynamicBankrollCompounding !== false ? 'Dynamique' : 'Fixe',
    );
    pushDiff('EV min Gagnant', `${(prevCfg.minEvWin * 100).toFixed(1)} %`, `${(nextCfg.minEvWin * 100).toFixed(1)} %`);
    pushDiff('EV min Placé', `${(prevCfg.minEvPlace * 100).toFixed(1)} %`, `${(nextCfg.minEvPlace * 100).toFixed(1)} %`);
    pushDiff(
      'EV min Exotiques',
      `${(prevCfg.minEvExotic * 100).toFixed(1)} %`,
      `${(nextCfg.minEvExotic * 100).toFixed(1)} %`,
    );
    pushDiff(
      'Masse',
      prevCfg.includeOfflinePmu === true ? 'e-PMU + Point de vente' : 'e-PMU Internet',
      nextCfg.includeOfflinePmu === true ? 'e-PMU + Point de vente' : 'e-PMU Internet',
    );
    if ([...prevCfg.enabledFormats].sort().join(',') !== [...nextCfg.enabledFormats].sort().join(',')) {
      pushDiff('Formats PMU', `${prevCfg.enabledFormats.length} actifs`, `${nextCfg.enabledFormats.length} actifs`);
    }
    return diffs;
  };

  const applySimSnapshot = (res: Awaited<ReturnType<typeof fetchSimulationBets>> | null | undefined) => {
    if (!res) return;
    const bk = res.wallet?.currentBankroll;
    if (typeof bk === 'number' && Number.isFinite(bk) && bk > 0) {
      setSimWalletBankroll(bk);
    }
    const ab = res.autoBetting;
    setSimLossLocked(Boolean(ab?.lossLimitLocked));
    if (typeof ab?.lossLimitBaselineBankroll === 'number' && Number.isFinite(ab.lossLimitBaselineBankroll)) {
      setSimLossBaseline(ab.lossLimitBaselineBankroll);
    } else if (typeof bk === 'number' && Number.isFinite(bk)) {
      setSimLossBaseline(bk);
    }
    if (typeof ab?.lossLimitCurrentLossEur === 'number' && Number.isFinite(ab.lossLimitCurrentLossEur)) {
      setSimLossCurrent(ab.lossLimitCurrentLossEur);
    }
    setSimLossTriggerFloor(
      typeof ab?.lossLimitTriggerFloorEur === 'number' && Number.isFinite(ab.lossLimitTriggerFloorEur)
        ? ab.lossLimitTriggerFloorEur
        : null,
    );
  };

  useEffect(() => {
    let active = true;
    void fetchSimulationBets(false)
      .then((res) => {
        if (!active) return;
        applySimSnapshot(res);
      })
      .catch(() => null);
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    onConfigDraftSavedRef.current = onConfigDraftSaved;
  }, [onConfigDraftSaved]);

  useEffect(() => {
    if (pendingSaveRef.current) return;
    const local = loadLocalEngineConfig();
    if (local?.userCustomized && !summary.configUserCustomized) {
      return;
    }
    setConfig({ ...summary.config });
    latestDraftRef.current = { ...summary.config };
    if (summary.configSavedAt) setSavedAt(summary.configSavedAt);
  }, [summary.config, summary.configSavedAt, summary.configUserCustomized]);

  const updateConfig = (updater: (prev: EngineConfig) => EngineConfig) => {
    const seq = ++saveSeqRef.current;
    pendingSaveRef.current = true;
    setConfig((prev) => {
      const next = updater(prev);
      latestDraftRef.current = next;
      if ((next.autoLossLimitPct ?? 0) <= 0) {
        setSimLossLocked(false);
      }
      const localTs = saveLocalEngineConfig(next, new Date().toISOString(), true);
      setSavedAt(localTs);
      if (saveTimerRef.current) clearTimeout(saveTimerRef.current);
      saveTimerRef.current = setTimeout(() => {
        saveTimerRef.current = null;
        void saveEngineConfig(next)
          .then((res) => {
            if (saveSeqRef.current === seq) {
              pendingSaveRef.current = false;
              const ts = res.configSavedAt ?? localTs;
              saveLocalEngineConfig(res.config, ts, true);
              setSavedAt(ts);
              onConfigDraftSavedRef.current(res.config, res.summary);
              void fetchSimulationBets(false).then(applySimSnapshot).catch(() => null);
            }
          })
          .catch(() => {
            if (saveSeqRef.current === seq) {
              pendingSaveRef.current = false;
            }
          });
      }, 200);
      return next;
    });
  };

  useEffect(() => {
    return () => {
      if (saveTimerRef.current) {
        clearTimeout(saveTimerRef.current);
        saveTimerRef.current = null;
        const draft = latestDraftRef.current;
        saveLocalEngineConfig(draft, new Date().toISOString(), true);
        void saveEngineConfig(draft)
          .then((res) => {
            saveLocalEngineConfig(res.config, res.configSavedAt ?? new Date().toISOString(), true);
            onConfigDraftSavedRef.current(res.config, res.summary);
          })
          .catch(() => {
            onConfigDraftSavedRef.current(draft);
          });
      }
    };
  }, []);

  const toggleFormat = (format: BetFormat) => {
    updateConfig((prev) => {
      const exists = prev.enabledFormats.includes(format);
      if (exists && prev.enabledFormats.length === 1) return prev;
      return {
        ...prev,
        enabledFormats: exists
          ? prev.enabledFormats.filter((f) => f !== format)
          : [...prev.enabledFormats, format],
      };
    });
  };

  const handleSaveConfig = async () => {
    if (saveTimerRef.current) {
      clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    saveSeqRef.current++;
    pendingSaveRef.current = false;
    setSaving(true);
    setError(null);
    const prevMetrics = extractSummaryMetrics(summary);
    const prevCfg = summary.config;
    try {
      const localTs = saveLocalEngineConfig(config, new Date().toISOString(), true);
      const configChanged =
        Boolean(summary.recalibratedConfigDirty) ||
        JSON.stringify(config) !== JSON.stringify(summary.config);
      if (configChanged) {
        const next = await recalibrateEngine(
          config,
          'Sauvegarde manuelle des réglages Walk-Forward',
        );
        const ts = next.configSavedAt ?? localTs;
        saveLocalEngineConfig(next.config, ts, true);
        setConfig({ ...next.config });
        latestDraftRef.current = { ...next.config };
        if ((next.config.autoLossLimitPct ?? 0) <= 0) {
          setSimLossLocked(false);
        }
        setSavedAt(ts);
        setEngineStatsBanner({
          subtitle: `Mis à jour après sauvegarde et recalcul (${next.datasetStats.computeTimeMs} ms)`,
          before: prevMetrics,
          changedParams: computeConfigDiff(prevCfg, next.config),
        });
        onSummaryUpdated(next, 'Réglages du moteur Walk-Forward sauvegardés et appliqués.');
        void fetchSimulationBets(false).then(applySimSnapshot).catch(() => null);
      } else {
        const res = await saveEngineConfig(config);
        const ts = res.configSavedAt ?? localTs;
        saveLocalEngineConfig(res.config, ts, true);
        if ((res.config.autoLossLimitPct ?? 0) <= 0) {
          setSimLossLocked(false);
        }
        setSavedAt(ts);
        onConfigDraftSaved(res.config, res.summary);
        onNotify?.('Réglages du moteur Walk-Forward sauvegardés et appliqués aux courses du jour.');
        void fetchSimulationBets(false).then(applySimSnapshot).catch(() => null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Échec de la sauvegarde des réglages');
    } finally {
      setSaving(false);
    }
  };

  const handleRecalculate = async () => {
    if (saveTimerRef.current) {
      clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    saveSeqRef.current++;
    pendingSaveRef.current = false;
    setRunning(true);
    setError(null);
    const prevMetrics = extractSummaryMetrics(summary);
    const prevCfg = summary.config;
    try {
      const next = await recalibrateEngine(config);
      const ts = next.configSavedAt ?? new Date().toISOString();
      saveLocalEngineConfig(next.config, ts, true);
      setConfig({ ...next.config });
      latestDraftRef.current = { ...next.config };
      if ((next.config.autoLossLimitPct ?? 0) <= 0) {
        setSimLossLocked(false);
      }
      setSavedAt(ts);
      setEngineStatsBanner({
        subtitle: `Mis à jour après recalcul du Track-Record (${next.datasetStats.computeTimeMs} ms · ${fmtInt(next.datasetStats.finishedRaces)} courses)`,
        before: prevMetrics,
        changedParams: computeConfigDiff(prevCfg, next.config),
      });
      onSummaryUpdated(
        next,
        `Walk-Forward recalculé et enregistré (${fmtInt(next.datasetStats.totalRunners)} partants · ${fmtInt(next.datasetStats.finishedRaces)} courses intégrées) · ROI ${fmtPct(next.headline.v2CalRoiPct, true)}`,
      );
      void fetchSimulationBets(false).then(applySimSnapshot).catch(() => null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Échec du recalcul Walk-Forward');
    } finally {
      setRunning(false);
    }
  };

  const handleReset = async () => {
    if (saveTimerRef.current) {
      clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    saveSeqRef.current++;
    pendingSaveRef.current = false;
    setRunning(true);
    setError(null);
    const prevMetrics = extractSummaryMetrics(summary);
    const prevCfg = summary.config;
    try {
      const next = await resetEngine();
      const ts = next.configSavedAt ?? new Date().toISOString();
      saveLocalEngineConfig(next.config, ts, false);
      setConfig({ ...next.config });
      latestDraftRef.current = { ...next.config };
      setSimLossLocked(false);
      setSavedAt(ts);
      setEngineStatsBanner({
        subtitle: `Paramètres optimaux par défaut restaurés (${next.datasetStats.computeTimeMs} ms)`,
        before: prevMetrics,
        changedParams: computeConfigDiff(prevCfg, next.config),
      });
      onSummaryUpdated(next, 'Paramètres optimaux Walk-Forward V2 restaurés.');
      void fetchSimulationBets(false).then(applySimSnapshot).catch(() => null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Échec de la réinitialisation');
    } finally {
      setRunning(false);
    }
  };

  const handleResetLossLimitFromLab = async () => {
    setResettingLossLimit(true);
    try {
      const updated = await resetSimulationLossLimit();
      applySimSnapshot(updated);
      onNotify?.(
        `Seuil de perte réinitialisé sur le portefeuille actuel (${updated.wallet.currentBankroll.toFixed(2)} €).`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Impossible de réinitialiser le seuil de perte.');
    } finally {
      setResettingLossLimit(false);
    }
  };

  const handleAutoOptimize = async (overrideDraft?: EngineConfig) => {
    if (saveTimerRef.current) {
      clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    saveSeqRef.current++;
    pendingSaveRef.current = false;
    setOptimizing(true);
    setError(null);
    try {
      const targetCfg = overrideDraft ?? latestDraftRef.current;
      const res = await autoOptimizeEngine({ ...targetCfg, targetRacesPerDay: 0 });
      const nextCfg: EngineConfig = { ...res.summary.config };
      const opt: WalkForwardOptimizationResult = res.optimization;
      setEngineStatsBanner({
        subtitle: opt.improved
          ? `Combinaison optimale appliquée (${opt.testedCombinations} combinaisons testées en ${(opt.computeTimeMs / 1000).toFixed(1)} s)`
          : `Configuration optimale confirmée (${opt.testedCombinations} combinaisons testées en ${(opt.computeTimeMs / 1000).toFixed(1)} s)`,
        before: {
          roiPct: opt.before.roiPct,
          hitRatePct: opt.before.hitRatePct,
          racesPerDay: opt.before.racesPerDay,
          betsPerDay: opt.before.betsPerDay,
        },
        changedParams: opt.changedParams,
      });
      setConfig(nextCfg);
      latestDraftRef.current = nextCfg;
      const nowIso = res.summary.configSavedAt || saveLocalEngineConfig(nextCfg);
      saveLocalEngineConfig(nextCfg, nowIso, true);
      setSavedAt(nowIso);
      onSummaryUpdated(
        res.summary,
        `Auto-optimisation appliquée : ROI ${fmtPct(opt.after.roiPct, true)} · Réussite ${opt.after.hitRatePct.toFixed(1)} % · Sharpe ${opt.after.sharpeRatio.toFixed(2)}.`,
      );
      void fetchSimulationBets(false).then(applySimSnapshot).catch(() => null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Erreur lors de l’auto-optimisation Walk-Forward.');
    } finally {
      setOptimizing(false);
    }
  };

  const liveMetrics = extractSummaryMetrics(summary);
  const activeEngineCfg = summary.config;

  return (
    <div className="space-y-8">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between border-b border-slate-200 dark:border-slate-800 pb-5">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-100">
            Moteur Walk-Forward &amp; Pilotage des Paris
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Réglages essentiels à fort impact sur le ROI, le volume, le taux de succès et les mises — évalués jour après jour (J-1 → J)
            sur {fmtInt(summary.datasetStats.totalRunners)} partants ({fmtInt(summary.datasetStats.finishedRaces)} courses terminées)
          </p>
        </div>
        <div className="flex flex-col items-end gap-1.5 shrink-0">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={running || saving || optimizing}
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Réinitialiser
            </button>
            <button
              type="button"
              disabled={running || saving || optimizing}
              onClick={handleSaveConfig}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-teal-800 dark:text-teal-200 bg-teal-50 dark:bg-teal-950/60 border border-teal-300 dark:border-teal-700 rounded-md hover:bg-teal-100 dark:hover:bg-teal-900/60 disabled:opacity-50 whitespace-nowrap cursor-pointer"
            >
              <Save className="w-3.5 h-3.5" />
              {saving ? 'Sauvegarde...' : 'Sauvegarder'}
            </button>
            <button
              type="button"
              disabled={running || saving || optimizing}
              onClick={() => void handleAutoOptimize()}
              title="Optimise automatiquement l'équilibre taux de succès, ROI, Sharpe et volume suffisant de courses jouables par journée PMU"
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-white bg-emerald-700 hover:bg-emerald-800 rounded-md disabled:opacity-50 whitespace-nowrap cursor-pointer"
            >
              <Sparkles className={`w-3.5 h-3.5 ${optimizing ? 'animate-pulse' : ''}`} />
              {optimizing ? 'Optimisation ROI / Succès...' : 'Auto-optimiser ROI / Succès'}
            </button>
            <button
              type="button"
              disabled={running || saving || optimizing}
              onClick={handleRecalculate}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 rounded-md disabled:opacity-50 whitespace-nowrap cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${running ? 'animate-spin' : ''}`} />
              {running
                ? `Recalcul sur ${fmtInt(summary.datasetStats.totalRunners)} partants...`
                : 'Recalculer le Track-Record'}
            </button>
          </div>
          {savedAt && (
            <span className="text-[11px] font-mono-num text-slate-500 dark:text-slate-400">
              Réglages sauvegardés : {fmtLastSync(savedAt)}
            </span>
          )}
        </div>
      </div>

      {error && (
        <div className="p-4 border border-rose-300 dark:border-rose-800 bg-rose-50 dark:bg-rose-950/40 rounded-md text-xs text-rose-700 dark:text-rose-300">
          {error}
        </div>
      )}

      {/* Permanent Statistiques du moteur panel — always visible & refreshed on Recalculate / Auto-Optimize / Target slider */}
      <div className="p-4 border border-emerald-300 dark:border-emerald-800 bg-emerald-50/70 dark:bg-emerald-950/30 rounded-lg space-y-2.5 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 font-semibold text-emerald-900 dark:text-emerald-200">
            <Sparkles className={`w-4 h-4 text-emerald-700 dark:text-emerald-400 ${running || optimizing ? 'animate-pulse' : ''}`} />
            <span>Statistiques du moteur</span>
          </div>
          <span className="text-[11px] font-mono-num text-emerald-800/90 dark:text-emerald-300/90">
            {running
              ? 'Recalcul Walk-Forward en cours...'
              : optimizing
                ? 'Optimisation des paramètres en cours...'
                : engineStatsBanner?.subtitle ??
                  `Track-Record actif · ${fmtInt(summary.datasetStats.finishedRaces)} courses (${summary.datasetStats.computeTimeMs} ms)`}
          </span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 font-mono-num">
          <div className="bg-white/80 dark:bg-slate-900/70 rounded border border-emerald-200/80 dark:border-emerald-900 px-3 py-2">
            <div className="text-[11px] text-slate-500 dark:text-slate-400">ROI Walk-Forward</div>
            <div className="font-semibold text-emerald-800 dark:text-emerald-300">
              {engineStatsBanner?.before &&
              Math.abs(engineStatsBanner.before.roiPct - liveMetrics.roiPct) >= 0.01 ? (
                <>
                  {fmtPct(engineStatsBanner.before.roiPct, true)} → {fmtPct(liveMetrics.roiPct, true)}
                </>
              ) : (
                fmtPct(liveMetrics.roiPct, true)
              )}
            </div>
          </div>
          <div className="bg-white/80 dark:bg-slate-900/70 rounded border border-emerald-200/80 dark:border-emerald-900 px-3 py-2">
            <div className="text-[11px] text-slate-500 dark:text-slate-400">Taux de succès</div>
            <div className="font-semibold text-emerald-800 dark:text-emerald-300">
              {engineStatsBanner?.before &&
              Math.abs(engineStatsBanner.before.hitRatePct - liveMetrics.hitRatePct) >= 0.05 ? (
                <>
                  {engineStatsBanner.before.hitRatePct.toFixed(1)} % → {liveMetrics.hitRatePct.toFixed(1)} %
                </>
              ) : (
                `${liveMetrics.hitRatePct.toFixed(1)} %`
              )}
            </div>
          </div>
          <div className="bg-white/80 dark:bg-slate-900/70 rounded border border-emerald-200/80 dark:border-emerald-900 px-3 py-2">
            <div className="text-[11px] text-slate-500 dark:text-slate-400">Cadence / journée PMU</div>
            <div className="font-semibold text-teal-800 dark:text-teal-300">
              {typeof liveMetrics.racesPerDay === 'number'
                ? `~${liveMetrics.racesPerDay.toFixed(1)} courses/j`
                : `${fmtInt(liveMetrics.betsCount)} paris`}
              {typeof liveMetrics.betsPerDay === 'number' && (
                <span className="text-[10px] font-normal text-slate-500 dark:text-slate-400">
                  {' '}({liveMetrics.betsPerDay.toFixed(1)} paris/j)
                </span>
              )}
            </div>
            {(typeof liveMetrics.liveRacesPerDay === 'number' || typeof liveMetrics.todayBetsCount === 'number') && (
              <div className="mt-0.5 text-[10px] leading-tight text-slate-500 dark:text-slate-400">
                {typeof liveMetrics.liveRacesPerDay === 'number' && (
                  <span>
                    Live ({liveMetrics.liveDaysCount ?? 0}j) : ~{liveMetrics.liveRacesPerDay.toFixed(1)} c/j
                    {typeof liveMetrics.liveBetsPerDay === 'number' ? ` (${liveMetrics.liveBetsPerDay.toFixed(1)} p/j)` : ''}
                  </span>
                )}
                {typeof liveMetrics.liveRacesPerDay === 'number' && typeof liveMetrics.todayBetsCount === 'number' && ' · '}
                {typeof liveMetrics.todayBetsCount === 'number' && (
                  <span>
                    Auj. : {liveMetrics.todayPlayedRaces ?? 0} c ({liveMetrics.todayBetsCount} p)
                  </span>
                )}
              </div>
            )}
          </div>
          <div className="bg-white/80 dark:bg-slate-900/70 rounded border border-emerald-200/80 dark:border-emerald-900 px-3 py-2">
            <div className="text-[11px] text-slate-500 dark:text-slate-400">Ratio Sharpe / Drawdown</div>
            <div className="font-semibold text-slate-800 dark:text-slate-200">
              {liveMetrics.sharpeRatio.toFixed(2)} · DD {liveMetrics.maxDrawdownPct.toFixed(1)} %
            </div>
          </div>
          <div className="bg-white/80 dark:bg-slate-900/70 rounded border border-emerald-200/80 dark:border-emerald-900 px-3 py-2">
            <div className="text-[11px] text-slate-500 dark:text-slate-400">Volume hors-échantillon</div>
            <div className="font-semibold text-slate-800 dark:text-slate-200">
              {fmtInt(liveMetrics.betsCount)} paris ({fmtEur(liveMetrics.netProfit, true)})
            </div>
          </div>
        </div>
        <div className="text-[11px] text-slate-700 dark:text-slate-300 font-mono-num">
          Réglages actifs : Formats {activeEngineCfg.enabledFormats.length}/9 · Masse {activeEngineCfg.includeOfflinePmu === true ? 'e-PMU + Point de vente' : 'e-PMU Internet'} · Ouverture {Math.round(activeEngineCfg.recommendationOpenness ?? 88)}% · EV min G/P/Exo {(activeEngineCfg.minEvWin * 100).toFixed(1)}% / {(activeEngineCfg.minEvPlace * 100).toFixed(1)}% / {(activeEngineCfg.minEvExotic * 100).toFixed(1)}% · Proba min pari {Math.round((activeEngineCfg.minBetWinProb ?? 0) * 100)}% · Scénario {Math.round((activeEngineCfg.minScenarioHitProb ?? 0.4) * 100)}% · Bankroll {activeEngineCfg.bankroll} € ({activeEngineCfg.dynamicBankrollCompounding !== false ? 'Capitalisation auto' : 'Fixe'}) · Kelly {Math.round(activeEngineCfg.kellyFraction * 100)}% · Mises ×{((activeEngineCfg.stakeScalePct ?? 100) / 100).toFixed(2)}.
        </div>
        {engineStatsBanner?.changedParams && engineStatsBanner.changedParams.length > 0 && (
          <div className="pt-1.5 border-t border-emerald-200/70 dark:border-emerald-900/70 flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono-num text-emerald-900 dark:text-emerald-200">
            <span className="font-sans font-semibold">Curseurs modifiés :</span>
            {engineStatsBanner.changedParams.map((ch) => (
              <span key={ch.label}>
                {ch.label} : {ch.before} → <strong>{ch.after}</strong>
              </span>
            ))}
          </div>
        )}
      </div>

      {/* V3 Pro 5-Block Architecture, Quant Health & 1-Click Presets */}
      <V3ProEnginePanel
        config={config}
        summary={summary}
        busy={running || saving || optimizing}
        onUpdateConfig={updateConfig}
        onRecalculate={handleRecalculate}
        onOpenHippodromes={onOpenHippodromes}
      />

      {/* Simplified High-Impact Controls Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Column 1: Bet Selection, Formats, EV & Probability Filters */}
        <section className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 p-6 space-y-5">
          <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
            Sélection des paris : ROI, Volume &amp; Taux de succès
          </h2>

          <div className="space-y-4">
            {/* Openness / Volume */}
            <div className="p-3.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 space-y-2.5">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-slate-800 dark:text-slate-200">
                  Ouverture / Volume de paris
                </span>
                <span className="font-mono-num font-semibold text-teal-800 dark:text-teal-300">
                  {config.recommendationOpenness ?? 88} % ·{' '}
                  {(config.recommendationOpenness ?? 88) <= 35
                    ? 'Strict'
                    : (config.recommendationOpenness ?? 88) <= 75
                      ? 'Équilibré'
                      : 'Ouvert (Haut Volume)'}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                value={config.recommendationOpenness ?? 88}
                onChange={(e) =>
                  updateConfig((p) => ({ ...p, recommendationOpenness: Number(e.target.value) }))
                }
                className="w-full accent-teal-700 cursor-pointer"
              />
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] text-slate-500 dark:text-slate-400">
                  Ajuste directement le nombre de paris retenus par journée PMU.
                </span>
                <div className="flex items-center gap-1.5 shrink-0">
                  {(
                    [
                      [25, 'Strict'],
                      [65, 'Équilibré'],
                      [88, 'Optimal'],
                      [100, 'Max'],
                    ] as const
                  ).map(([val, lbl]) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => updateConfig((p) => ({ ...p, recommendationOpenness: val }))}
                      className={`px-2 py-0.5 text-[11px] font-medium rounded border cursor-pointer transition-colors ${
                        (config.recommendationOpenness ?? 88) === val
                          ? 'bg-teal-700 text-white border-teal-700'
                          : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800'
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Global EV Filter (-50% to +50%) */}
            <div className="p-3.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 space-y-2.5">
              {(() => {
                const evWinPct = Number((config.minEvWin * 100).toFixed(1));
                const evPlacePct = Number((config.minEvPlace * 100).toFixed(1));
                const evExoPct = Number((config.minEvExotic * 100).toFixed(1));
                const evBarPct = Math.round(config.minEvWin * 100);
                const hasDistinctEv =
                  Math.abs(evWinPct - evPlacePct) >= 0.1 || Math.abs(evWinPct - evExoPct) >= 0.1;
                const fmtSigned = (v: number) => `${v > 0 ? '+' : ''}${v}`;
                const applyGlobalEvPct = (pct: number) => {
                  const clamped = Math.max(-50, Math.min(50, pct));
                  const ratio = Number((clamped / 100).toFixed(4));
                  updateConfig((p) => ({
                    ...p,
                    minEvWin: ratio,
                    minEvPlace: ratio,
                    minEvExotic: ratio,
                  }));
                };
                return (
                  <>
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-semibold text-slate-800 dark:text-slate-200">
                        Filtre niveau d’EV minimum (-50 % à +50 %)
                      </span>
                      <span
                        className={`font-mono-num font-semibold ${
                          evBarPct < 0
                            ? 'text-amber-700 dark:text-amber-400'
                            : evBarPct <= 3
                              ? 'text-teal-800 dark:text-teal-300'
                              : 'text-emerald-700 dark:text-emerald-400'
                        }`}
                      >
                        {hasDistinctEv ? (
                          <>
                            Mixte (G {fmtSigned(evWinPct)}% · P {fmtSigned(evPlacePct)}% · Exo {fmtSigned(evExoPct)}%)
                          </>
                        ) : (
                          <>
                            {evBarPct > 0 ? `+${evBarPct}` : evBarPct} % ·{' '}
                            {evBarPct < 0
                              ? 'Exploration (EV négative · mise min PMU)'
                              : evBarPct === 0
                                ? 'Équilibre (EV ≥ 0 %)'
                                : evBarPct <= 3
                                  ? 'Value standard'
                                  : 'Sélectif (Haute EV)'}
                          </>
                        )}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={-50}
                      max={50}
                      step={1}
                      value={Math.max(-50, Math.min(50, evBarPct))}
                      onChange={(e) => applyGlobalEvPct(Number(e.target.value))}
                      className="w-full accent-teal-700 cursor-pointer"
                    />
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-[11px] text-slate-500 dark:text-slate-400">
                        Sous 0 %, les paris qualifiés sont affichés à la mise minimale PMU.
                      </span>
                      <div className="flex flex-wrap items-center gap-1 shrink-0">
                        {(
                          [
                            [-20, '-20%'],
                            [-5, '-5%'],
                            [0, '0%'],
                            [1, '+1%'],
                            [5, '+5%'],
                            [10, '+10%'],
                          ] as const
                        ).map(([val, lbl]) => (
                          <button
                            key={val}
                            type="button"
                            onClick={() => applyGlobalEvPct(val)}
                            className={`px-2 py-0.5 text-[11px] font-medium rounded border cursor-pointer transition-colors whitespace-nowrap ${
                              evBarPct === val &&
                              Math.round(config.minEvPlace * 100) === val
                                ? 'bg-teal-700 text-white border-teal-700'
                                : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800'
                            }`}
                          >
                            {lbl}
                          </button>
                        ))}
                      </div>
                    </div>
                  </>
                );
              })()}
            </div>

            {/* Separate EV fine-tuning */}
            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                  EV min Gagnant (%)
                </label>
                <input
                  type="number"
                  min={-50}
                  max={50}
                  step={0.5}
                  value={Number((config.minEvWin * 100).toFixed(1))}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v)) updateConfig((p) => ({ ...p, minEvWin: Math.max(-0.5, Math.min(0.5, v / 100)) }));
                  }}
                  className="w-full px-3 py-1.5 text-sm font-mono-num bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-md"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                  EV min Placé (%)
                </label>
                <input
                  type="number"
                  min={-50}
                  max={50}
                  step={0.5}
                  value={Number((config.minEvPlace * 100).toFixed(1))}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v)) updateConfig((p) => ({ ...p, minEvPlace: Math.max(-0.5, Math.min(0.5, v / 100)) }));
                  }}
                  className="w-full px-3 py-1.5 text-sm font-mono-num bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-md"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                  EV min Exotiques (%)
                </label>
                <input
                  type="number"
                  min={-50}
                  max={50}
                  step={0.5}
                  value={Number((config.minEvExotic * 100).toFixed(1))}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v)) updateConfig((p) => ({ ...p, minEvExotic: Math.max(-0.5, Math.min(0.5, v / 100)) }));
                  }}
                  className="w-full px-3 py-1.5 text-sm font-mono-num bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-md"
                />
              </div>
            </div>

            {/* Min Bet Win Prob (0-100%) */}
            <div className="p-3.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 space-y-2.5">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-slate-800 dark:text-slate-200">
                  Probabilité minimale du pari (0 % à 100 %)
                </span>
                <span className="font-mono-num font-semibold text-teal-800 dark:text-teal-300">
                  {Math.round((config.minBetWinProb ?? 0) * 100)} % ·{' '}
                  {(config.minBetWinProb ?? 0) <= 0.001
                    ? 'Filtre off'
                    : (config.minBetWinProb ?? 0) <= 0.25
                      ? 'Équilibré'
                      : 'Haute réussite'}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={config.minBetWinProb ?? 0}
                onChange={(e) =>
                  updateConfig((p) => ({
                    ...p,
                    minBetWinProb: Number(Number(e.target.value).toFixed(2)),
                  }))
                }
                className="w-full accent-teal-700 cursor-pointer"
              />
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] text-slate-500 dark:text-slate-400">
                  Filtre les tickets unitaires selon leur probabilité modèle (Simple, Couplé, 2sur4, Trio, Multi…).
                </span>
                <div className="flex items-center gap-1 shrink-0">
                  {(
                    [
                      [0, '0%'],
                      [0.15, '15%'],
                      [0.25, '25%'],
                      [0.5, '50%'],
                      [0.75, '75%'],
                    ] as const
                  ).map(([val, lbl]) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => updateConfig((p) => ({ ...p, minBetWinProb: val }))}
                      className={`px-2 py-0.5 text-[11px] font-medium rounded border cursor-pointer transition-colors whitespace-nowrap ${
                        Math.abs((config.minBetWinProb ?? 0) - val) < 0.005
                          ? 'bg-teal-700 text-white border-teal-700'
                          : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800'
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Min Scenario Hit Prob (0-100%) */}
            <div className="p-3.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 space-y-2.5">
              {(() => {
                const scenProbPct = Math.round((config.minScenarioHitProb ?? 0.4) * 100);
                const applyScenarioProbPct = (pct: number) => {
                  const clamped = Math.max(0, Math.min(100, pct));
                  updateConfig((p) => ({
                    ...p,
                    minScenarioHitProb: Number((clamped / 100).toFixed(2)),
                  }));
                };
                return (
                  <>
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="font-semibold text-slate-800 dark:text-slate-200">
                        Filtre probabilité du scénario (0 % à +100 %)
                      </span>
                      <span className="font-mono-num font-semibold text-teal-800 dark:text-teal-300">
                        {scenProbPct} % ·{' '}
                        {scenProbPct === 0
                          ? 'Tous les scénarios'
                          : scenProbPct <= 35
                            ? 'Ouvert'
                            : scenProbPct <= 60
                              ? 'Équilibré'
                              : 'Haute probabilité'}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={1}
                      value={Math.max(0, Math.min(100, scenProbPct))}
                      onChange={(e) => applyScenarioProbPct(Number(e.target.value))}
                      className="w-full accent-teal-700 cursor-pointer"
                    />
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-[11px] text-slate-500 dark:text-slate-400">
                        Filtre les <strong>Scénarios Multi-Paris &amp; Plan du Jour</strong> selon P(≥1 gain).
                      </span>
                      <div className="flex flex-wrap items-center gap-1 shrink-0">
                        {(
                          [
                            [0, '0%'],
                            [20, '20%'],
                            [40, '40%'],
                            [60, '60%'],
                            [80, '80%'],
                          ] as const
                        ).map(([val, lbl]) => (
                          <button
                            key={val}
                            type="button"
                            onClick={() => applyScenarioProbPct(val)}
                            className={`px-2 py-0.5 text-[11px] font-medium rounded border cursor-pointer transition-colors whitespace-nowrap ${
                              scenProbPct === val
                                ? 'bg-teal-700 text-white border-teal-700'
                                : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800'
                            }`}
                          >
                            {lbl}
                          </button>
                        ))}
                      </div>
                    </div>
                  </>
                );
              })()}
            </div>

            {/* Active PMU Formats (all 9 formats kept!) */}
            <div className="pt-2 border-t border-slate-100 dark:border-slate-800">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  Types de jeu PMU actifs ({config.enabledFormats.length}/{ALL_FORMATS.length})
                </span>
                <button
                  type="button"
                  onClick={() => updateConfig((p) => ({ ...p, enabledFormats: [...ALL_FORMATS] }))}
                  className="text-[11px] font-medium text-teal-700 dark:text-teal-400 hover:underline cursor-pointer"
                >
                  Tout activer
                </button>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {ALL_FORMATS.map((fmt) => {
                  const active = config.enabledFormats.includes(fmt);
                  return (
                    <button
                      key={fmt}
                      type="button"
                      onClick={() => toggleFormat(fmt)}
                      className={`px-2.5 py-1.5 text-xs font-medium rounded border text-left transition-colors cursor-pointer ${
                        active
                          ? 'bg-teal-50 dark:bg-teal-950/60 text-teal-900 dark:text-teal-200 border-teal-400 dark:border-teal-700'
                          : 'bg-white dark:bg-slate-900 text-slate-500 dark:text-slate-400 border-slate-200 dark:border-slate-800'
                      }`}
                    >
                      {FORMAT_LABELS[fmt]}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </section>

        {/* Column 2: Bankroll, Stake Sizing, Pool & Risk */}
        <section className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 p-6 space-y-5">
          <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
            Capital, ajustement des mises &amp; masse PMU
          </h2>

          <div className="space-y-4">
            {/* Bankroll */}
            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1">
                Bankroll de référence (€)
              </label>
              <input
                type="number"
                min={50}
                max={50000}
                step={50}
                value={config.bankroll}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  if (Number.isFinite(v)) updateConfig((p) => ({ ...p, bankroll: Math.max(50, Math.min(50000, v)) }));
                }}
                className="w-full px-3 py-1.5 text-sm font-mono-num bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 rounded-md"
              />
              <div className="flex flex-wrap items-center gap-1.5 mt-1.5">
                {([100, 200, 500, 1000] as const).map((bk) => (
                  <button
                    key={bk}
                    type="button"
                    onClick={() => updateConfig((p) => ({ ...p, bankroll: bk }))}
                    className={`px-2 py-0.5 text-[11px] font-mono-num rounded border cursor-pointer transition-colors ${
                      Math.abs(config.bankroll - bk) < 1
                        ? 'bg-teal-700 text-white border-teal-700'
                        : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800'
                    }`}
                  >
                    {bk} €
                  </button>
                ))}
              </div>
            </div>

            {/* Dynamic Bankroll Compounding (+40% profit lever) */}
            <div className="p-3.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="space-y-0.5">
                <div className="text-xs font-semibold text-slate-800 dark:text-slate-200">
                  Réinvestissement automatique des gains (Capitalisation)
                </div>
                <div className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
                  Recalcule les mises Kelly sur votre bankroll vivante (croissance composée en gains, frein automatique en baisse).
                </div>
              </div>
              <button
                type="button"
                disabled={running || optimizing}
                aria-pressed={config.dynamicBankrollCompounding !== false}
                onClick={() =>
                  updateConfig((p) => ({
                    ...p,
                    dynamicBankrollCompounding: !(p.dynamicBankrollCompounding !== false),
                  }))
                }
                className={`px-3.5 py-1.5 text-xs font-semibold rounded border shrink-0 cursor-pointer transition-colors disabled:opacity-50 ${
                  config.dynamicBankrollCompounding !== false
                    ? 'bg-teal-700 hover:bg-teal-800 text-white border-teal-700'
                    : 'bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700'
                }`}
              >
                {config.dynamicBankrollCompounding !== false ? 'Dynamique' : 'Bankroll fixe'}
              </button>
            </div>

            {/* Kelly Fraction */}
            <div className="p-3.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 space-y-2">
              <div className="flex justify-between text-xs">
                <span className="font-semibold text-slate-800 dark:text-slate-200">Fraction de Kelly (α)</span>
                <span className="font-mono-num font-semibold text-teal-800 dark:text-teal-300">
                  {Math.round(config.kellyFraction * 100)} % Kelly
                </span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.6}
                step={0.05}
                value={config.kellyFraction}
                onChange={(e) => updateConfig((p) => ({ ...p, kellyFraction: Number(e.target.value) }))}
                className="w-full accent-teal-700 cursor-pointer"
              />
              <div className="flex justify-between text-[10px] font-mono-num text-slate-500 dark:text-slate-400">
                <span>5 % (Prudent)</span>
                <span>25 % (Optimal)</span>
                <span>60 % (Agressif)</span>
              </div>
            </div>

            {/* Stake Scaling Multiplier */}
            <div className="p-3.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 space-y-2.5">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-slate-800 dark:text-slate-200">
                  Ajustement global des mises jouées
                </span>
                <span className="font-mono-num font-semibold text-teal-800 dark:text-teal-300">
                  {Math.round(config.stakeScalePct ?? 100)} % (×{((config.stakeScalePct ?? 100) / 100).toFixed(2)})
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={300}
                step={5}
                value={Math.max(0, Math.min(300, Math.round(config.stakeScalePct ?? 100)))}
                onChange={(e) =>
                  updateConfig((p) => ({
                    ...p,
                    stakeScalePct: Math.max(0, Math.min(300, Math.round(Number(e.target.value)))),
                  }))
                }
                className="w-full accent-teal-700 cursor-pointer"
              />
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] text-slate-500 dark:text-slate-400">
                  Multiplie toutes les sommes jouées (Kelly, Auto-paris &amp; Scénarios) de 0 % à 300 %.
                </span>
                <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                  {(
                    [
                      [50, '50%'],
                      [75, '75%'],
                      [100, '100%'],
                      [150, '150%'],
                      [200, '200%'],
                    ] as const
                  ).map(([val, lbl]) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => updateConfig((p) => ({ ...p, stakeScalePct: val }))}
                      className={`px-2 py-0.5 text-[11px] font-medium rounded border cursor-pointer transition-colors whitespace-nowrap ${
                        Math.round(config.stakeScalePct ?? 100) === val
                          ? 'bg-teal-700 text-white border-teal-700'
                          : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800'
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Pool choice: e-PMU vs PMU Offline */}
            <div className="p-3.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="space-y-0.5">
                <div className="text-xs font-semibold text-slate-800 dark:text-slate-200">
                  Masse de jeu (e-PMU / Point de vente)
                </div>
                <div className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
                  {config.includeOfflinePmu === true
                    ? 'Compare e-PMU Internet et PMU Point de vente pour retenir la meilleure cote disponible.'
                    : 'Calcule les cotes et l’EV sur e-PMU Internet (pmu.fr) en priorité.'}
                </div>
              </div>
              <button
                type="button"
                disabled={running || optimizing}
                aria-pressed={config.includeOfflinePmu === true}
                onClick={() =>
                  updateConfig((p) => ({
                    ...p,
                    includeOfflinePmu: !(p.includeOfflinePmu === true),
                  }))
                }
                className={`px-3.5 py-1.5 text-xs font-semibold rounded border shrink-0 cursor-pointer transition-colors disabled:opacity-50 ${
                  config.includeOfflinePmu === true
                    ? 'bg-teal-700 hover:bg-teal-800 text-white border-teal-700'
                    : 'bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700'
                }`}
              >
                {config.includeOfflinePmu === true ? 'e-PMU + Point de vente' : 'e-PMU Internet seul'}
              </button>
            </div>

            {/* Flexi 50% shortcut */}
            <label className="p-3.5 rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-800/40 flex items-center justify-between gap-3 cursor-pointer">
              <div>
                <span className="block text-xs font-semibold text-slate-800 dark:text-slate-200">
                  Flexi 50 % automatique sur combinés
                </span>
                <span className="block text-[11px] text-slate-500 dark:text-slate-400">
                  Divise le coût des tickets multi-chevaux (Couplé, Trio, Multi, Pick5, Quinté+)
                </span>
              </div>
              <input
                type="checkbox"
                checked={config.preferFlexi !== false}
                onChange={(e) => updateConfig((p) => ({ ...p, preferFlexi: e.target.checked }))}
                className="w-4 h-4 rounded border-slate-300 text-teal-700 focus:ring-teal-600 shrink-0"
              />
            </label>
          </div>
        </section>
      </div>

      {/* Section: Limites de mise automatique */}
      <section className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-100 dark:border-slate-800 pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Limites de mise
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Garde-fous stricts appliqués aux validations automatiques (selon le délai « Dernier pari avant départ » du simulateur) sur le portefeuille de simulation (actuellement {fmtEur(simWalletBankroll)}).
            </p>
          </div>
          {(config.autoLossLimitPct ?? 0) > 0 && simLossLocked && (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-semibold text-rose-700 dark:text-rose-400 whitespace-nowrap">
                Seuil atteint ({fmtEur(simLossCurrent)} perdu · mises auto bloquées)
              </span>
              <button
                type="button"
                disabled={resettingLossLimit}
                onClick={() => void handleResetLossLimitFromLab()}
                className="px-2.5 py-1 text-[11px] font-semibold text-white bg-rose-600 hover:bg-rose-700 disabled:opacity-60 rounded border border-rose-700 cursor-pointer whitespace-nowrap"
              >
                {resettingLossLimit ? 'Reset...' : 'Reset seuil perte'}
              </button>
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Mise max quotidienne (€) */}
          <div className="p-3.5 rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50/80 dark:bg-slate-800/40 space-y-2.5">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-slate-800 dark:text-slate-200">
                Mise max quotidienne
              </span>
              <span className="font-mono-num font-bold text-slate-900 dark:text-slate-100">
                {(config.maxDailyAutoStakeEur ?? 0) <= 0
                  ? 'Illimitée (0 €)'
                  : `${Math.round(config.maxDailyAutoStakeEur ?? 0)} € / jour`}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={200}
              step={5}
              value={Math.min(200, Math.max(0, Math.round(config.maxDailyAutoStakeEur ?? 0)))}
              onChange={(e) =>
                updateConfig((p) => ({
                  ...p,
                  maxDailyAutoStakeEur: Math.max(0, Math.round(Number(e.target.value))),
                }))
              }
              className="w-full accent-teal-700 cursor-pointer"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] text-slate-500 dark:text-slate-400">
                Plafond journalier en € empêchant les mises automatiques de dépasser ce montant cumulé sur la journée.
              </span>
              <div className="flex items-center gap-1.5 shrink-0">
                {(
                  [
                    [0, 'Illimitée'],
                    [20, '20 €'],
                    [40, '40 €'],
                    [60, '60 €'],
                    [100, '100 €'],
                  ] as const
                ).map(([val, lbl]) => (
                  <button
                    key={val}
                    type="button"
                    onClick={() => updateConfig((p) => ({ ...p, maxDailyAutoStakeEur: val }))}
                    className={`px-2 py-0.5 text-[11px] font-medium rounded border cursor-pointer transition-colors whitespace-nowrap ${
                      Math.abs((config.maxDailyAutoStakeEur ?? 0) - val) < 0.5
                        ? 'bg-teal-700 text-white border-teal-700'
                        : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Limite perte (% portefeuille actuel de simulation) */}
          <div className="p-3.5 rounded-md border border-slate-200 dark:border-slate-700 bg-slate-50/80 dark:bg-slate-800/40 space-y-2.5">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-slate-800 dark:text-slate-200">
                Limite perte (% portefeuille simulation)
              </span>
              <span className="font-mono-num font-bold text-slate-900 dark:text-slate-100">
                {(config.autoLossLimitPct ?? 0) <= 0
                  ? 'Désactivée (0 %)'
                  : `${Math.round((config.autoLossLimitPct ?? 0) * 100)} % (-${fmtEur(simLossBaseline * (config.autoLossLimitPct ?? 0))})`}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={0.6}
              step={0.01}
              value={Math.min(0.6, Math.max(0, Number((config.autoLossLimitPct ?? 0).toFixed(2))))}
              onChange={(e) =>
                updateConfig((p) => ({
                  ...p,
                  autoLossLimitPct: Number(Number(e.target.value).toFixed(2)),
                }))
              }
              className="w-full accent-teal-700 cursor-pointer"
            />
            {(config.autoLossLimitPct ?? 0) > 0 && (
              <div className="text-[11px] font-mono-num text-slate-600 dark:text-slate-300 flex flex-wrap items-center justify-between gap-2">
                <span>
                  Base : {fmtEur(simLossBaseline)} · Plancher blocage :{' '}
                  {fmtEur(
                    simLossTriggerFloor ??
                      Math.max(0, simLossBaseline - simLossBaseline * (config.autoLossLimitPct ?? 0)),
                  )}
                </span>
                <span
                  className={
                    simLossLocked
                      ? 'font-semibold text-rose-700 dark:text-rose-400'
                      : 'text-slate-600 dark:text-slate-400'
                  }
                >
                  Perte actuelle : {fmtEur(simLossCurrent)}
                  {simLossLocked ? ' (bloqué)' : ''}
                </span>
              </div>
            )}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] text-slate-500 dark:text-slate-400">
                Si les pertes réelles atteignent ce % du portefeuille de référence, toute mise auto est bloquée jusqu’au clic sur « Reset seuil perte ».
              </span>
              <div className="flex items-center gap-1.5 shrink-0">
                {(
                  [
                    [0, 'Off'],
                    [0.1, '10 %'],
                    [0.15, '15 %'],
                    [0.2, '20 %'],
                    [0.3, '30 %'],
                  ] as const
                ).map(([val, lbl]) => (
                  <button
                    key={val}
                    type="button"
                    onClick={() => updateConfig((p) => ({ ...p, autoLossLimitPct: val }))}
                    className={`px-2 py-0.5 text-[11px] font-medium rounded border cursor-pointer transition-colors whitespace-nowrap ${
                      Math.abs((config.autoLossLimitPct ?? 0) - val) < 0.005
                        ? 'bg-teal-700 text-white border-teal-700'
                        : 'bg-white dark:bg-slate-900 text-slate-600 dark:text-slate-300 border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Section 3: Multi-Paris, Dutching & Gestion de Risque Quotidien (Réduit par défaut) */}
      <section className="border border-slate-200 dark:border-slate-800 rounded-lg bg-white dark:bg-slate-900 overflow-hidden">
        <button
          type="button"
          onClick={() => setMultiBetExpanded((prev) => !prev)}
          aria-expanded={multiBetExpanded}
          className="w-full p-6 text-left flex flex-col sm:flex-row sm:items-center justify-between gap-3 hover:bg-slate-50/70 dark:hover:bg-slate-800/40 transition-colors cursor-pointer"
        >
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Optimisation Multi-Paris, Dutching &amp; Risque Quotidien
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Paramètre directement l’optimiseur de scénarios quotidiens (Dutching Multi-Bases, Bouclier Placé, Champ
              Réduit Flexi, Kelly Multi-Issues et Stop-Loss journalier).
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-md whitespace-nowrap shrink-0 self-start sm:self-center">
            {multiBetExpanded ? (
              <>
                Réduire <ChevronUp className="w-3.5 h-3.5" />
              </>
            ) : (
              <>
                Déployer <ChevronDown className="w-3.5 h-3.5" />
              </>
            )}
          </span>
        </button>

        {multiBetExpanded && (
          <div className="px-6 pb-6 pt-5 border-t border-slate-100 dark:border-slate-800">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-2">
                Profil de construction des scénarios
              </label>
              <div className="grid grid-cols-3 gap-2">
                {(
                  [
                    ['CONSERVATIVE', 'Prudent (Régularité)'],
                    ['BALANCED', 'Équilibré (Pro)'],
                    ['AGGRESSIVE', 'Dynamique (Rapports)'],
                  ] as Array<[MultiBetRiskProfile, string]>
                ).map(([mode, lbl]) => (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => updateConfig((p) => ({ ...p, multiBetMode: mode }))}
                    className={`px-3 py-2 text-xs font-medium rounded-md border transition-colors cursor-pointer ${
                      (config.multiBetMode ?? 'BALANCED') === mode
                        ? 'bg-teal-700 text-white border-teal-700'
                        : 'bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                  Chevaux max en Dutching
                </label>
                <div className="grid grid-cols-2 gap-2">
                  {([2, 3] as const).map((cnt) => (
                    <button
                      key={cnt}
                      type="button"
                      onClick={() => updateConfig((p) => ({ ...p, dutchingMaxRunners: cnt }))}
                      className={`py-1.5 text-xs font-mono-num font-medium rounded border cursor-pointer ${
                        (config.dutchingMaxRunners ?? 3) === cnt
                          ? 'bg-teal-700 text-white border-teal-700'
                          : 'bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700'
                      }`}
                    >
                      {cnt} chevaux
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1.5">
                  Associés Champ Réduit (X)
                </label>
                <div className="grid grid-cols-3 gap-1.5">
                  {([2, 3, 4] as const).map((cnt) => (
                    <button
                      key={cnt}
                      type="button"
                      onClick={() => updateConfig((p) => ({ ...p, champReduitMaxAssoc: cnt }))}
                      className={`py-1.5 text-xs font-mono-num font-medium rounded border cursor-pointer ${
                        (config.champReduitMaxAssoc ?? 3) === cnt
                          ? 'bg-teal-700 text-white border-teal-700'
                          : 'bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700'
                      }`}
                    >
                      +{cnt}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <label className="flex items-center justify-between gap-3 pt-2 border-t border-slate-100 dark:border-slate-800 cursor-pointer">
              <div>
                <span className="block text-xs font-medium text-slate-800 dark:text-slate-200">
                  Flexi 50 % automatique sur combinés multi-chevaux
                </span>
                <span className="block text-[11px] text-slate-500 dark:text-slate-400">
                  Divise le coût du Champ Réduit (Couplé, Trio, Multi) tout en couvrant plus d’associés
                </span>
              </div>
              <input
                type="checkbox"
                checked={config.preferFlexi !== false}
                onChange={(e) => updateConfig((p) => ({ ...p, preferFlexi: e.target.checked }))}
                className="w-4 h-4 rounded border-slate-300 text-teal-700 focus:ring-teal-600"
              />
            </label>
          </div>

          <div className="space-y-4">
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="font-medium text-slate-700 dark:text-slate-300">
                  Probabilité minimale de gain par scénario
                </span>
                <span className="font-mono-num text-slate-900 dark:text-slate-100">
                  {Math.round((config.minScenarioHitProb ?? 0.48) * 100)} %
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={config.minScenarioHitProb ?? 0.4}
                onChange={(e) => updateConfig((p) => ({ ...p, minScenarioHitProb: Number(Number(e.target.value).toFixed(2)) }))}
                className="w-full accent-teal-700"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="font-medium text-slate-700 dark:text-slate-300">
                  Enveloppe quotidienne maximale (% Bankroll / jour)
                </span>
                <span className="font-mono-num text-slate-900 dark:text-slate-100">
                  {Math.round((config.dailyBudgetPct ?? 0.16) * 100)} % BK ({fmtEur(config.bankroll * (config.dailyBudgetPct ?? 0.16))})
                </span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.35}
                step={0.01}
                value={config.dailyBudgetPct ?? 0.16}
                onChange={(e) => updateConfig((p) => ({ ...p, dailyBudgetPct: Number(e.target.value) }))}
                className="w-full accent-teal-700"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="font-medium text-slate-700 dark:text-slate-300">
                  Stop-Loss quotidien (% Bankroll / jour)
                </span>
                <span className="font-mono-num text-slate-900 dark:text-slate-100">
                  {Math.round((config.dailyStopLossPct ?? 0.1) * 100)} % BK (-{fmtEur(config.bankroll * (config.dailyStopLossPct ?? 0.1))})
                </span>
              </div>
              <input
                type="range"
                min={0.03}
                max={0.25}
                step={0.01}
                value={config.dailyStopLossPct ?? 0.1}
                onChange={(e) => updateConfig((p) => ({ ...p, dailyStopLossPct: Number(e.target.value) }))}
                className="w-full accent-teal-700"
              />
            </div>
          </div>
            </div>
          </div>
        )}
      </section>

      <PreStartTruthArchiveCard onNotify={onNotify} />
    </div>
  );
}
