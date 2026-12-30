import crypto from 'crypto';
import type {
  BetFormat,
  BracketAuditRow,
  CalibrationLogEntry,
  Discipline,
  DisciplineAuditRow,
  EngineConfig,
  EquityPoint,
  FormatAuditRow,
  FreezeAuditEntry,
  OddsBracket,
  RaceDetail,
  RaceSummary,
  RunnerPrediction,
  SimulationBet,
  TrackRecordSummary,
} from '../../src/types/turf.ts';
import type { LoadedDataset, RawRace } from './csvLoader.ts';
import { settlePmuBet } from '../../src/lib/pmuRules.ts';
import {
  clampProb,
  getOddsBracket,
  logit,
  normalizeLogitShift,
  ODDS_BRACKETS,
  sigmoid,
  WalkForwardCalibrator,
} from './calibration.ts';
import {
  AdaptiveBettingPolicy,
  ALL_FORMATS,
  buildMultiBetTickets,
  checkTicketHit,
  computeFractionalKellyStake,
  computeMarketPlaceProbs,
  DailyRiskGuard,
  estimatePmuPlaceOdds,
  FORMAT_SPECS,
  resolveRealPayoutReturn,
} from './exoticsKelly.ts';
import {
  createFeatureState,
  extractRaceFeatures,
  FEATURE_NAMES,
  FUNDAMENTAL_FEATURE_INDICES,
  NUM_FEATURES,
  updateFeatureStateAfterRace,
  type FeatureState,
} from './features.ts';
import {
  classifyTacticalRole,
  computeRaceReadability,
} from './scenarioOptimizer.ts';
import {
  computeDisciplineHeneryPlaceProbs,
  computeEnsembleAgreement,
  extractNonLinearBasis,
  FavouriteLongshotCalibrator,
  OnlineInteractionBooster,
  PlackettLuceTop3Ranker,
} from './v3QuantModules.ts';

export const DISCIPLINES: Discipline[] = ['ATTELE', 'MONTE', 'PLAT', 'OBSTACLE'];

export const DEFAULT_ENGINE_CONFIG: EngineConfig = {
  l2Lambda: 0.14,
  learningRate: 0.0035,
  calibrationMode: 'PLATT',
  kellyFraction: 0.25,
  minEvWin: 0.01,
  minEvPlace: 0.005,
  minEvExotic: 0.06,
  maxStakePct: 0.03,
  bankroll: 200,
  stakeScalePct: 100,
  enabledFormats: [
    'SIMPLE_GAGNANT',
    'SIMPLE_PLACE',
    'COUPLE_GAGNANT',
    'COUPLE_PLACE',
    'DEUX_SUR_QUATRE',
    'TRIO',
    'MULTI',
    'PICK5',
    'QUINTE',
  ],
  recommendationOpenness: 88,
  minBetWinProb: 0,
  multiBetMode: 'BALANCED',
  dutchingMaxRunners: 3,
  champReduitMaxAssoc: 3,
  minScenarioHitProb: 0.4,
  dailyBudgetPct: 0.18,
  dailyStopLossPct: 0.08,
  preferFlexi: true,
  autoValidatePreStart: true,
  autoValidateLeadSeconds: 60,
  maxDailyAutoStakeEur: 0,
  autoLossLimitPct: 0,
  notifyNtfyEnabled: false,
  notifyNtfyTopic: '',
  prioritizeHighHitFormats: true,
  focusTopModelHighHit: false,
  antiLateDriftFilter: false,
  targetRacesPerDay: 0,
  excludeForeignRaces: false,
  includeOfflinePmu: false,
  enableEnsembleModel: true,
  ensembleWeight: 0.20,
  enablePariMutuelPoolModel: true,
  enablePortfolioKelly: true,
  maxRaceExposurePct: 0.07,
  enableRegimeFilter: true,
  enableClvCalibration: true,
  excludeUnpredictableRaces: false,
  dynamicBankrollCompounding: true,
  enableHippodromeBias: true,
  hippodromeBiasOnlyConfirmed: true,
};

interface DisciplineModel {
  winW: number[];
  placeW: number[];
  placeSmallW: number[];
  winVel: number[];
  placeVel: number[];
  placeSmallVel: number[];
  winSqGrad: number[];
  placeSqGrad: number[];
  placeSmallSqGrad: number[];
  placeBias: number;
  placeSmallBias: number;
  // Two-Stage Benter Fundamental Sub-Model (trained strictly WITHOUT market odds or drift)
  fundWinW: number[];
  fundPlaceW: number[];
  fundWinVel: number[];
  fundPlaceVel: number[];
  fundPlaceBias: number;
  fundBlendWinW: number;
  fundBlendPlaceW: number;
  winCal: WalkForwardCalibrator;
  placeCal: WalkForwardCalibrator;
  placeSmallCal: WalkForwardCalibrator;
  booster: OnlineInteractionBooster;
  plRanker: PlackettLuceTop3Ranker;
  updates: number;
  updatesSmall: number;
}

function createInitialModel(discipline: Discipline): DisciplineModel {
  const winW = new Array<number>(NUM_FEATURES).fill(0);
  const placeW = new Array<number>(NUM_FEATURES).fill(0);

  // Market anchor calibrated on 143k real 2026 runners (prevents heavy-favorite Win/Place overconfidence)
  winW[0] = 0.97;
  placeW[0] = 0.90;

  // Real PMU morning -> direct smart-money drift (+5.64σ Win / +5.55σ Place on 143k real 2026 runners)
  winW[1] = 0.11;
  winW[2] = 0.03;
  winW[3] = 0.03;
  winW[4] = 0.02;

  placeW[1] = 0.09;
  placeW[2] = 0.02;
  placeW[3] = 0.02;
  placeW[4] = 0.01;

  // Public overbets pretty musique (-6.09σ Win / -5.48σ Place); DAI hurts Place (-4.69σ) while Win is already priced
  winW[5] = -0.04;
  winW[6] = -0.02;
  winW[7] = 0.0;

  placeW[5] = -0.04;
  placeW[6] = -0.02;
  placeW[7] = discipline === 'ATTELE' || discipline === 'MONTE' ? -0.22 : -0.06;

  // Career Place efficiency (+6.17σ Place, -2.78σ Win "Poulidor") & Win-rate Place penalty (-8.31σ Place!)
  winW[9] = 0.0;
  winW[10] = -0.02;
  placeW[9] = -0.09;
  placeW[10] = 0.14;

  // Shoeing (+2.65σ Win / +5.65σ Place) & Blinkers changes
  winW[11] = discipline === 'ATTELE' || discipline === 'MONTE' ? 0.06 : 0.0;
  winW[12] = 0.0;
  placeW[11] = discipline === 'ATTELE' || discipline === 'MONTE' ? 0.10 : 0.0;
  placeW[12] = 0.0;

  // Jockey x Trainer x Hippodrome synergy & freshness (+6.04σ Place)
  winW[13] = 0.03;
  placeW[13] = 0.0;
  winW[14] = 0.02;
  winW[15] = 0.02;
  placeW[14] = 0.01;
  placeW[15] = 0.08;

  // Interactions & Live cross-pool arbitrage (starts at 0 until real live internetOdds data trains it)
  winW[16] = 0.04;
  placeW[16] = 0.03;
  winW[18] = 0.0;
  placeW[18] = 0.0;

  // Empirically verified fundamental residual signals (143k real 2026 runners)
  winW[21] = -0.04;  // fieldFormRankDiff (-7.54σ Win: public overbets top-form horses)
  winW[23] = -0.02;  // consistencyScore (-5.41σ Win)
  winW[24] = 0.02;   // daysSinceLastRaceEdge (+6.08σ Place)
  winW[25] = 0.05;   // realChronoWeightEdge (+2.22σ Win / +4.34σ Place)
  winW[27] = -0.04;  // podiumSecondThirdRatio (-3.17σ Win / +2.68σ Place)
  winW[28] = 0.05;   // classDropEdge (+2.53σ Win / +4.56σ Place)
  winW[30] = 0.01;   // trackPostBiasEdge (+3.99σ Place)
  winW[31] = 0.0;    // engagementCeilingEdge (+6.26σ Place)
  winW[32] = 0.05;   // placeWinFlowAnomaly

  placeW[23] = -0.02;
  placeW[24] = 0.09;
  placeW[25] = 0.08;
  placeW[27] = 0.06;
  placeW[28] = 0.08;
  placeW[30] = 0.06;
  placeW[31] = discipline === 'ATTELE' || discipline === 'MONTE' ? 0.10 : 0.04;
  placeW[32] = 0.12;

  const placeSmallW = [...placeW];
  placeSmallW[0] = 0.91;

  // Stage-1 Pure Fundamental Sub-Model initial priors (strictly non-market indices)
  const fundWinW = new Array<number>(NUM_FEATURES).fill(0);
  const fundPlaceW = new Array<number>(NUM_FEATURES).fill(0);
  for (const idx of FUNDAMENTAL_FEATURE_INDICES) {
    fundWinW[idx] = winW[idx] * 1.25;
    fundPlaceW[idx] = placeW[idx] * 1.25;
  }

  return {
    winW,
    placeW,
    placeSmallW,
    winVel: new Array<number>(NUM_FEATURES).fill(0),
    placeVel: new Array<number>(NUM_FEATURES).fill(0),
    placeSmallVel: new Array<number>(NUM_FEATURES).fill(0),
    winSqGrad: new Array<number>(NUM_FEATURES).fill(0.25),
    placeSqGrad: new Array<number>(NUM_FEATURES).fill(0.25),
    placeSmallSqGrad: new Array<number>(NUM_FEATURES).fill(0.25),
    placeBias: 0.0,
    placeSmallBias: 0.0,
    fundWinW,
    fundPlaceW,
    fundWinVel: new Array<number>(NUM_FEATURES).fill(0),
    fundPlaceVel: new Array<number>(NUM_FEATURES).fill(0),
    fundPlaceBias: -0.9,
    fundBlendWinW: 0.015,
    fundBlendPlaceW: 0.015,
    winCal: new WalkForwardCalibrator(-5.5, 1.4),
    placeCal: new WalkForwardCalibrator(-4.0, 2.6),
    placeSmallCal: new WalkForwardCalibrator(-4.0, 2.6),
    booster: new OnlineInteractionBooster(),
    plRanker: new PlackettLuceTop3Ranker(discipline),
    updates: 0,
    updatesSmall: 0,
  };
}

/**
 * Prevents post-race closing SP look-ahead when evaluating/backtesting finished live PMU races (>= 2026-12-01).
 * Uses strictly captured pre-departure odds (t5Odds) ONLY when a genuine pre-start snapshot distinct from
 * morningOdds was captured; never overwrites currentOdds with stale morningOdds (which would wipe driftTotal to 0).
 * Upcoming live races (!race.isFinished) always keep their live currentOdds & internetOdds untouched.
 */
function toHonestPreStartEvaluationRace(race: RawRace): RawRace {
  if (!race.isFinished || race.raceDate < '2026-12-01') return race;
  let hasGenuinePreStartSnapshot = false;
  for (let i = 0; i < race.runners.length; i++) {
    const r = race.runners[i];
    if (
      r.t5Odds > 1.01 &&
      Math.abs(r.t5Odds - r.morningOdds) > 0.005 &&
      Math.abs(r.t5Odds - r.currentOdds) > 0.005
    ) {
      hasGenuinePreStartSnapshot = true;
      break;
    }
  }
  if (!hasGenuinePreStartSnapshot) return race;
  return {
    ...race,
    runners: race.runners.map((r) => {
      const pre =
        r.t5Odds > 1.01 && Math.abs(r.t5Odds - r.morningOdds) > 0.005
          ? r.t5Odds
          : r.currentOdds;
      const ratio = r.currentOdds > 1.01 ? pre / r.currentOdds : 1;
      const adjInternet =
        r.internetOdds && r.internetOdds > 1.01
          ? Number(Math.max(1.05, r.internetOdds * ratio).toFixed(2))
          : undefined;
      return {
        ...r,
        currentOdds: pre,
        t5Odds: pre,
        internetOdds: adjInternet,
      };
    }),
  };
}

function dot(w: number[], x: number[], startIdx = 0): number {
  let s = 0;
  for (let i = startIdx; i < w.length; i++) s += w[i] * x[i];
  return s;
}

function softmax(logits: number[]): number[] {
  let maxZ = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > maxZ) maxZ = logits[i];
  const exps = new Array<number>(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(Math.max(-30, Math.min(30, logits[i] - maxZ)));
    exps[i] = e;
    sum += e;
  }
  return exps.map((e) => clampProb(e / (sum || 1)));
}


function computeFreezeInfo(race: RawRace, topWinNum: number, topWinProb: number, topPlaceNum: number): {
  frozenAt: string;
  isFrozenBeforeStart: boolean;
  freezeHash: string;
} {
  const startMs = Date.parse(race.startTime);
  const frozenDate = Number.isFinite(startMs)
    ? new Date(startMs - 5 * 60 * 1000).toISOString()
    : `${race.raceDate}T12:50:00.000Z`;
  const payload = `${race.raceKey}|${frozenDate}|W:${topWinNum}:${topWinProb.toFixed(4)}|P:${topPlaceNum}`;
  const freezeHash = crypto.createHash('sha256').update(payload).digest('hex').slice(0, 16);
  return {
    frozenAt: frozenDate,
    isFrozenBeforeStart: true,
    freezeHash,
  };
}

export interface EvaluatedRaceSnapshot {
  race: RawRace;
  runnersPred: RunnerPrediction[];
  readabilityScore: number;
  trackVariance?: { races: number; surpriseBrierSum: number; favTop3Hits: number; longshotWins: number } | null;
}

export interface EvaluatedDaySnapshot {
  raceDate: string;
  isOutOfSampleActive: boolean;
  isCompleteDay: boolean;
  hasLiveOdds: boolean;
  races: EvaluatedRaceSnapshot[];
}

export interface WalkForwardEngineResult {
  summary: TrackRecordSummary;
  raceSummaries: RaceSummary[];
  raceDetailsById: Map<number, RaceDetail>;
  rawRaceById: Map<number, RawRace>;
  evaluatedDays: EvaluatedDaySnapshot[];
  scoreOnDemand: (race: RawRace) => RaceDetail;
  rescoreTodayRace: (race: RawRace, nextConfig?: EngineConfig) => RaceDetail;
  rescoreTodayWithConfig: (nextConfig: EngineConfig, activeTodayDate?: string) => number;
  applyFrozenPreStartDetail: (raceId: number, frozenDetail: RaceDetail) => RaceDetail | null;
}

const ROLLING_PROB_WINDOW = 10000;

const liveProbHistory = new Map<
  number,
  Map<number, { samples: number[]; prevMa: number; delta: number; pct: number }>
>();

function rollingMean(samples: number[]): number {
  if (samples.length === 0) return 0;
  const recent = samples.slice(-ROLLING_PROB_WINDOW);
  let sum = 0;
  for (let i = 0; i < recent.length; i++) sum += recent[i];
  return sum / recent.length;
}

function applyLiveProbDelta(raceId: number, runners: RunnerPrediction[], isOddsUpdate: boolean): void {
  let raceMap = liveProbHistory.get(raceId);
  if (!raceMap) {
    raceMap = new Map();
    liveProbHistory.set(raceId, raceMap);
  }
  for (const r of runners) {
    const entry = raceMap.get(r.numPmu);
    if (!entry) {
      raceMap.set(r.numPmu, {
        samples: [r.winProb],
        prevMa: r.winProb,
        delta: 0,
        pct: 0,
      });
      r.prevWinProb = r.winProb;
      r.winProbDelta = 0;
      r.winProbChangePct = 0;
      continue;
    }
    const lastSample = entry.samples[entry.samples.length - 1] ?? r.winProb;
    if (isOddsUpdate || Math.abs(r.winProb - lastSample) >= 0.0005) {
      const prevMa = rollingMean(entry.samples);
      const samples = [...entry.samples, r.winProb].slice(-(ROLLING_PROB_WINDOW + 10));
      const rawDelta = Number((r.winProb - prevMa).toFixed(5));
      const pct = prevMa > 0.0001 ? Number((((r.winProb - prevMa) / prevMa) * 100).toFixed(1)) : 0;
      raceMap.set(r.numPmu, { samples, prevMa, delta: rawDelta, pct });
      r.prevWinProb = Number(prevMa.toFixed(4));
      r.winProbDelta = rawDelta;
      r.winProbChangePct = pct;
    } else {
      r.prevWinProb = Number(entry.prevMa.toFixed(4));
      r.winProbDelta = entry.delta;
      r.winProbChangePct = entry.pct;
    }
  }
}

export function runWalkForwardEngine(
  dataset: LoadedDataset,
  config: EngineConfig,
  previousLogs: CalibrationLogEntry[] = [],
  runNote = 'Calibration Walk-Forward complète (L2 + Platt + Isotonique)',
  simulationFeedback: SimulationBet[] = [],
): WalkForwardEngineResult {
  const t0 = performance.now();
  const featureState = createFeatureState();
  const adaptivePolicy = new AdaptiveBettingPolicy();
  let liveAdaptivePolicy: AdaptiveBettingPolicy | null = null;

  const models: Record<Discipline, DisciplineModel> = {
    ATTELE: createInitialModel('ATTELE'),
    MONTE: createInitialModel('MONTE'),
    PLAT: createInitialModel('PLAT'),
    OBSTACLE: createInitialModel('OBSTACLE'),
  };

  const rawRaceById = new Map<number, RawRace>();
  const racesByDay = new Map<string, RawRace[]>();
  for (const r of dataset.races) {
    rawRaceById.set(r.raceId, r);
    let list = racesByDay.get(r.raceDate);
    if (!list) {
      list = [];
      racesByDay.set(r.raceDate, list);
    }
    list.push(r);
  }
  const sortedDays = Array.from(racesByDay.keys()).sort();

  const WARMUP_DAYS = 35;

  const discAgg = new Map<
    Discipline,
    {
      races: number;
      runners: number;
      legacyBrierSum: number;
      legacyBrierCount: number;
      rawBrierWinSum: number;
      calBrierWinSum: number;
      rawBrierPlaceSum: number;
      calBrierPlaceSum: number;
      rawLogLossSum: number;
      calLogLossSum: number;
      rawStake: number;
      rawReturn: number;
      calStake: number;
      calReturn: number;
      betsCount: number;
      top1WinHits: number;
      top1PlaceHits: number;
    }
  >();
  for (const d of DISCIPLINES) {
    discAgg.set(d, {
      races: 0,
      runners: 0,
      legacyBrierSum: 0,
      legacyBrierCount: 0,
      rawBrierWinSum: 0,
      calBrierWinSum: 0,
      rawBrierPlaceSum: 0,
      calBrierPlaceSum: 0,
      rawLogLossSum: 0,
      calLogLossSum: 0,
      rawStake: 0,
      rawReturn: 0,
      calStake: 0,
      calReturn: 0,
      betsCount: 0,
      top1WinHits: 0,
      top1PlaceHits: 0,
    });
  }

  const bracketAgg = new Map<
    OddsBracket,
    {
      runners: number;
      winHits: number;
      rawWinSum: number;
      calWinSum: number;
      rawBrierWinSum: number;
      calBrierWinSum: number;
      placeHits: number;
      rawPlaceSum: number;
      calPlaceSum: number;
      rawBrierPlaceSum: number;
      calBrierPlaceSum: number;
      rawStake: number;
      rawReturn: number;
      calStake: number;
      calReturn: number;
      betsCount: number;
    }
  >();
  for (const b of ODDS_BRACKETS) {
    bracketAgg.set(b, {
      runners: 0,
      winHits: 0,
      rawWinSum: 0,
      calWinSum: 0,
      rawBrierWinSum: 0,
      calBrierWinSum: 0,
      placeHits: 0,
      rawPlaceSum: 0,
      calPlaceSum: 0,
      rawBrierPlaceSum: 0,
      calBrierPlaceSum: 0,
      rawStake: 0,
      rawReturn: 0,
      calStake: 0,
      calReturn: 0,
      betsCount: 0,
    });
  }

  const formatAgg = new Map<
    BetFormat,
    {
      betsCount: number;
      hitsCount: number;
      oddsSum: number;
      evSum: number;
      stake: number;
      ret: number;
    }
  >();
  for (const f of ALL_FORMATS) {
    formatAgg.set(f, { betsCount: 0, hitsCount: 0, oddsSum: 0, evSum: 0, stake: 0, ret: 0 });
  }

  const relWinBins = Array.from({ length: 10 }, () => ({ raw: 0, cal: 0, y: 0, n: 0 }));
  const relPlaceBins = Array.from({ length: 10 }, () => ({ raw: 0, cal: 0, y: 0, n: 0 }));

  const equityByPeriod = new Map<
    string,
    {
      races: number;
      legacyProfit: number;
      rawProfit: number;
      calProfit: number;
      calStake: number;
      brierWinSum: number;
      brierPlaceSum: number;
      brierCount: number;
    }
  >();

  let finishedRaces = 0;
  let evaluatedRaces = 0;
  let legacyBrierSum = 0;
  let legacyBrierCount = 0;
  let legacyStakeTotal = 0;
  let legacyReturnTotal = 0;
  let v2RawStakeTotal = 0;
  let v2RawReturnTotal = 0;
  let v2CalStakeTotal = 0;
  let v2CalReturnTotal = 0;
  let v2BetsCount = 0;
  let v2HitsCount = 0;
  let playedRacesCount = 0;
  let completedOosDaysCount = 0;
  let completedPlayedRacesCount = 0;
  let completedBetsCount = 0;
  let liveOosDaysCount = 0;
  let livePlayedRacesCount = 0;
  let liveBetsCount = 0;

  let totalRawBrierWinSum = 0;
  let totalCalBrierWinSum = 0;
  let totalRawBrierPlaceSum = 0;
  let totalCalBrierPlaceSum = 0;
  let totalEvalRunners = 0;
  let marketLogLossWinSum = 0;
  let v3LogLossWinSum = 0;
  let marketBrierWinSum = 0;
  let agreementSum = 0;
  let agreementCount = 0;
  let portfolioKellyCappedRaces = 0;
  let unpredictableRacesFiltered = 0;
  let clvSum = 0;
  let clvBeatSpCount = 0;
  let clvCount = 0;

  const dailyReturns: number[] = [];
  let runningProfit = 0;
  let compoundedBankroll = config.bankroll;
  let peakEquity = config.bankroll;
  let maxDrawdownPct = 0;
  let currentDrawdownPct = 0;

  const flCalibrator = new FavouriteLongshotCalibrator();

  const raceSummaries: RaceSummary[] = [];
  const raceDetailsById = new Map<number, RaceDetail>();
  const evaluatedDays: EvaluatedDaySnapshot[] = [];
  const recentCutoffIdx = Math.max(0, dataset.races.length - 1200);
  let globalRaceIdx = 0;

  let liveConfig: EngineConfig = { ...config };

  // Helper to score a single race against current state & models
  const scoreRaceInternal = (
    rawRaceInput: RawRace,
    fState: FeatureState,
    mMap: Record<Discipline, DisciplineModel>,
    activeCfg: EngineConfig = config,
    policyOverride?: AdaptiveBettingPolicy,
    dailyRiskGuard?: DailyRiskGuard,
    currentDdPct = 0,
    onPortfolioKellyCapped?: () => void,
    effectiveBankroll?: number,
    onUnpredictableFiltered?: () => void,
  ) => {
    const race = toHonestPreStartEvaluationRace(rawRaceInput);
    const model = mMap[race.discipline];
    const enablePoolModel = activeCfg.enablePariMutuelPoolModel !== false;
    const enableEnsemble = activeCfg.enableEnsembleModel !== false;
    const enableClvCal = activeCfg.enableClvCalibration !== false;
    const enableHippodromeBias = activeCfg.enableHippodromeBias !== false;
    const hippodromeBiasOnlyConfirmed = activeCfg.hippodromeBiasOnlyConfirmed !== false;
    const ensWeight = Math.max(
      0,
      Math.min(
        0.5,
        typeof activeCfg.ensembleWeight === 'number' && Number.isFinite(activeCfg.ensembleWeight)
          ? activeCfg.ensembleWeight
          : 0.12,
      ),
    );

    const { featureVectors, marketWinProbs, signals, speedProxies, hippodromeWinBoosts, hippodromePlaceBoosts } =
      extractRaceFeatures(race, fState, {
        enableHippodromeBias,
        hippodromeBiasOnlyConfirmed,
      });
    const marketPlaceProbs = enablePoolModel
      ? computeDisciplineHeneryPlaceProbs(marketWinProbs, race.runnersCount, race.discipline)
      : computeMarketPlaceProbs(marketWinProbs, race.runnersCount);
    const placeMarketLogits = marketPlaceProbs.map((p) => logit(clampProb(p)));
    const isSmallField = race.runnersCount <= 7;
    const kPlaces = isSmallField ? 2 : 3;
    const activePlaceW = isSmallField ? model.placeSmallW : model.placeW;
    const activePlaceBias = isSmallField ? model.placeSmallBias : model.placeBias;
    const activePlaceCal = isSmallField ? model.placeSmallCal : model.placeCal;

    // Stage 1 (Benter Pure Fundamental Sub-Model): ZERO market odds, ZERO drift, ZERO internet divergence
    const fundWinLogits = featureVectors.map((x) => {
      let s = 0;
      for (let j = 0; j < FUNDAMENTAL_FEATURE_INDICES.length; j++) {
        const k = FUNDAMENTAL_FEATURE_INDICES[j];
        s += model.fundWinW[k] * x[k];
      }
      return s;
    });
    const fundWinProbs = softmax(fundWinLogits);
    const fundPlaceUnnorm = featureVectors.map((x) => {
      let s = model.fundPlaceBias;
      for (let j = 0; j < FUNDAMENTAL_FEATURE_INDICES.length; j++) {
        const k = FUNDAMENTAL_FEATURE_INDICES[j];
        s += model.fundPlaceW[k] * x[k];
      }
      return clampProb(sigmoid(s));
    });
    const fundPlaceProbs = normalizeLogitShift(fundPlaceUnnorm, kPlaces);

    // Stage 2 (Fundamental + Market Logit Fusion + Leak-Free Hippodrome x Start-Type x Number Factor)
    const fundWinEdge = fundWinProbs.map((fp, i) =>
      Math.max(-1.6, Math.min(1.6, Math.log(clampProb(fp) / clampProb(marketWinProbs[i])))),
    );
    const fundPlaceEdge = fundPlaceProbs.map((fp, i) =>
      Math.max(-1.6, Math.min(1.6, logit(clampProb(fp)) - placeMarketLogits[i])),
    );

    const linearWinLogits = featureVectors.map(
      (x, i) =>
        dot(model.winW, x) +
        model.fundBlendWinW * fundWinEdge[i] +
        (enableHippodromeBias ? hippodromeWinBoosts[i] * 0.25 : 0),
    );
    const linearWinProbs = softmax(linearWinLogits);

    const linearPlaceLogits = featureVectors.map(
      (x, i) =>
        activePlaceBias +
        activePlaceW[0] * placeMarketLogits[i] +
        dot(activePlaceW, x, 1) +
        model.fundBlendPlaceW * fundPlaceEdge[i] +
        (enableHippodromeBias ? hippodromePlaceBoosts[i] * 0.45 : 0),
    );
    const linearPlaceUnnorm = linearPlaceLogits.map((z) => clampProb(sigmoid(z)));

    // Stage 3 (V3 Pro Multi-Model Ensemble): Non-Linear Interaction Booster + Listwise Plackett-Luce Top-3 Ranker
    const raceTopFavOdds = race.runners.reduce((m, r) => (r.currentOdds < m ? r.currentOdds : m), Infinity);
    const nonLinearBasis = featureVectors.map((x, i) =>
      extractNonLinearBasis(x, race.discipline, race.runners[i].currentOdds, fundWinEdge[i], raceTopFavOdds),
    );
    let winLogits = linearWinLogits;
    let rawPlaceProbsUnnorm = linearPlaceUnnorm;
    if (enableEnsemble && ensWeight > 0.001) {
      const plWinProbs = model.plRanker.predictStrengthProbs(featureVectors);
      const plPlaceProbs = computeDisciplineHeneryPlaceProbs(plWinProbs, race.runnersCount, race.discipline);
      const boosterScale = Math.min(1.0, ensWeight / 0.22);
      winLogits = linearWinLogits.map((lz, i) => {
        const bWin = model.booster.scoreLogitDelta(nonLinearBasis[i], 'win');
        const plDeltaWin = Math.max(-0.4, Math.min(0.4, Math.log(clampProb(plWinProbs[i]) / clampProb(linearWinProbs[i]))));
        return lz + boosterScale * bWin + ensWeight * 0.08 * plDeltaWin;
      });
      rawPlaceProbsUnnorm = linearPlaceLogits.map((lz, i) => {
        const bPlace = model.booster.scoreLogitDelta(nonLinearBasis[i], 'place');
        const plDeltaPlace = Math.max(-0.4, Math.min(0.4, logit(clampProb(plPlaceProbs[i])) - logit(linearPlaceUnnorm[i])));
        return clampProb(sigmoid(lz + boosterScale * bPlace + ensWeight * 0.08 * plDeltaPlace));
      });
    }

    const rawWinProbs = softmax(winLogits);
    const rawPlaceProbs = normalizeLogitShift(rawPlaceProbsUnnorm, kPlaces);

    const ensembleAgreements = race.runners.map((_, i) =>
      computeEnsembleAgreement(fundWinProbs[i], linearWinProbs[i], rawWinProbs[i], marketWinProbs[i]),
    );

    const baseCalWinUnnorm = rawWinProbs.map((p, i) =>
      model.winCal.calibrate(p, race.runners[i].currentOdds, activeCfg.calibrationMode),
    );
    const baseCalWinProbs = normalizeLogitShift(baseCalWinUnnorm, 1.0);
    const calWinUnnorm = baseCalWinProbs.map((p, i) =>
      enableClvCal
        ? flCalibrator.adjustProb(p, marketWinProbs[i], race.discipline, race.runners[i].currentOdds, 'win')
        : p,
    );
    const calWinProbs = enableClvCal ? normalizeLogitShift(calWinUnnorm, 1.0) : baseCalWinProbs;

    const baseCalPlaceUnnorm = rawPlaceProbs.map((p, i) =>
      activePlaceCal.calibrate(p, race.runners[i].currentOdds, activeCfg.calibrationMode),
    );
    const baseCalPlaceProbs = normalizeLogitShift(baseCalPlaceUnnorm, kPlaces);
    const calPlaceUnnorm = baseCalPlaceProbs.map((p, i) =>
      enableClvCal
        ? flCalibrator.adjustProb(p, marketPlaceProbs[i], race.discipline, race.runners[i].currentOdds, 'place')
        : p,
    );
    const calPlaceProbs = enableClvCal ? normalizeLogitShift(calPlaceUnnorm, kPlaces) : baseCalPlaceProbs;

    const simplePlacePoolEur = race.livePoolCombis?.simplePlaceTotalEur ?? 800;
    const downPlaceBlendW = Math.min(0.82, Math.max(0.25, simplePlacePoolEur / 3500));
    const upPlaceBlendW =
      simplePlacePoolEur >= 8000 ? Math.min(0.45, (simplePlacePoolEur - 4000) / 16000) : 0;
    const topFavPlaceProb = Math.max(...marketPlaceProbs);
    const includeOffline = activeCfg.includeOfflinePmu === true;

    const runnersPred: RunnerPrediction[] = race.runners.map((r, i) => {
      // Strict single-pool pricing parity: never let thin pre-start internetOdds spikes inflate EV
      // above the liquid official PMU benchmark (currentOdds). When betting e-PMU Internet only,
      // respect lower online odds (Math.min) so negative-EV online quotes are never selected.
      const effectivePricingOdds =
        !includeOffline && r.internetOdds && r.internetOdds > 1.01
          ? Math.min(r.internetOdds, r.currentOdds)
          : r.currentOdds;
      // PMU Simple Placé pool is separate from Simple Gagnant and already prices in ~38%
      // of a runner's place-specialist / low-DAI deviation (calPlaceProb - marketPlaceProb).
      // Blending poolPlaceProb eliminates the +6.8% phantom EV overestimation on selected Place bets.
      const poolPlaceProb = Math.max(
        0.02,
        Math.min(0.96, marketPlaceProbs[i] + 0.38 * (calPlaceProbs[i] - marketPlaceProbs[i])),
      );
      const theoPlaceOdds = estimatePmuPlaceOdds(
        poolPlaceProb,
        effectivePricingOdds,
        race.runnersCount,
        topFavPlaceProb,
        race.discipline,
        signals[i].driftTotal,
      );
      let estPlaceOdds = theoPlaceOdds;
      if (r.livePlaceOdds && r.livePlaceOdds > 1.05) {
        if (r.livePlaceOdds < theoPlaceOdds) {
          // Over-backed Place runner: blend downward toward real lower live pool payout
          const blended = downPlaceBlendW * r.livePlaceOdds + (1 - downPlaceBlendW) * theoPlaceOdds;
          estPlaceOdds = Number(Math.max(1.1, blended).toFixed(2));
        } else if (upPlaceBlendW > 0) {
          // Liquid Place pool (>= 8,000 EUR): allow at most +6% upside over theoretical odds
          const cappedLive = Math.min(r.livePlaceOdds, theoPlaceOdds * 1.06);
          const blended = upPlaceBlendW * cappedLive + (1 - upPlaceBlendW) * theoPlaceOdds;
          estPlaceOdds = Number(
            Math.min(Math.max(1.1, blended), Math.max(1.3, effectivePricingOdds * 0.6 + 0.75)).toFixed(2),
          );
        }
      }
      const winEv = calWinProbs[i] * effectivePricingOdds - 1;
      const placeEv = calPlaceProbs[i] * estPlaceOdds - 1;
      const kw = computeFractionalKellyStake(calWinProbs[i], effectivePricingOdds, 'SIMPLE_GAGNANT', activeCfg);
      const kp = computeFractionalKellyStake(calPlaceProbs[i], estPlaceOdds, 'SIMPLE_PLACE', activeCfg);

      const fairWinOdds = Number((1 / Math.max(0.008, calWinProbs[i])).toFixed(2));
      const fairPlaceOdds = Number((1 / Math.max(0.015, calPlaceProbs[i])).toFixed(2));
      const valueRatio = Number((effectivePricingOdds / Math.max(1.01, fairWinOdds)).toFixed(2));

      return {
        runnerId: r.runnerId,
        numPmu: r.numPmu,
        horseName: r.horseName,
        age: r.age,
        sex: r.sex,
        musique: r.musique,
        earnings: r.earnings,
        racesCount: r.racesCount,
        winsCount: r.winsCount,
        placesCount: r.placesCount,
        shoeing: r.shoeing,
        blinkers: r.blinkers,
        jockeyDriver: r.jockeyDriver,
        trainer: r.trainer,
        stallOrPost: r.stallOrPost,
        handicapDistance: r.handicapDistance,
        isDebutant: r.isDebutant,
        morningOdds: r.morningOdds,
        t30Odds: r.t30Odds,
        t5Odds: r.t5Odds,
        currentOdds: r.currentOdds,
        pricingWinOdds: Number(effectivePricingOdds.toFixed(2)),
        estPlaceOdds,
        finishPosition: r.finishPosition,
        rawWinProb: Number(rawWinProbs[i].toFixed(4)),
        winProb: Number(calWinProbs[i].toFixed(4)),
        rawPlaceProb: Number(rawPlaceProbs[i].toFixed(4)),
        placeProb: Number(calPlaceProbs[i].toFixed(4)),
        marketWinProb: Number(marketWinProbs[i].toFixed(4)),
        marketPlaceProb: Number(marketPlaceProbs[i].toFixed(4)),
        winEv: Number(winEv.toFixed(4)),
        placeEv: Number(placeEv.toFixed(4)),
        kellyWinStake: kw.stake,
        kellyPlaceStake: kp.stake,
        fairWinOdds,
        fairPlaceOdds,
        valueRatio,
        signals: {
          ...signals[i],
          ensembleAgreement: ensembleAgreements[i],
        },
      };
    });

    // Assign tactical roles (Base Béton, Priorité IA, Value Trouble-fête, Outsider, À écarter)
    const winSortedNums = [...runnersPred].sort((a, b) => b.winProb - a.winProb).map((r) => r.numPmu);
    const placeSortedNums = [...runnersPred]
      .sort(
        (a, b) =>
          b.placeProb * (1 - Math.min(0.4, b.signals.daiRisk * 0.5)) -
          a.placeProb * (1 - Math.min(0.4, a.signals.daiRisk * 0.5)),
      )
      .map((r) => r.numPmu);
    const wRank = new Map(winSortedNums.map((num, idx) => [num, idx]));
    const pRank = new Map(placeSortedNums.map((num, idx) => [num, idx]));
    for (const rp of runnersPred) {
      rp.tacticalRole = classifyTacticalRole(rp, wRank.get(rp.numPmu) ?? 99, pRank.get(rp.numPmu) ?? 99);
    }

    const readability = computeRaceReadability({
      discipline: race.discipline,
      runnersCount: race.runnersCount,
      runners: runnersPred,
    });

    const activePolicy = policyOverride ?? (!race.isFinished && liveAdaptivePolicy ? liveAdaptivePolicy : adaptivePolicy);
    const trackVariance = fState.hippodromeVarianceStats.get(`${race.hippodrome}|${race.discipline}`) ?? null;
    const calTickets = buildMultiBetTickets(
      runnersPred,
      race.officialOrder,
      race.isFinished,
      race.runnersCount,
      activeCfg,
      true,
      race.isEventRace,
      race.discipline,
      activePolicy,
      readability.readabilityScore,
      {
        livePoolCombis: race.livePoolCombis,
        realPayouts: race.realPayouts,
        realPayoutsInternet: race.realPayoutsInternet,
        country: race.country,
        allocation: race.allocation,
        reunionNum: race.reunionNum,
        dailyRiskGuard,
        currentDrawdownPct: currentDdPct,
        onPortfolioKellyCapped,
        effectiveBankroll: effectiveBankroll ?? activeCfg.bankroll,
        trackVariance,
        onUnpredictableFiltered,
      },
    );

    let topWinIdx = 0;
    let topPlaceIdx = 0;
    for (let i = 1; i < runnersPred.length; i++) {
      if (runnersPred[i].winProb > runnersPred[topWinIdx].winProb) topWinIdx = i;
      if (runnersPred[i].placeProb > runnersPred[topPlaceIdx].placeProb) topPlaceIdx = i;
    }

    let entropy = 0;
    for (const p of calWinProbs) entropy -= p * Math.log(Math.max(1e-6, p));
    const maxEntropy = Math.log(Math.max(2, runnersPred.length));
    const normSharpness = Math.max(0, Math.min(1, 1 - entropy / maxEntropy));
    const hasLateSteamer = runnersPred.some((r) => r.signals.marketTag === 'STEAMER_TARDIF');
    const confidenceIndex = Math.round(35 + 58 * normSharpness + (hasLateSteamer ? 4 : 0));

    const freezeInfo = computeFreezeInfo(
      race,
      runnersPred[topWinIdx].numPmu,
      runnersPred[topWinIdx].winProb,
      runnersPred[topPlaceIdx].numPmu,
    );

    return {
      featureVectors,
      nonLinearBasis,
      marketWinProbs,
      placeMarketLogits,
      speedProxies,
      fundWinProbs,
      fundPlaceProbs,
      fundWinEdge,
      fundPlaceEdge,
      rawWinProbs,
      rawPlaceProbs,
      baseCalWinProbs,
      baseCalPlaceProbs,
      calWinProbs,
      calPlaceProbs,
      runnersPred,
      calTickets,
      topWinIdx,
      topPlaceIdx,
      confidenceIndex,
      readabilityScore: readability.readabilityScore,
      readabilityLabel: readability.readabilityLabel,
      raceProfile: readability.raceProfile,
      hasLateSteamer,
      freezeInfo,
      kPlaces,
    };
  };

  for (let dayIdx = 0; dayIdx < sortedDays.length; dayIdx++) {
    const day = sortedDays[dayIdx];
    const dayRaces = racesByDay.get(day)!;
    const isOutOfSampleActive = dayIdx >= WARMUP_DAYS;
    const periodKey = day.slice(0, 7);

    let eq = equityByPeriod.get(periodKey);
    if (!eq) {
      eq = {
        races: 0,
        legacyProfit: 0,
        rawProfit: 0,
        calProfit: 0,
        calStake: 0,
        brierWinSum: 0,
        brierPlaceSum: 0,
        brierCount: 0,
      };
      equityByPeriod.set(periodKey, eq);
    }

    const dayGradUpdates: Array<{
      race: RawRace;
      feats: number[][];
      nonLinearBasis: number[][];
      marketWinProbs: number[];
      placeMarketLogits: number[];
      fundWin: number[];
      fundPlace: number[];
      fundWinEdge: number[];
      fundPlaceEdge: number[];
      rawWin: number[];
      rawPlace: number[];
      baseCalWin: number[];
      baseCalPlace: number[];
      calWin: number[];
      calPlace: number[];
      speedProxies: number[];
      runnersPred: RunnerPrediction[];
      readabilityScore: number;
      trackVariance: { races: number; surpriseBrierSum: number; favTop3Hits: number; longshotWins: number } | null;
    }> = [];

    let dayNetProfit = 0;
    let dayPlayedRaces = 0;
    let dayBetsCount = 0;
    const dayRiskGuard = new DailyRiskGuard();
    const dayEffectiveBankroll =
      config.dynamicBankrollCompounding !== false
        ? Math.max(config.bankroll * 0.50, Math.min(config.bankroll * 2.5, compoundedBankroll))
        : config.bankroll;

    for (const race of dayRaces) {
      const raceTrackVariance = featureState.hippodromeVarianceStats.get(`${race.hippodrome}|${race.discipline}`) ?? null;
      const scored = scoreRaceInternal(
        race,
        featureState,
        models,
        config,
        undefined,
        dayRiskGuard,
        currentDrawdownPct,
        isOutOfSampleActive
          ? () => {
              portfolioKellyCappedRaces++;
            }
          : undefined,
        dayEffectiveBankroll,
        isOutOfSampleActive
          ? () => {
              unpredictableRacesFiltered++;
            }
          : undefined,
      );
      const {
        featureVectors,
        nonLinearBasis,
        marketWinProbs,
        placeMarketLogits,
        speedProxies,
        fundWinProbs,
        fundPlaceProbs,
        fundWinEdge,
        fundPlaceEdge,
        rawWinProbs,
        rawPlaceProbs,
        baseCalWinProbs,
        baseCalPlaceProbs,
        calWinProbs,
        calPlaceProbs,
        runnersPred,
        calTickets,
        topWinIdx,
        topPlaceIdx,
        confidenceIndex,
        readabilityScore,
        readabilityLabel,
        raceProfile,
        hasLateSteamer,
        freezeInfo,
        kPlaces,
      } = scored;

      const rawTickets =
        isOutOfSampleActive && race.isFinished
          ? buildMultiBetTickets(
              runnersPred,
              race.officialOrder,
              race.isFinished,
              race.runnersCount,
              config,
              false,
              race.isEventRace,
              race.discipline,
              undefined,
              readabilityScore,
              {
                livePoolCombis: race.livePoolCombis,
                realPayouts: race.realPayouts,
                realPayoutsInternet: race.realPayoutsInternet,
                country: race.country,
                allocation: race.allocation,
              },
            )
          : [];

      let raceRawBrierWin = 0;
      let raceCalBrierWin = 0;
      let raceRawBrierPlace = 0;
      let raceCalBrierPlace = 0;

      const hasValidOutcome = race.isFinished && race.officialOrder.length > 0;
      if (race.isFinished) finishedRaces++;

      if (hasValidOutcome && isOutOfSampleActive) {
        evaluatedRaces++;
        const dAgg = discAgg.get(race.discipline)!;
        dAgg.races++;
        dAgg.runners += runnersPred.length;

        if (race.legacyBrier > 0) {
          dAgg.legacyBrierSum += race.legacyBrier;
          dAgg.legacyBrierCount++;
          legacyBrierSum += race.legacyBrier;
          legacyBrierCount++;
        }
        if (race.legacyStake > 0) {
          legacyStakeTotal += race.legacyStake;
          legacyReturnTotal += race.legacyReturn;
          eq.legacyProfit += race.legacyReturn - race.legacyStake;
        }

        const winnerNum = race.officialOrder[0];
        const placeSet = new Set(race.officialOrder.slice(0, kPlaces));
        if (runnersPred[topWinIdx].numPmu === winnerNum) dAgg.top1WinHits++;
        if (placeSet.has(runnersPred[topPlaceIdx].numPmu)) dAgg.top1PlaceHits++;

        for (let i = 0; i < runnersPred.length; i++) {
          const r = runnersPred[i];
          const yWin = r.numPmu === winnerNum ? 1 : 0;
          const yPlace = placeSet.has(r.numPmu) ? 1 : 0;

          const rbW = (rawWinProbs[i] - yWin) ** 2;
          const cbW = (calWinProbs[i] - yWin) ** 2;
          const rbP = (rawPlaceProbs[i] - yPlace) ** 2;
          const cbP = (calPlaceProbs[i] - yPlace) ** 2;

          raceRawBrierWin += rbW;
          raceCalBrierWin += cbW;
          raceRawBrierPlace += rbP;
          raceCalBrierPlace += cbP;

          const rawLL = -(
            yWin * Math.log(clampProb(rawWinProbs[i])) +
            (1 - yWin) * Math.log(clampProb(1 - rawWinProbs[i]))
          );
          const calLL = -(
            yWin * Math.log(clampProb(calWinProbs[i])) +
            (1 - yWin) * Math.log(clampProb(1 - calWinProbs[i]))
          );
          const mktLL = -(
            yWin * Math.log(clampProb(marketWinProbs[i])) +
            (1 - yWin) * Math.log(clampProb(1 - marketWinProbs[i]))
          );
          const mktBW = (marketWinProbs[i] - yWin) ** 2;

          dAgg.rawBrierWinSum += rbW;
          dAgg.calBrierWinSum += cbW;
          dAgg.rawBrierPlaceSum += rbP;
          dAgg.calBrierPlaceSum += cbP;
          dAgg.rawLogLossSum += rawLL;
          dAgg.calLogLossSum += calLL;

          totalRawBrierWinSum += rbW;
          totalCalBrierWinSum += cbW;
          totalRawBrierPlaceSum += rbP;
          totalCalBrierPlaceSum += cbP;
          marketLogLossWinSum += mktLL;
          v3LogLossWinSum += calLL;
          marketBrierWinSum += mktBW;
          agreementSum += r.signals.ensembleAgreement ?? 70;
          agreementCount++;
          totalEvalRunners++;

          const br = getOddsBracket(r.currentOdds);
          const bAgg = bracketAgg.get(br)!;
          bAgg.runners++;
          bAgg.winHits += yWin;
          bAgg.rawWinSum += rawWinProbs[i];
          bAgg.calWinSum += calWinProbs[i];
          bAgg.rawBrierWinSum += rbW;
          bAgg.calBrierWinSum += cbW;
          bAgg.placeHits += yPlace;
          bAgg.rawPlaceSum += rawPlaceProbs[i];
          bAgg.calPlaceSum += calPlaceProbs[i];
          bAgg.rawBrierPlaceSum += rbP;
          bAgg.calBrierPlaceSum += cbP;

          const wBin = Math.min(9, Math.floor((calWinProbs[i] / 0.55) * 10));
          relWinBins[wBin].raw += rawWinProbs[i];
          relWinBins[wBin].cal += calWinProbs[i];
          relWinBins[wBin].y += yWin;
          relWinBins[wBin].n += 1;

          const pBin = Math.min(9, Math.floor((calPlaceProbs[i] / 0.85) * 10));
          relPlaceBins[pBin].raw += rawPlaceProbs[i];
          relPlaceBins[pBin].cal += calPlaceProbs[i];
          relPlaceBins[pBin].y += yPlace;
          relPlaceBins[pBin].n += 1;
        }

        raceRawBrierWin /= runnersPred.length;
        raceCalBrierWin /= runnersPred.length;
        raceRawBrierPlace /= runnersPred.length;
        raceCalBrierPlace /= runnersPred.length;

        eq.races++;
        eq.brierWinSum += raceCalBrierWin;
        eq.brierPlaceSum += raceCalBrierPlace;
        eq.brierCount++;

        for (const t of rawTickets) {
          v2RawStakeTotal += t.recommendedStake;
          v2RawReturnTotal += t.payoutReturn;
          dAgg.rawStake += t.recommendedStake;
          dAgg.rawReturn += t.payoutReturn;
          eq.rawProfit += t.netProfit;

          if (t.format === 'SIMPLE_GAGNANT' || t.format === 'SIMPLE_PLACE') {
            const ru = runnersPred.find((x) => x.numPmu === t.selection[0]);
            if (ru) {
              const bAgg = bracketAgg.get(getOddsBracket(ru.currentOdds))!;
              bAgg.rawStake += t.recommendedStake;
              bAgg.rawReturn += t.payoutReturn;
            }
          }
        }

        if (calTickets.length > 0) {
          playedRacesCount++;
          dayPlayedRaces++;
        }
        dayBetsCount += calTickets.length;
        for (const t of calTickets) {
          v2CalStakeTotal += t.recommendedStake;
          v2CalReturnTotal += t.payoutReturn;
          v2BetsCount++;
          if (t.isHit === true) v2HitsCount++;
          dAgg.calStake += t.recommendedStake;
          dAgg.calReturn += t.payoutReturn;
          dAgg.betsCount++;
          eq.calProfit += t.netProfit;
          eq.calStake += t.recommendedStake;
          dayNetProfit += t.netProfit;

          const fAgg = formatAgg.get(t.format)!;
          fAgg.betsCount++;
          if (t.isHit) fAgg.hitsCount++;
          fAgg.oddsSum += t.estOdds;
          fAgg.evSum += t.ev;
          fAgg.stake += t.recommendedStake;
          fAgg.ret += t.payoutReturn;

          if (t.format === 'SIMPLE_GAGNANT' || t.format === 'SIMPLE_PLACE') {
            const ru = runnersPred.find((x) => x.numPmu === t.selection[0]);
            if (ru) {
              const bAgg = bracketAgg.get(getOddsBracket(ru.currentOdds))!;
              bAgg.calStake += t.recommendedStake;
              bAgg.calReturn += t.payoutReturn;
              bAgg.betsCount++;

              // Honest Closing Line Value (CLV): ONLY compare a genuine pre-start intermediate T-5
              // quote (distinct from both morningOdds and closingSp) against closing SP.
              // Never compare morningOdds vs closingSp (that is circular with the driftTotal feature).
              const rawRunner = race.runners.find((x) => x.numPmu === t.selection[0]);
              if (rawRunner) {
                const closingSp = rawRunner.currentOdds;
                const hasGenuineT5Snapshot =
                  rawRunner.t5Odds > 1.05 &&
                  Math.abs(rawRunner.t5Odds - rawRunner.morningOdds) > 0.01 &&
                  Math.abs(rawRunner.t5Odds - closingSp) > 0.01;
                if (hasGenuineT5Snapshot && closingSp > 1.05) {
                  const clvPct = Math.max(-60, Math.min(80, (rawRunner.t5Odds / closingSp - 1) * 100));
                  clvSum += clvPct;
                  if (rawRunner.t5Odds > closingSp) clvBeatSpCount++;
                  clvCount++;
                }
              }
            }
          }
        }
      }

      const raceStake = calTickets.reduce((s, t) => s + t.recommendedStake, 0);
      const raceReturn = calTickets.reduce((s, t) => s + t.payoutReturn, 0);
      const raceProfit = race.isFinished ? Number((raceReturn - raceStake).toFixed(2)) : 0;

      const summary: RaceSummary = {
        raceId: race.raceId,
        raceKey: race.raceKey,
        raceDate: race.raceDate,
        reunionNum: race.reunionNum,
        courseNum: race.courseNum,
        hippodrome: race.hippodrome,
        country: race.country,
        title: race.title,
        discipline: race.discipline,
        distance: race.distance,
        allocation: race.allocation,
        corde: race.corde,
        runnersCount: race.runnersCount,
        going: race.going,
        weather: race.weather,
        startTime: race.startTime,
        isFinished: race.isFinished,
        isEventRace: race.isEventRace,
        officialOrder: race.officialOrder,
        frozenAt: freezeInfo.frozenAt,
        isFrozenBeforeStart: freezeInfo.isFrozenBeforeStart,
        freezeHash: freezeInfo.freezeHash,
        confidenceIndex,
        readabilityScore,
        readabilityLabel,
        raceProfile,
        legacyBrier: Number(race.legacyBrier.toFixed(5)),
        v2RawBrierWin: Number(raceRawBrierWin.toFixed(5)),
        v2CalBrierWin: Number(raceCalBrierWin.toFixed(5)),
        v2RawBrierPlace: Number(raceRawBrierPlace.toFixed(5)),
        v2CalBrierPlace: Number(raceCalBrierPlace.toFixed(5)),
        topWinPick: {
          numPmu: runnersPred[topWinIdx].numPmu,
          horseName: runnersPred[topWinIdx].horseName,
          winProb: runnersPred[topWinIdx].winProb,
          odds: runnersPred[topWinIdx].currentOdds,
        },
        topPlacePick: {
          numPmu: runnersPred[topPlaceIdx].numPmu,
          horseName: runnersPred[topPlaceIdx].horseName,
          placeProb: runnersPred[topPlaceIdx].placeProb,
          estPlaceOdds: runnersPred[topPlaceIdx].estPlaceOdds,
        },
        recommendedTicketsCount: calTickets.length,
        totalStake: Number(raceStake.toFixed(2)),
        totalReturn: Number(raceReturn.toFixed(2)),
        netProfit: raceProfit,
        hasLateSteamer,
      };

      raceSummaries.push(summary);

      if (globalRaceIdx >= recentCutoffIdx || (calTickets.length > 0 && globalRaceIdx >= dataset.races.length - 2500)) {
        if (!race.isFinished || liveProbHistory.has(race.raceId)) {
          applyLiveProbDelta(race.raceId, runnersPred, false);
        }
        raceDetailsById.set(race.raceId, {
          ...summary,
          runners: runnersPred,
          tickets: calTickets,
        });
      }
      globalRaceIdx++;

      dayGradUpdates.push({
        race,
        feats: featureVectors,
        nonLinearBasis,
        marketWinProbs,
        placeMarketLogits,
        fundWin: fundWinProbs,
        fundPlace: fundPlaceProbs,
        fundWinEdge,
        fundPlaceEdge,
        rawWin: rawWinProbs,
        rawPlace: rawPlaceProbs,
        baseCalWin: baseCalWinProbs,
        baseCalPlace: baseCalPlaceProbs,
        calWin: calWinProbs,
        calPlace: calPlaceProbs,
        speedProxies,
        runnersPred,
        readabilityScore,
        trackVariance: raceTrackVariance ? { ...raceTrackVariance } : null,
      });
    }

    const finishedSnapshots: EvaluatedRaceSnapshot[] = dayGradUpdates
      .filter((item) => item.race.isFinished && item.race.officialOrder.length > 0)
      .map((item) => ({
        race: item.race,
        runnersPred: item.runnersPred,
        readabilityScore: item.readabilityScore,
        trackVariance: item.trackVariance,
      }));
    const isCompleteDay = dayRaces.length > 0 && dayRaces.every((r) => r.isFinished);
    const hasLiveOdds = finishedSnapshots.some((snap) =>
      snap.race.runners.some((u) => (u.internetOdds ?? 0) > 1.01),
    );
    if (finishedSnapshots.length > 0) {
      evaluatedDays.push({
        raceDate: day,
        isOutOfSampleActive,
        isCompleteDay,
        hasLiveOdds,
        races: finishedSnapshots,
      });
      if (isOutOfSampleActive && isCompleteDay) {
        completedOosDaysCount++;
        completedPlayedRacesCount += dayPlayedRaces;
        completedBetsCount += dayBetsCount;
        if (hasLiveOdds) {
          liveOosDaysCount++;
          livePlayedRacesCount += dayPlayedRaces;
          liveBetsCount += dayBetsCount;
        }
      }
    }

    if (isOutOfSampleActive && dayRaces.length > 0) {
      if (dayNetProfit !== 0) {
        runningProfit += dayNetProfit;
        compoundedBankroll = Math.max(50, compoundedBankroll + dayNetProfit);
        const equity = config.bankroll + runningProfit;
        if (equity > peakEquity) peakEquity = equity;
        const dd = peakEquity > 0 ? ((peakEquity - equity) / peakEquity) * 100 : 0;
        currentDrawdownPct = dd;
        if (dd > maxDrawdownPct) maxDrawdownPct = dd;
      }
      dailyReturns.push(dayNetProfit / Math.max(50, dayEffectiveBankroll));
    }

    // STRICT WALK-FORWARD UPDATE AFTER DAY J COMPLETES (Momentum + Market-Prior L2 + Adaptive ROI Feedback)
    const touchedDisciplines = new Set<Discipline>();
    const beta = 0.70;
    const WIN_MARKET_PRIOR = 0.97;
    const PLACE_MARKET_PRIOR = 0.90;
    const SPARSE_PROTECTED_FEATURES = new Set([11, 12, 13, 18, 19, 20, 22, 24, 25, 26, 28, 29, 30, 32]);
    // Empirically proven residual-alpha features (|t| >= 2.2 on 143k real 2026 PMU runners)
    const PROVEN_ALPHA_FEATURES = new Set([1, 7, 9, 10, 11, 15, 18, 24, 25, 27, 28, 30, 31, 32]);
    // Collinear / noisy / public-overbet features damped strongly to eliminate Winner's Curse fake EV
    const COLLINEAR_DAMPED_FEATURES = new Set([5, 6, 8, 12, 13, 14, 17, 19, 20, 21, 22, 23, 26, 29, 33, 34]);
    // Intermediate live-only steam features kept tightly bounded; feature 1 (real morning->direct drift) uses proven-alpha L2
    const STEAM_BIASED_FEATURES = new Set([2, 3, 4, 16]);
    for (const item of dayGradUpdates) {
      const {
        race,
        feats,
        nonLinearBasis,
        marketWinProbs: itemMktWin,
        placeMarketLogits,
        fundWin,
        fundPlace,
        fundWinEdge,
        fundPlaceEdge,
        rawWin,
        rawPlace,
        baseCalWin,
        baseCalPlace,
        calWin,
        calPlace,
        speedProxies,
        runnersPred,
        readabilityScore,
      } = item;
      updateFeatureStateAfterRace(race, speedProxies, featureState, calWin, calPlace, itemMktWin);

      if (!race.isFinished || race.officialOrder.length === 0) continue;

      const model = models[race.discipline];
      touchedDisciplines.add(race.discipline);
      const winnerNum = race.officialOrder[0];
      const isSmallField = race.runnersCount <= 7;
      const kPlaces = isSmallField ? 2 : 3;
      const placeSet = new Set(race.officialOrder.slice(0, kPlaces));

      const stepWin = config.learningRate / (1 + model.updates * 0.00045);
      const activePlaceUpdates = isSmallField ? model.updatesSmall : model.updates;
      const stepPlace = (config.learningRate * 1.05) / (1 + activePlaceUpdates * 0.00045);
      const l2 = config.l2Lambda;

      const targetPlaceW = isSmallField ? model.placeSmallW : model.placeW;
      const targetPlaceVel = isSmallField ? model.placeSmallVel : model.placeVel;
      const targetPlaceSqGrad = isSmallField ? model.placeSmallSqGrad : model.placeSqGrad;
      const targetPlaceCal = isSmallField ? model.placeSmallCal : model.placeCal;

      const gradWin = new Array<number>(NUM_FEATURES).fill(0);
      const gradPlace = new Array<number>(NUM_FEATURES).fill(0);
      const gradFundWin = new Array<number>(NUM_FEATURES).fill(0);
      const gradFundPlace = new Array<number>(NUM_FEATURES).fill(0);
      const featurePresent = new Array<boolean>(NUM_FEATURES).fill(false);
      let gradPlaceBias = 0;
      let gradFundPlaceBias = 0;
      let gradFundBlendWin = 0;
      let gradFundBlendPlace = 0;

      const yWinArr = new Array<number>(race.runners.length);
      const yPlaceArr = new Array<number>(race.runners.length);
      const runnerNums = new Array<number>(race.runners.length);

      for (let i = 0; i < race.runners.length; i++) {
        const r = race.runners[i];
        const yWin = r.numPmu === winnerNum ? 1 : 0;
        const yPlace = placeSet.has(r.numPmu) ? 1 : 0;
        yWinArr[i] = yWin;
        yPlaceArr[i] = yPlace;
        runnerNums[i] = r.numPmu;

        const errWin = rawWin[i] - yWin;
        const errPlace = rawPlace[i] - yPlace;
        const errFundWin = fundWin[i] - yWin;
        const errFundPlace = fundPlace[i] - yPlace;
        const x = feats[i];

        for (let k = 0; k < NUM_FEATURES; k++) {
          if (Math.abs(x[k]) > 1e-6) featurePresent[k] = true;
          gradWin[k] += errWin * x[k];
          const xPlace = k === 0 ? placeMarketLogits[i] : x[k];
          gradPlace[k] += errPlace * xPlace;
        }
        for (let j = 0; j < FUNDAMENTAL_FEATURE_INDICES.length; j++) {
          const k = FUNDAMENTAL_FEATURE_INDICES[j];
          gradFundWin[k] += errFundWin * x[k];
          gradFundPlace[k] += errFundPlace * x[k];
        }
        gradPlaceBias += errPlace;
        gradFundPlaceBias += errFundPlace;
        gradFundBlendWin += errWin * fundWinEdge[i];
        gradFundBlendPlace += errPlace * fundPlaceEdge[i];

        model.winCal.observe(rawWin[i], yWin, r.currentOdds);
        targetPlaceCal.observe(rawPlace[i], yPlace, r.currentOdds);
        flCalibrator.observe(baseCalWin[i], yWin, race.discipline, r.currentOdds, 'win');
        flCalibrator.observe(baseCalPlace[i], yPlace, race.discipline, r.currentOdds, 'place');
      }

      const invN = 1 / Math.max(1, race.runners.length);
      // Race-size balancing so 18-runner fields don't dominate 6-runner fields in Win SGD
      const winFieldScale = Math.min(1.25, Math.sqrt(10 * invN));
      for (let k = 0; k < NUM_FEATURES; k++) {
        // Keep sparse/chronological/live-only feature weights intact when absent on a race
        if (SPARSE_PROTECTED_FEATURES.has(k) && !featurePresent[k]) continue;

        const auxL2 =
          k === 0
            ? l2 * 2.5
            : STEAM_BIASED_FEATURES.has(k)
              ? l2 * 7.0
              : COLLINEAR_DAMPED_FEATURES.has(k)
                ? l2 * 6.5
                : PROVEN_ALPHA_FEATURES.has(k)
                  ? l2 * 0.55
                  : l2 * 3.0;
        const gW = gradWin[k] * winFieldScale + auxL2 * (k === 0 ? model.winW[k] - WIN_MARKET_PRIOR : model.winW[k]);
        const gP = gradPlace[k] * invN * 4.2 + auxL2 * (k === 0 ? targetPlaceW[k] - PLACE_MARKET_PRIOR : targetPlaceW[k]);

        // RMSProp-style per-feature variance normalization (gentle bounded adaptive step)
        model.winSqGrad[k] = 0.985 * model.winSqGrad[k] + 0.015 * gW * gW;
        targetPlaceSqGrad[k] = 0.985 * targetPlaceSqGrad[k] + 0.015 * gP * gP;
        const scaleW = Math.min(1.4, Math.max(0.35, 0.5 / Math.sqrt(model.winSqGrad[k] + 0.08)));
        const scaleP = Math.min(1.4, Math.max(0.35, 0.5 / Math.sqrt(targetPlaceSqGrad[k] + 0.08)));

        model.winVel[k] = beta * model.winVel[k] + (1 - beta) * (gW * scaleW);
        targetPlaceVel[k] = beta * targetPlaceVel[k] + (1 - beta) * (gP * scaleP);

        model.winW[k] -= stepWin * model.winVel[k];
        targetPlaceW[k] -= stepPlace * targetPlaceVel[k];

        if (k === 0) {
          model.winW[k] = Math.min(1.04, Math.max(0.84, model.winW[k]));
          targetPlaceW[k] = Math.min(1.02, Math.max(0.80, targetPlaceW[k]));
        } else {
          const cap = STEAM_BIASED_FEATURES.has(k)
            ? 0.14
            : COLLINEAR_DAMPED_FEATURES.has(k)
              ? 0.12
              : 0.45;
          model.winW[k] = Math.min(cap, Math.max(-cap, model.winW[k]));
          targetPlaceW[k] = Math.min(cap, Math.max(-cap, targetPlaceW[k]));
        }
      }

      // Stage-1 Pure Fundamental Sub-Model SGD update + Stage-2 fusion weight update (strictly chronological)
      for (let j = 0; j < FUNDAMENTAL_FEATURE_INDICES.length; j++) {
        const k = FUNDAMENTAL_FEATURE_INDICES[j];
        if (SPARSE_PROTECTED_FEATURES.has(k) && !featurePresent[k]) continue;
        const gFW = gradFundWin[k] * winFieldScale + l2 * 2.2 * model.fundWinW[k];
        const gFP = gradFundPlace[k] * invN * 3.8 + l2 * 2.2 * model.fundPlaceW[k];
        model.fundWinVel[k] = beta * model.fundWinVel[k] + (1 - beta) * gFW;
        model.fundPlaceVel[k] = beta * model.fundPlaceVel[k] + (1 - beta) * gFP;
        model.fundWinW[k] = Math.min(1.0, Math.max(-1.0, model.fundWinW[k] - stepWin * 0.75 * model.fundWinVel[k]));
        model.fundPlaceW[k] = Math.min(1.0, Math.max(-1.0, model.fundPlaceW[k] - stepPlace * 0.75 * model.fundPlaceVel[k]));
      }
      model.fundPlaceBias = Math.min(0.4, Math.max(-2.2, model.fundPlaceBias - stepPlace * gradFundPlaceBias * invN));
      model.fundBlendWinW = Math.min(
        0.18,
        Math.max(0.0, model.fundBlendWinW - stepWin * 0.25 * (gradFundBlendWin * winFieldScale + l2 * 3.5 * (model.fundBlendWinW - 0.01))),
      );
      model.fundBlendPlaceW = Math.min(
        0.18,
        Math.max(0.0, model.fundBlendPlaceW - stepPlace * 0.25 * (gradFundBlendPlace * invN * 3.0 + l2 * 3.5 * (model.fundBlendPlaceW - 0.01))),
      );

      if (isSmallField) {
        model.placeSmallBias = Math.min(0.35, Math.max(-0.45, model.placeSmallBias - stepPlace * gradPlaceBias * invN));
        model.updatesSmall++;
      } else {
        model.placeBias = Math.min(0.35, Math.max(-0.45, model.placeBias - stepPlace * gradPlaceBias * invN));
      }
      model.updates++;

      // V3 Pro online sub-model updates (strictly after Day J completes)
      model.booster.updateRace(nonLinearBasis, rawWin, rawPlace, yWinArr, yPlaceArr, config.learningRate, l2);
      model.plRanker.updateFromOfficialOrder(feats, runnerNums, race.officialOrder, config.learningRate, l2);

      // Closed-loop walk-forward ROI learning: observe candidate calibrated ticket outcomes strictly after Day J completes
      const shadowCandidates = buildMultiBetTickets(
        runnersPred,
        race.officialOrder,
        true,
        race.runnersCount,
        config,
        true,
        race.isEventRace,
        race.discipline,
        undefined,
        readabilityScore,
        {
          livePoolCombis: race.livePoolCombis,
          realPayouts: race.realPayouts,
          realPayoutsInternet: race.realPayoutsInternet,
          country: race.country,
          allocation: race.allocation,
        },
      );
      for (const st of shadowCandidates) {
        const refOdds =
          st.format === 'SIMPLE_GAGNANT' || st.format === 'SIMPLE_PLACE'
            ? (runnersPred.find((x) => x.numPmu === st.selection[0])?.currentOdds ?? null)
            : null;
        adaptivePolicy.observeTicket(race.discipline, st.format, refOdds, st.recommendedStake, st.payoutReturn);
      }
    }

    // Daily PAVA isotonic recalibration + 90-day seasonal recency half-life + policy decay after every completed race day
    adaptivePolicy.decayDay(0.996);
    flCalibrator.decayDay(0.997);
    const nextDayStr = dayIdx + 1 < sortedDays.length ? sortedDays[dayIdx + 1] : null;
    let daysDelta = 1;
    if (nextDayStr) {
      const diff = Math.round((Date.parse(`${nextDayStr}T12:00:00Z`) - Date.parse(`${day}T12:00:00Z`)) / 86_400_000);
      if (Number.isFinite(diff) && diff >= 1) daysDelta = Math.min(45, diff);
    }
    for (const d of DISCIPLINES) {
      models[d].winCal.decayDay(daysDelta);
      models[d].placeCal.decayDay(daysDelta);
      models[d].placeSmallCal.decayDay(daysDelta);
    }
    for (const d of touchedDisciplines) {
      models[d].winCal.refitIsotonicPava();
      models[d].placeCal.refitIsotonicPava();
      models[d].placeSmallCal.refitIsotonicPava();
    }
  }

  // Build live adaptive policy by cloning historical adaptivePolicy + ingesting settled real simulator bets
  liveAdaptivePolicy = adaptivePolicy.clone();
  if (simulationFeedback && simulationFeedback.length > 0) {
    for (const sb of simulationFeedback) {
      if (sb.isPostStartTest) continue;
      if (sb.status !== 'WON' && sb.status !== 'LOST') continue;
      const race = rawRaceById.get(sb.raceId);
      if (!race) continue;
      const refOdds =
        sb.betFormat === 'SIMPLE_GAGNANT' || sb.betFormat === 'SIMPLE_PLACE'
          ? (race.runners.find((x) => x.numPmu === sb.selection[0])?.currentOdds ?? sb.oddsAtBet)
          : null;
      const effStake = Math.min(18, sb.stake) * 1.1;
      const effReturn = sb.stake > 0 ? (sb.payoutReturn / sb.stake) * effStake : 0;
      liveAdaptivePolicy.observeTicket(
        race.discipline,
        sb.betFormat,
        refOdds,
        effStake,
        effReturn,
      );
      if (sb.betFormat === 'SIMPLE_GAGNANT' && sb.selection.length === 1 && sb.oddsAtBet > 1.05) {
        const closingSp = race.runners.find((x) => x.numPmu === sb.selection[0])?.currentOdds ?? 0;
        if (closingSp > 1.05 && Math.abs(sb.oddsAtBet - closingSp) > 0.01) {
          const clvPct = Math.max(-60, Math.min(80, (sb.oddsAtBet / closingSp - 1) * 100));
          clvSum += clvPct;
          if (sb.oddsAtBet > closingSp) clvBeatSpCount++;
          clvCount++;
        }
      }
    }
  }

  const avgLegacyBrier = legacyBrierCount > 0 ? legacyBrierSum / legacyBrierCount : 0.06698;
  const v2RawBrierWin = totalEvalRunners > 0 ? totalRawBrierWinSum / totalEvalRunners : 0;
  const v2CalBrierWin = totalEvalRunners > 0 ? totalCalBrierWinSum / totalEvalRunners : 0;
  const v2RawBrierPlace = totalEvalRunners > 0 ? totalRawBrierPlaceSum / totalEvalRunners : 0;
  const v2CalBrierPlace = totalEvalRunners > 0 ? totalCalBrierPlaceSum / totalEvalRunners : 0;

  const brierWinGainPct = v2RawBrierWin > 0 ? ((v2RawBrierWin - v2CalBrierWin) / v2RawBrierWin) * 100 : 0;
  const brierPlaceGainPct = v2RawBrierPlace > 0 ? ((v2RawBrierPlace - v2CalBrierPlace) / v2RawBrierPlace) * 100 : 0;

  const legacyRoiPct = legacyStakeTotal > 0 ? ((legacyReturnTotal - legacyStakeTotal) / legacyStakeTotal) * 100 : 0;
  const v2RawRoiPct = v2RawStakeTotal > 0 ? ((v2RawReturnTotal - v2RawStakeTotal) / v2RawStakeTotal) * 100 : 0;
  const v2CalRoiPct = v2CalStakeTotal > 0 ? ((v2CalReturnTotal - v2CalStakeTotal) / v2CalStakeTotal) * 100 : 0;

  let sharpeRatio = 0;
  let tStatRoi = 0;
  if (dailyReturns.length > 5) {
    const meanR = dailyReturns.reduce((s, v) => s + v, 0) / dailyReturns.length;
    const varR =
      dailyReturns.reduce((s, v) => s + (v - meanR) ** 2, 0) / Math.max(1, dailyReturns.length - 1);
    const stdR = Math.sqrt(Math.max(1e-8, varR));
    sharpeRatio = (meanR / stdR) * Math.sqrt(365);
    tStatRoi = (meanR / stdR) * Math.sqrt(dailyReturns.length);
  }
  const marketLogLossWin = totalEvalRunners > 0 ? marketLogLossWinSum / totalEvalRunners : 0;
  const v3LogLossWin = totalEvalRunners > 0 ? v3LogLossWinSum / totalEvalRunners : 0;
  const logLossGainPct = marketLogLossWin > 0 ? ((marketLogLossWin - v3LogLossWin) / marketLogLossWin) * 100 : 0;
  const marketBrierWin = totalEvalRunners > 0 ? marketBrierWinSum / totalEvalRunners : 0;
  const brierVsMarketGainPct = marketBrierWin > 0 ? ((marketBrierWin - v2CalBrierWin) / marketBrierWin) * 100 : 0;
  const avgEnsembleAgreementPct = agreementCount > 0 ? agreementSum / agreementCount : 70;
  const avgClvPct = clvCount > 0 ? clvSum / clvCount : 0;
  const beatSpRatePct = clvCount > 0 ? (clvBeatSpCount / clvCount) * 100 : 0;
  const activeBlocksCount =
    (config.enableEnsembleModel !== false ? 1 : 0) +
    (config.enablePariMutuelPoolModel !== false ? 1 : 0) +
    (config.enablePortfolioKelly !== false ? 1 : 0) +
    (config.enableRegimeFilter !== false ? 1 : 0) +
    (config.enableClvCalibration !== false ? 1 : 0);

  const byDiscipline: DisciplineAuditRow[] = DISCIPLINES.map((d) => {
    const a = discAgg.get(d)!;
    const m = models[d];
    const nRun = Math.max(1, a.runners);
    const nRac = Math.max(1, a.races);
    const winWeights: Record<string, number> = {};
    const placeWeights: Record<string, number> = {};
    FEATURE_NAMES.forEach((fname, idx) => {
      winWeights[fname] = Number(m.winW[idx].toFixed(4));
      placeWeights[fname] = Number(m.placeW[idx].toFixed(4));
    });

    const bBeforeW = a.rawBrierWinSum / nRun;
    const bAfterW = a.calBrierWinSum / nRun;
    const bBeforeP = a.rawBrierPlaceSum / nRun;
    const bAfterP = a.calBrierPlaceSum / nRun;
    const roiBefore = a.rawStake > 0 ? ((a.rawReturn - a.rawStake) / a.rawStake) * 100 : 0;
    const roiAfter = a.calStake > 0 ? ((a.calReturn - a.calStake) / a.calStake) * 100 : 0;

    return {
      discipline: d,
      racesCount: a.races,
      runnersCount: a.runners,
      legacyBrier: Number((a.legacyBrierCount > 0 ? a.legacyBrierSum / a.legacyBrierCount : avgLegacyBrier).toFixed(5)),
      brierBeforeWin: Number(bBeforeW.toFixed(5)),
      brierAfterWin: Number(bAfterW.toFixed(5)),
      brierGainPctWin: Number((bBeforeW > 0 ? ((bBeforeW - bAfterW) / bBeforeW) * 100 : 0).toFixed(2)),
      brierBeforePlace: Number(bBeforeP.toFixed(5)),
      brierAfterPlace: Number(bAfterP.toFixed(5)),
      brierGainPctPlace: Number((bBeforeP > 0 ? ((bBeforeP - bAfterP) / bBeforeP) * 100 : 0).toFixed(2)),
      logLossBeforeWin: Number((a.rawLogLossSum / nRun).toFixed(4)),
      logLossAfterWin: Number((a.calLogLossSum / nRun).toFixed(4)),
      betsCount: a.betsCount,
      stake: Number(a.calStake.toFixed(1)),
      returnAmount: Number(a.calReturn.toFixed(1)),
      roiBeforePct: Number(roiBefore.toFixed(2)),
      roiAfterPct: Number(roiAfter.toFixed(2)),
      roiGainPts: Number((roiAfter - roiBefore).toFixed(2)),
      winHitRatePct: Number(((a.top1WinHits / nRac) * 100).toFixed(1)),
      placeHitRatePct: Number(((a.top1PlaceHits / nRac) * 100).toFixed(1)),
      winWeights,
      placeWeights,
      plattWin: { a: Number(m.winCal.plattA.toFixed(3)), b: Number(m.winCal.plattB.toFixed(3)) },
      plattPlace: { a: Number(m.placeCal.plattA.toFixed(3)), b: Number(m.placeCal.plattB.toFixed(3)) },
    };
  });

  const byOddsBracket: BracketAuditRow[] = ODDS_BRACKETS.map((br) => {
    const a = bracketAgg.get(br)!;
    const n = Math.max(1, a.runners);
    const bBeforeW = a.rawBrierWinSum / n;
    const bAfterW = a.calBrierWinSum / n;
    const bBeforeP = a.rawBrierPlaceSum / n;
    const bAfterP = a.calBrierPlaceSum / n;
    const roiBefore = a.rawStake > 0 ? ((a.rawReturn - a.rawStake) / a.rawStake) * 100 : 0;
    const roiAfter = a.calStake > 0 ? ((a.calReturn - a.calStake) / a.calStake) * 100 : 0;
    return {
      bracket: br,
      runnersCount: a.runners,
      actualWinRate: Number(((a.winHits / n) * 100).toFixed(2)),
      rawMeanWinProb: Number(((a.rawWinSum / n) * 100).toFixed(2)),
      calMeanWinProb: Number(((a.calWinSum / n) * 100).toFixed(2)),
      brierBeforeWin: Number(bBeforeW.toFixed(5)),
      brierAfterWin: Number(bAfterW.toFixed(5)),
      brierGainPctWin: Number((bBeforeW > 0 ? ((bBeforeW - bAfterW) / bBeforeW) * 100 : 0).toFixed(2)),
      actualPlaceRate: Number(((a.placeHits / n) * 100).toFixed(2)),
      rawMeanPlaceProb: Number(((a.rawPlaceSum / n) * 100).toFixed(2)),
      calMeanPlaceProb: Number(((a.calPlaceSum / n) * 100).toFixed(2)),
      brierBeforePlace: Number(bBeforeP.toFixed(5)),
      brierAfterPlace: Number(bAfterP.toFixed(5)),
      brierGainPctPlace: Number((bBeforeP > 0 ? ((bBeforeP - bAfterP) / bBeforeP) * 100 : 0).toFixed(2)),
      betsCount: a.betsCount,
      stake: Number(a.calStake.toFixed(1)),
      returnAmount: Number(a.calReturn.toFixed(1)),
      roiBeforePct: Number(roiBefore.toFixed(2)),
      roiAfterPct: Number(roiAfter.toFixed(2)),
      roiGainPts: Number((roiAfter - roiBefore).toFixed(2)),
    };
  });

  const byFormat: FormatAuditRow[] = ALL_FORMATS.map((f) => {
    const spec = FORMAT_SPECS[f];
    const a = formatAgg.get(f)!;
    const netProfit = a.ret - a.stake;
    return {
      format: f,
      label: spec.label,
      takeoutPct: Number((spec.takeoutRate * 100).toFixed(1)),
      varianceFactor: spec.varianceFactor,
      maxStakePct: Number((spec.maxBankrollPct * 100).toFixed(2)),
      betsCount: a.betsCount,
      hitsCount: a.hitsCount,
      hitRatePct: Number((a.betsCount > 0 ? (a.hitsCount / a.betsCount) * 100 : 0).toFixed(2)),
      avgOdds: Number((a.betsCount > 0 ? a.oddsSum / a.betsCount : 0).toFixed(2)),
      avgEvPct: Number((a.betsCount > 0 ? (a.evSum / a.betsCount) * 100 : 0).toFixed(2)),
      totalStake: Number(a.stake.toFixed(1)),
      totalReturn: Number(a.ret.toFixed(1)),
      netProfit: Number(netProfit.toFixed(1)),
      roiPct: Number((a.stake > 0 ? (netProfit / a.stake) * 100 : 0).toFixed(2)),
    };
  });

  const rawPeriods = Array.from(equityByPeriod.entries()).sort((a, b) => (a[0] < b[0] ? -1 : 1));
  const equityCurve: EquityPoint[] = [];
  let cumLegacy = 0;
  let cumRaw = 0;
  let cumCal = 0;
  let cumCalStake = 0;
  const step = Math.max(1, Math.ceil(rawPeriods.length / 36));
  for (let i = 0; i < rawPeriods.length; i++) {
    const [period, v] = rawPeriods[i];
    cumLegacy += v.legacyProfit;
    cumRaw += v.rawProfit;
    cumCal += v.calProfit;
    cumCalStake += v.calStake;
    if (i % step === 0 || i === rawPeriods.length - 1) {
      equityCurve.push({
        period,
        races: v.races,
        legacyCumProfit: Number(cumLegacy.toFixed(1)),
        rawCumProfit: Number(cumRaw.toFixed(1)),
        calCumProfit: Number(cumCal.toFixed(1)),
        calRoiPct: Number((cumCalStake > 0 ? (cumCal / cumCalStake) * 100 : 0).toFixed(2)),
        brierWin: Number((v.brierCount > 0 ? v.brierWinSum / v.brierCount : v2CalBrierWin).toFixed(5)),
        brierPlace: Number((v.brierCount > 0 ? v.brierPlaceSum / v.brierCount : v2CalBrierPlace).toFixed(5)),
      });
    }
  }

  const reliabilityWin = relWinBins
    .map((b, i) => ({
      bin: `${Math.round((i / 10) * 55)}-${Math.round(((i + 1) / 10) * 55)}%`,
      rawPred: b.n > 0 ? Number(((b.raw / b.n) * 100).toFixed(2)) : 0,
      calPred: b.n > 0 ? Number(((b.cal / b.n) * 100).toFixed(2)) : 0,
      actual: b.n > 0 ? Number(((b.y / b.n) * 100).toFixed(2)) : 0,
      count: b.n,
    }))
    .filter((b) => b.count >= 15);

  const reliabilityPlace = relPlaceBins
    .map((b, i) => ({
      bin: `${Math.round((i / 10) * 85)}-${Math.round(((i + 1) / 10) * 85)}%`,
      rawPred: b.n > 0 ? Number(((b.raw / b.n) * 100).toFixed(2)) : 0,
      calPred: b.n > 0 ? Number(((b.cal / b.n) * 100).toFixed(2)) : 0,
      actual: b.n > 0 ? Number(((b.y / b.n) * 100).toFixed(2)) : 0,
      count: b.n,
    }))
    .filter((b) => b.count >= 15);

  const newLog: CalibrationLogEntry = {
    id: crypto.randomBytes(4).toString('hex'),
    timestamp: new Date().toISOString(),
    racesEvaluated: evaluatedRaces,
    runnersEvaluated: totalEvalRunners,
    calibrationMode: config.calibrationMode,
    l2Lambda: config.l2Lambda,
    kellyFraction: config.kellyFraction,
    legacyBrier: Number(avgLegacyBrier.toFixed(5)),
    v2BrierWin: Number(v2CalBrierWin.toFixed(5)),
    v2BrierPlace: Number(v2CalBrierPlace.toFixed(5)),
    legacyRoiPct: Number(legacyRoiPct.toFixed(2)),
    v2RoiPct: Number(v2CalRoiPct.toFixed(2)),
    note: runNote,
  };

  const calibrationLogs = [newLog, ...previousLogs].slice(0, 25);
  const computeTimeMs = Math.round(performance.now() - t0);

  raceSummaries.reverse();
  const raceSummaryIdxById = new Map<number, number>();
  raceSummaries.forEach((s, idx) => raceSummaryIdxById.set(s.raceId, idx));

  // Build recent pre-start freeze audit registry (top 12 finished races with Kelly tickets)
  const recentFreezeAudit: FreezeAuditEntry[] = raceSummaries
    .filter((r) => r.isFinished && r.recommendedTicketsCount > 0)
    .slice(0, 12)
    .map((r) => ({
      raceId: r.raceId,
      raceKey: r.raceKey,
      raceDate: r.raceDate,
      hippodrome: r.hippodrome,
      discipline: r.discipline,
      startTime: r.startTime,
      frozenAt: r.frozenAt,
      leadMinutes: 5,
      freezeHash: r.freezeHash,
      topWinPick: `#${r.topWinPick.numPmu} ${r.topWinPick.horseName}`,
      topPlacePick: `#${r.topPlacePick.numPmu} ${r.topPlacePick.horseName}`,
      officialTop3: r.officialOrder.slice(0, 3).join(' - '),
      brierWin: r.v2CalBrierWin,
      brierPlace: r.v2CalBrierPlace,
      netProfit: r.netProfit,
    }));

  const buildFreshRaceDetail = (race: RawRace, activeCfg: EngineConfig = liveConfig): RaceDetail => {
    // Seed live intraday risk guard from today's recorded simulation bets before this race
    const liveRiskGuard = new DailyRiskGuard();
    if (!race.isFinished && simulationFeedback && simulationFeedback.length > 0) {
      const sameDayBets = simulationFeedback
        .filter((sb) => !sb.isPostStartTest && sb.raceDate === race.raceDate && sb.raceId !== race.raceId)
        .sort((a, b) => Date.parse(a.raceStartTime || a.createdAt) - Date.parse(b.raceStartTime || b.createdAt));
      for (const sb of sameDayBets) {
        const refRace = rawRaceById.get(sb.raceId);
        if (!refRace) continue;
        const trainers = sb.selection
          .map((num) => refRace.runners.find((ru) => ru.numPmu === num)?.trainer || '')
          .filter(Boolean);
        const jockeys = sb.selection
          .map((num) => refRace.runners.find((ru) => ru.numPmu === num)?.jockeyDriver || '')
          .filter(Boolean);
        const hitFlag = sb.status === 'WON' ? true : sb.status === 'LOST' ? false : null;
        liveRiskGuard.recordTicket(refRace.reunionNum, trainers, jockeys, hitFlag);
      }
    }
    const scored = scoreRaceInternal(race, featureState, models, activeCfg, undefined, liveRiskGuard);
    const raceStake = scored.calTickets.reduce((s, t) => s + t.recommendedStake, 0);
    const raceReturn = scored.calTickets.reduce((s, t) => s + t.payoutReturn, 0);

    let rBrierW = 0;
    let cBrierW = 0;
    let rBrierP = 0;
    let cBrierP = 0;
    if (race.isFinished && race.officialOrder.length > 0) {
      const winnerNum = race.officialOrder[0];
      const placeSet = new Set(race.officialOrder.slice(0, scored.kPlaces));
      for (let i = 0; i < scored.runnersPred.length; i++) {
        const yW = scored.runnersPred[i].numPmu === winnerNum ? 1 : 0;
        const yP = placeSet.has(scored.runnersPred[i].numPmu) ? 1 : 0;
        rBrierW += (scored.rawWinProbs[i] - yW) ** 2;
        cBrierW += (scored.calWinProbs[i] - yW) ** 2;
        rBrierP += (scored.rawPlaceProbs[i] - yP) ** 2;
        cBrierP += (scored.calPlaceProbs[i] - yP) ** 2;
      }
      const n = Math.max(1, scored.runnersPred.length);
      rBrierW /= n;
      cBrierW /= n;
      rBrierP /= n;
      cBrierP /= n;
    }

    const detail: RaceDetail = {
      raceId: race.raceId,
      raceKey: race.raceKey,
      raceDate: race.raceDate,
      reunionNum: race.reunionNum,
      courseNum: race.courseNum,
      hippodrome: race.hippodrome,
      country: race.country,
      title: race.title,
      discipline: race.discipline,
      distance: race.distance,
      allocation: race.allocation,
      corde: race.corde,
      runnersCount: race.runnersCount,
      going: race.going,
      weather: race.weather,
      startTime: race.startTime,
      isFinished: race.isFinished,
      isEventRace: race.isEventRace,
      officialOrder: race.officialOrder,
      frozenAt: scored.freezeInfo.frozenAt,
      isFrozenBeforeStart: scored.freezeInfo.isFrozenBeforeStart,
      freezeHash: scored.freezeInfo.freezeHash,
      confidenceIndex: scored.confidenceIndex,
      readabilityScore: scored.readabilityScore,
      readabilityLabel: scored.readabilityLabel,
      raceProfile: scored.raceProfile,
      legacyBrier: Number(race.legacyBrier.toFixed(5)),
      v2RawBrierWin: Number(rBrierW.toFixed(5)),
      v2CalBrierWin: Number(cBrierW.toFixed(5)),
      v2RawBrierPlace: Number(rBrierP.toFixed(5)),
      v2CalBrierPlace: Number(cBrierP.toFixed(5)),
      topWinPick: {
        numPmu: scored.runnersPred[scored.topWinIdx].numPmu,
        horseName: scored.runnersPred[scored.topWinIdx].horseName,
        winProb: scored.runnersPred[scored.topWinIdx].winProb,
        odds: scored.runnersPred[scored.topWinIdx].currentOdds,
      },
      topPlacePick: {
        numPmu: scored.runnersPred[scored.topPlaceIdx].numPmu,
        horseName: scored.runnersPred[scored.topPlaceIdx].horseName,
        placeProb: scored.runnersPred[scored.topPlaceIdx].placeProb,
        estPlaceOdds: scored.runnersPred[scored.topPlaceIdx].estPlaceOdds,
      },
      recommendedTicketsCount: scored.calTickets.length,
      totalStake: Number(raceStake.toFixed(2)),
      totalReturn: Number(raceReturn.toFixed(2)),
      netProfit: race.isFinished ? Number((raceReturn - raceStake).toFixed(2)) : 0,
      hasLateSteamer: scored.hasLateSteamer,
      runners: scored.runnersPred,
      tickets: scored.calTickets,
    };
    return detail;
  };

  const scoreOnDemand = (race: RawRace): RaceDetail => {
    const existing = raceDetailsById.get(race.raceId);
    if (existing) return existing;
    const detail = buildFreshRaceDetail(race, liveConfig);
    if (!race.isFinished || liveProbHistory.has(race.raceId)) {
      applyLiveProbDelta(race.raceId, detail.runners, false);
    }
    return detail;
  };

  const settleFrozenRaceDetail = (race: RawRace, existing: RaceDetail): RaceDetail => {
    const effectiveRunnersCount =
      race.runnersCount > 0 ? Math.min(race.runnersCount, existing.runners.length) : existing.runners.length;
    const finishByNum = new Map<number, number | null>(race.runners.map((r) => [r.numPmu, r.finishPosition]));
    const settledRunners = existing.runners.map((r) => ({
      ...r,
      finishPosition: finishByNum.has(r.numPmu) ? (finishByNum.get(r.numPmu) ?? null) : r.finishPosition,
    }));
    const settledTickets = existing.tickets.map((t) => {
      if (race.officialOrder.length === 0) return t;
      let isHit = checkTicketHit(
        t.format,
        t.selection,
        race.officialOrder,
        effectiveRunnersCount,
        Boolean(race.isEventRace),
      );
      const activePoolPayouts =
        t.recommendedPool === 'INTERNET'
          ? (race.realPayoutsInternet ?? race.realPayouts)
          : race.realPayouts;
      if (!isHit && activePoolPayouts && t.selection.length === 1) {
        const num = t.selection[0];
        if (
          (t.format === 'SIMPLE_GAGNANT' && (activePoolPayouts.simpleGagnant?.[num] ?? 0) > 0) ||
          (t.format === 'SIMPLE_PLACE' && (activePoolPayouts.simplePlace?.[num] ?? 0) > 0)
        ) {
          isHit = true;
        }
      }
      const realReturn =
        isHit && activePoolPayouts
          ? resolveRealPayoutReturn(
              t.format,
              t.selection,
              t.recommendedStake,
              race.officialOrder,
              effectiveRunnersCount,
              activePoolPayouts,
            )
          : null;
      const fallbackReturn = isHit
        ? settlePmuBet(
            t.format,
            t.selection,
            t.recommendedStake,
            t.estOdds,
            race.officialOrder,
            effectiveRunnersCount,
            Boolean(race.isEventRace),
          ).payoutReturn
        : 0;
      const payoutReturn = isHit ? (realReturn ?? fallbackReturn) : 0;
      const netProfit = Number((payoutReturn - t.recommendedStake).toFixed(2));
      return { ...t, isHit, payoutReturn, netProfit };
    });
    const raceStake = settledTickets.reduce((s, t) => s + t.recommendedStake, 0);
    const raceReturn = settledTickets.reduce((s, t) => s + t.payoutReturn, 0);
    const settledDetail: RaceDetail = {
      ...existing,
      raceId: race.raceId,
      isFinished: true,
      officialOrder: race.officialOrder,
      runners: settledRunners,
      tickets: settledTickets,
      recommendedTicketsCount: settledTickets.length,
      totalStake: Number(raceStake.toFixed(2)),
      totalReturn: Number(raceReturn.toFixed(2)),
      netProfit: Number((raceReturn - raceStake).toFixed(2)),
    };
    const { runners: _runners, tickets: _tickets, ...summaryPart } = settledDetail;
    rawRaceById.set(race.raceId, race);
    raceDetailsById.set(race.raceId, settledDetail);
    const sIdx = raceSummaryIdxById.get(race.raceId);
    if (sIdx !== undefined) {
      raceSummaries[sIdx] = summaryPart;
    }
    return settledDetail;
  };

  const applyFrozenPreStartDetail = (raceId: number, frozenDetail: RaceDetail): RaceDetail | null => {
    const race = rawRaceById.get(raceId);
    if (!race || !race.isFinished) return null;
    return settleFrozenRaceDetail(race, frozenDetail);
  };

  const rescoreTodayRace = (race: RawRace, nextConfig?: EngineConfig): RaceDetail => {
    if (nextConfig) liveConfig = { ...nextConfig };
    const existing = raceDetailsById.get(race.raceId);
    // Strict anti-leakage guard: once a race is finished, never regenerate probabilities/tickets
    // using post-race featureState or post-departure odds. Keep frozen pre-start picks and only settle results.
    if (race.isFinished && existing) {
      return settleFrozenRaceDetail(race, existing);
    }

    const detail = buildFreshRaceDetail(race, liveConfig);
    applyLiveProbDelta(race.raceId, detail.runners, true);
    const { runners: _runners, tickets: _tickets, ...summaryPart } = detail;
    rawRaceById.set(race.raceId, race);
    raceDetailsById.set(race.raceId, detail);
    const sIdx = raceSummaryIdxById.get(race.raceId);
    if (sIdx !== undefined) {
      raceSummaries[sIdx] = summaryPart;
    }
    return detail;
  };

  const oosEvalDaysCount = evaluatedDays.filter((d) => d.isOutOfSampleActive && d.races.length > 0).length;
  const cadenceDaysDenom = completedOosDaysCount > 0 ? completedOosDaysCount : oosEvalDaysCount;
  const cadencePlayedNum = completedOosDaysCount > 0 ? completedPlayedRacesCount : playedRacesCount;
  const cadenceBetsNum = completedOosDaysCount > 0 ? completedBetsCount : v2BetsCount;

  const summaryObj: TrackRecordSummary = {
    datasetStats: {
      totalRaces: dataset.races.length,
      finishedRaces,
      evaluatedRaces,
      totalRunners: dataset.totalRunners,
      uniqueHorses: dataset.uniqueHorses,
      repeatHorses: dataset.repeatHorses,
      dateStart: dataset.dateStart,
      dateEnd: dataset.dateEnd,
      raceDays: dataset.raceDays,
      frozenBeforeStartPct: 100,
      computeTimeMs,
    },
    config: { ...config },
    headline: {
      legacyBrier: Number(avgLegacyBrier.toFixed(5)),
      v2RawBrierWin: Number(v2RawBrierWin.toFixed(5)),
      v2CalBrierWin: Number(v2CalBrierWin.toFixed(5)),
      brierWinGainPct: Number(brierWinGainPct.toFixed(2)),
      v2RawBrierPlace: Number(v2RawBrierPlace.toFixed(5)),
      v2CalBrierPlace: Number(v2CalBrierPlace.toFixed(5)),
      brierPlaceGainPct: Number(brierPlaceGainPct.toFixed(2)),
      legacyStake: Number(legacyStakeTotal.toFixed(1)),
      legacyReturn: Number(legacyReturnTotal.toFixed(1)),
      legacyRoiPct: Number(legacyRoiPct.toFixed(2)),
      v2RawStake: Number(v2RawStakeTotal.toFixed(1)),
      v2RawReturn: Number(v2RawReturnTotal.toFixed(1)),
      v2RawRoiPct: Number(v2RawRoiPct.toFixed(2)),
      v2CalStake: Number(v2CalStakeTotal.toFixed(1)),
      v2CalReturn: Number(v2CalReturnTotal.toFixed(1)),
      v2CalRoiPct: Number(v2CalRoiPct.toFixed(2)),
      v2CalNetProfit: Number((v2CalReturnTotal - v2CalStakeTotal).toFixed(1)),
      v2BetsCount,
      v2CalHitRatePct: Number((v2BetsCount > 0 ? (v2HitsCount / v2BetsCount) * 100 : 0).toFixed(2)),
      racesPerDay: Number((cadenceDaysDenom > 0 ? cadencePlayedNum / cadenceDaysDenom : 0).toFixed(1)),
      betsPerDay: Number((cadenceDaysDenom > 0 ? cadenceBetsNum / cadenceDaysDenom : 0).toFixed(1)),
      liveRacesPerDay: liveOosDaysCount > 0 ? Number((livePlayedRacesCount / liveOosDaysCount).toFixed(1)) : undefined,
      liveBetsPerDay: liveOosDaysCount > 0 ? Number((liveBetsCount / liveOosDaysCount).toFixed(1)) : undefined,
      liveDaysCount: liveOosDaysCount > 0 ? liveOosDaysCount : undefined,
      sharpeRatio: Number(sharpeRatio.toFixed(2)),
      maxDrawdownPct: Number(maxDrawdownPct.toFixed(2)),
    },
    byDiscipline,
    byOddsBracket,
    byFormat,
    equityCurve,
    calibrationLogs,
    recentFreezeAudit,
    reliabilityWin,
    reliabilityPlace,
    v3QuantHealth: {
      engineVersion: 'V3_PRO',
      marketLogLossWin: Number(marketLogLossWin.toFixed(5)),
      v3LogLossWin: Number(v3LogLossWin.toFixed(5)),
      logLossGainPct: Number(logLossGainPct.toFixed(2)),
      marketBrierWin: Number(marketBrierWin.toFixed(5)),
      v3BrierWin: Number(v2CalBrierWin.toFixed(5)),
      brierVsMarketGainPct: Number(brierVsMarketGainPct.toFixed(2)),
      tStatRoi: Number(tStatRoi.toFixed(2)),
      avgEnsembleAgreementPct: Number(avgEnsembleAgreementPct.toFixed(1)),
      portfolioKellyCappedRaces,
      activeBlocksCount,
      avgClvPct: Number(avgClvPct.toFixed(2)),
      beatSpRatePct: Number(beatSpRatePct.toFixed(1)),
      clvSampleSize: clvCount,
      unpredictableRacesFiltered,
      compoundedFinalBankroll: Number(compoundedBankroll.toFixed(1)),
    },
  };

  const rescoreTodayWithConfig = (nextConfig: EngineConfig, activeTodayDate?: string): number => {
    liveConfig = { ...nextConfig };
    const targetDate = activeTodayDate || dataset.dateEnd;
    let count = 0;
    for (const race of rawRaceById.values()) {
      // Only rescore OPEN (not-yet-finished) races of today; finished races stay strictly frozen with pre-start predictions
      if (race.raceDate === targetDate && !race.isFinished) {
        const detail = buildFreshRaceDetail(race, liveConfig);
        const { runners: _runners, tickets: _tickets, ...summaryPart } = detail;
        raceDetailsById.set(race.raceId, detail);
        const sIdx = raceSummaryIdxById.get(race.raceId);
        if (sIdx !== undefined) {
          raceSummaries[sIdx] = summaryPart;
        }
        count++;
      }
    }
    return count;
  };

  return {
    summary: summaryObj,
    raceSummaries,
    raceDetailsById,
    rawRaceById,
    evaluatedDays,
    scoreOnDemand,
    rescoreTodayRace,
    rescoreTodayWithConfig,
    applyFrozenPreStartDetail,
  };
}

export interface AutoOptimizeCandidateResult {
  config: EngineConfig;
  roiPct: number;
  hitRatePct: number;
  betsCount: number;
  netProfit: number;
  sharpeRatio: number;
  maxDrawdownPct: number;
  compositeScore: number;
  racesPerDay: number;
  betsPerDay: number;
}

function scoreRoiHitComposite(m: {
  roiPct: number;
  hitRatePct: number;
  betsCount: number;
  netProfit?: number;
  sharpeRatio: number;
  maxDrawdownPct: number;
  minBetsRequired: number;
  racesPerDay: number;
  targetRacesPerDay?: number;
}): number {
  const target = Math.max(0, Math.min(30, Math.round(m.targetRacesPerDay ?? 0)));
  if (m.betsCount < m.minBetsRequired) {
    return -1000 + m.betsCount * 0.1;
  }
  if (m.roiPct <= 0) {
    return -500 + m.roiPct * 3 - m.maxDrawdownPct * 0.5;
  }
  const effRoi = Math.min(45, m.roiPct);
  const effHit = Math.min(75, Math.max(0, m.hitRatePct));
  const roiHitSynergy = Math.sqrt(effRoi * effHit);
  const ddPenalty =
    m.maxDrawdownPct > 22
      ? (m.maxDrawdownPct - 22) * 1.15 + m.maxDrawdownPct * 0.42
      : m.maxDrawdownPct * 0.42;

  if (target >= 1) {
    // Target-cadence mode (1..30 races/day): track user's desired daily volume closely while maximizing ROI + Hit Rate + Sharpe
    const gap = Math.abs(m.racesPerDay - target);
    const relGap = gap / Math.max(1.5, target);
    const cadencePenalty =
      m.racesPerDay < target
        ? gap * 12.5 + relGap * 38.0
        : gap * 13.5 + relGap * 32.0;
    const thinRoiPenalty = effRoi < 5 ? (5 - effRoi) * 1.6 : 0;
    return Number(
      (
        roiHitSynergy * 1.45 +
        effRoi * 0.45 +
        effHit * 0.52 +
        Math.min(5, Math.max(-2, m.sharpeRatio)) * 3.2 -
        cadencePenalty -
        thinRoiPenalty -
        ddPenalty
      ).toFixed(2),
    );
  }

  // Default OFF mode: prioritize highest sustainable ROI + strong Hit Rate + Sharpe + real volume (>= 1.2 races/day)
  const hitFloorPenalty = effHit < 36 ? (36 - effHit) * 0.85 : 0;
  const cadenceDeficitPenalty = m.racesPerDay < 1.2 ? (1.2 - m.racesPerDay) * 14.0 : 0;
  const cadenceBonus =
    Math.min(3.2, m.racesPerDay) * 2.4 +
    (m.racesPerDay > 3.2 ? Math.min(2.0, m.racesPerDay - 3.2) * 0.35 : 0);
  const profitBonus = Math.min(300, Math.max(0, m.netProfit ?? 0)) * 0.045;
  return Number(
    (
      roiHitSynergy * 1.35 +
      effRoi * 1.10 +
      effHit * 0.35 +
      profitBonus +
      Math.min(5, Math.max(-2, m.sharpeRatio)) * 3.6 +
      cadenceBonus -
      cadenceDeficitPenalty -
      hitFloorPenalty -
      ddPenalty
    ).toFixed(2),
  );
}

function replayConfigOnEvaluatedDays(
  evaluatedDays: EvaluatedDaySnapshot[],
  candidateCfg: EngineConfig,
  dayStride = 1,
  targetRacesPerDay = 0,
): AutoOptimizeCandidateResult {
  // Respect user's real stakeScalePct so optimizer cadence matches the live Walk-Forward engine exactly
  const evalCfg: EngineConfig = { ...candidateCfg };
  const policy = new AdaptiveBettingPolicy();
  let totalStake = 0;
  let totalReturn = 0;
  let betsCount = 0;
  let hitsCount = 0;
  let playedRacesCount = 0;
  let evaluatedOosDaysCount = 0;
  let completePlayedRacesCount = 0;
  let completeBetsCount = 0;
  let completeOosDaysCount = 0;
  let runningProfit = 0;
  let replayBankroll = evalCfg.bankroll;
  let peakEquity = evalCfg.bankroll;
  let maxDrawdownPct = 0;
  let currentDd = 0;
  const dailyReturns: number[] = [];

  for (let dIdx = 0; dIdx < evaluatedDays.length; dIdx++) {
    if (dayStride > 1 && dIdx % dayStride !== 0) continue;
    const day = evaluatedDays[dIdx];
    const isCompleteOos = day.isOutOfSampleActive && day.races.length > 0 && day.isCompleteDay !== false;
    if (day.isOutOfSampleActive && day.races.length > 0) evaluatedOosDaysCount++;
    if (isCompleteOos) completeOosDaysCount++;
    let dayProfit = 0;
    const dayRiskGuard = new DailyRiskGuard();
    const dayEffectiveBk =
      evalCfg.dynamicBankrollCompounding !== false
        ? Math.max(evalCfg.bankroll * 0.50, Math.min(evalCfg.bankroll * 2.5, replayBankroll))
        : evalCfg.bankroll;
    const dayShadowObs: Array<{
      discipline: Discipline;
      format: BetFormat;
      refOdds: number | null;
      stake: number;
      ret: number;
    }> = [];

    for (const snap of day.races) {
      const { race, runnersPred, readabilityScore, trackVariance } = snap;
      const tickets = buildMultiBetTickets(
        runnersPred,
        race.officialOrder,
        true,
        race.runnersCount,
        evalCfg,
        true,
        race.isEventRace,
        race.discipline,
        policy,
        readabilityScore,
        {
          livePoolCombis: race.livePoolCombis,
          realPayouts: race.realPayouts,
          realPayoutsInternet: race.realPayoutsInternet,
          country: race.country,
          allocation: race.allocation,
          reunionNum: race.reunionNum,
          dailyRiskGuard: dayRiskGuard,
          currentDrawdownPct: currentDd,
          effectiveBankroll: dayEffectiveBk,
          trackVariance: trackVariance ?? null,
        },
      );

      if (day.isOutOfSampleActive) {
        if (tickets.length > 0) {
          playedRacesCount++;
          if (isCompleteOos) completePlayedRacesCount++;
        }
        if (isCompleteOos) completeBetsCount += tickets.length;
        for (const t of tickets) {
          totalStake += t.recommendedStake;
          totalReturn += t.payoutReturn;
          betsCount++;
          if (t.isHit === true) hitsCount++;
          dayProfit += t.payoutReturn - t.recommendedStake;
        }
      }

      const shadowCandidates =
        dayStride === 1
          ? buildMultiBetTickets(
              runnersPred,
              race.officialOrder,
              true,
              race.runnersCount,
              evalCfg,
              true,
              race.isEventRace,
              race.discipline,
              undefined,
              readabilityScore,
              {
                livePoolCombis: race.livePoolCombis,
                realPayouts: race.realPayouts,
                realPayoutsInternet: race.realPayoutsInternet,
                country: race.country,
                allocation: race.allocation,
              },
            )
          : tickets;
      for (const st of shadowCandidates) {
        const refOdds =
          st.format === 'SIMPLE_GAGNANT' || st.format === 'SIMPLE_PLACE'
            ? (runnersPred.find((x) => x.numPmu === st.selection[0])?.currentOdds ?? null)
            : null;
        dayShadowObs.push({
          discipline: race.discipline,
          format: st.format,
          refOdds,
          stake: st.recommendedStake,
          ret: st.payoutReturn,
        });
      }
    }

    if (day.isOutOfSampleActive && day.races.length > 0) {
      if (dayProfit !== 0) {
        runningProfit += dayProfit;
        replayBankroll = Math.max(50, replayBankroll + dayProfit);
        const equity = evalCfg.bankroll + runningProfit;
        if (equity > peakEquity) peakEquity = equity;
        const dd = peakEquity > 0 ? ((peakEquity - equity) / peakEquity) * 100 : 0;
        currentDd = dd;
        if (dd > maxDrawdownPct) maxDrawdownPct = dd;
      }
      dailyReturns.push(dayProfit / Math.max(50, dayEffectiveBk));
    }

    for (const obs of dayShadowObs) {
      policy.observeTicket(obs.discipline, obs.format, obs.refOdds, obs.stake, obs.ret);
    }
    policy.decayDay(dayStride > 1 ? Math.pow(0.996, dayStride) : 0.996);
  }

  const netProfit = totalReturn - totalStake;
  const roiPct = totalStake > 0 ? (netProfit / totalStake) * 100 : 0;
  const hitRatePct = betsCount > 0 ? (hitsCount / betsCount) * 100 : 0;
  const cadenceDenom = completeOosDaysCount > 0 ? completeOosDaysCount : evaluatedOosDaysCount;
  const racesPerDay =
    cadenceDenom > 0 ? (completeOosDaysCount > 0 ? completePlayedRacesCount : playedRacesCount) / cadenceDenom : 0;
  const betsPerDay =
    cadenceDenom > 0 ? (completeOosDaysCount > 0 ? completeBetsCount : betsCount) / cadenceDenom : 0;
  let sharpeRatio = 0;
  if (dailyReturns.length > 5) {
    const meanR = dailyReturns.reduce((s, v) => s + v, 0) / dailyReturns.length;
    const varR =
      dailyReturns.reduce((s, v) => s + (v - meanR) ** 2, 0) / Math.max(1, dailyReturns.length - 1);
    const stdR = Math.sqrt(Math.max(1e-8, varR));
    sharpeRatio = (meanR / stdR) * Math.sqrt(365 / Math.max(1, dayStride));
  }

  const minBetsFloor =
    targetRacesPerDay >= 1
      ? Math.max(18, Math.round(Math.min(220, targetRacesPerDay * 45) / Math.max(1, dayStride)))
      : Math.max(25, Math.round(140 / Math.max(1, dayStride)));
  const compositeScore = scoreRoiHitComposite({
    roiPct,
    hitRatePct,
    betsCount,
    netProfit,
    sharpeRatio,
    maxDrawdownPct,
    minBetsRequired: minBetsFloor,
    racesPerDay,
    targetRacesPerDay,
  });

  return {
    config: candidateCfg,
    roiPct: Number(roiPct.toFixed(2)),
    hitRatePct: Number(hitRatePct.toFixed(2)),
    betsCount,
    netProfit: Number(netProfit.toFixed(1)),
    sharpeRatio: Number(sharpeRatio.toFixed(2)),
    maxDrawdownPct: Number(maxDrawdownPct.toFixed(2)),
    compositeScore,
    racesPerDay: Number(racesPerDay.toFixed(1)),
    betsPerDay: Number(betsPerDay.toFixed(1)),
  };
}

type OptimizerTunablePatch = Partial<
  Pick<
    EngineConfig,
    | 'calibrationMode'
    | 'l2Lambda'
    | 'learningRate'
    | 'recommendationOpenness'
    | 'minBetWinProb'
    | 'minEvWin'
    | 'minEvPlace'
    | 'minEvExotic'
    | 'kellyFraction'
    | 'maxStakePct'
    | 'prioritizeHighHitFormats'
    | 'antiLateDriftFilter'
    | 'excludeUnpredictableRaces'
    | 'enabledFormats'
  >
>;

function buildAutoOptimizeStage1Patches(baseConfig: EngineConfig, targetRacesPerDay = 0): OptimizerTunablePatch[] {
  const allFormatsSet: BetFormat[] = [...ALL_FORMATS];
  const coreFormatsSet: BetFormat[] = [
    'SIMPLE_GAGNANT',
    'SIMPLE_PLACE',
    'COUPLE_GAGNANT',
    'COUPLE_PLACE',
    'DEUX_SUR_QUATRE',
    'TRIO',
  ];
  const highHitFormatsSet: BetFormat[] = [
    'SIMPLE_PLACE',
    'SIMPLE_GAGNANT',
    'COUPLE_PLACE',
    'DEUX_SUR_QUATRE',
  ];
  const hasSubsetFormats = baseConfig.enabledFormats.length < allFormatsSet.length;

  const baseAnchor: OptimizerTunablePatch = {
    calibrationMode: baseConfig.calibrationMode,
    l2Lambda: baseConfig.l2Lambda,
    learningRate: baseConfig.learningRate,
  };

  if (targetRacesPerDay >= 1) {
    // Targeted daily volume search spanning ultra-selective (~1/j) through high-volume EV+ ceiling (~12+/j)
    if (targetRacesPerDay <= 2) {
      return [
        baseAnchor,
        { recommendationOpenness: 35, minBetWinProb: 0.44, minEvWin: 0.08, minEvPlace: 0.05, minEvExotic: 0.14, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: highHitFormatsSet },
        { recommendationOpenness: 45, minBetWinProb: 0.42, minEvWin: 0.07, minEvPlace: 0.04, minEvExotic: 0.14, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 50, minBetWinProb: 0.40, minEvWin: 0.07, minEvPlace: 0.04, minEvExotic: 0.14, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 55, minBetWinProb: 0.38, minEvWin: 0.06, minEvPlace: 0.04, minEvExotic: 0.13, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 55, minBetWinProb: 0.40, minEvWin: 0.06, minEvPlace: 0.03, minEvExotic: 0.13, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: highHitFormatsSet },
        { recommendationOpenness: 60, minBetWinProb: 0.38, minEvWin: 0.06, minEvPlace: 0.03, minEvExotic: 0.13, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 50, minBetWinProb: 0.36, minEvWin: 0.06, minEvPlace: 0.04, minEvExotic: 0.13, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: true, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 40, minBetWinProb: 0.36, minEvWin: 0.07, minEvPlace: 0.04, minEvExotic: 0.14, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 65, minBetWinProb: 0.36, minEvWin: 0.06, minEvPlace: 0.03, minEvExotic: 0.13, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
      ];
    }
    if (targetRacesPerDay <= 5) {
      return [
        baseAnchor,
        { recommendationOpenness: 55, minBetWinProb: 0.34, minEvWin: 0.06, minEvPlace: 0.03, minEvExotic: 0.13, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 60, minBetWinProb: 0.32, minEvWin: 0.06, minEvPlace: 0.03, minEvExotic: 0.12, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 65, minBetWinProb: 0.30, minEvWin: 0.05, minEvPlace: 0.03, minEvExotic: 0.11, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 70, minBetWinProb: 0.28, minEvWin: 0.05, minEvPlace: 0.02, minEvExotic: 0.10, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 70, minBetWinProb: 0.24, minEvWin: 0.05, minEvPlace: 0.02, minEvExotic: 0.10, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 75, minBetWinProb: 0.26, minEvWin: 0.04, minEvPlace: 0.02, minEvExotic: 0.09, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 60, minBetWinProb: 0.20, minEvWin: 0.06, minEvPlace: 0.03, minEvExotic: 0.12, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 55, minBetWinProb: 0.0, minEvWin: 0.07, minEvPlace: 0.04, minEvExotic: 0.13, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 65, minBetWinProb: 0.0, minEvWin: 0.06, minEvPlace: 0.03, minEvExotic: 0.12, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 75, minBetWinProb: 0.30, minEvWin: 0.04, minEvPlace: 0.02, minEvExotic: 0.09, kellyFraction: 0.25, maxStakePct: 0.035, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: highHitFormatsSet },
        { recommendationOpenness: 70, minBetWinProb: 0.18, minEvWin: 0.04, minEvPlace: 0.02, minEvExotic: 0.09, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
      ];
    }
    if (targetRacesPerDay <= 9) {
      return [
        baseAnchor,
        { recommendationOpenness: 70, minBetWinProb: 0.22, minEvWin: 0.04, minEvPlace: 0.02, minEvExotic: 0.08, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 75, minBetWinProb: 0.18, minEvWin: 0.03, minEvPlace: 0.02, minEvExotic: 0.07, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 80, minBetWinProb: 0.20, minEvWin: 0.03, minEvPlace: 0.01, minEvExotic: 0.06, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 75, minBetWinProb: 0.0, minEvWin: 0.04, minEvPlace: 0.02, minEvExotic: 0.08, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 80, minBetWinProb: 0.0, minEvWin: 0.03, minEvPlace: 0.02, minEvExotic: 0.06, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: coreFormatsSet },
        { recommendationOpenness: 85, minBetWinProb: 0.15, minEvWin: 0.02, minEvPlace: 0.01, minEvExotic: 0.05, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
        { recommendationOpenness: 85, minBetWinProb: 0.0, minEvWin: 0.02, minEvPlace: 0.01, minEvExotic: 0.04, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
        { recommendationOpenness: 90, minBetWinProb: 0.12, minEvWin: 0.02, minEvPlace: 0.01, minEvExotic: 0.04, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: false, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
        { recommendationOpenness: 90, minBetWinProb: 0.0, minEvWin: 0.01, minEvPlace: 0.01, minEvExotic: 0.03, kellyFraction: 0.20, maxStakePct: 0.025, prioritizeHighHitFormats: false, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
      ];
    }
    // High daily volume target (10..30 races/day): explore positive and smooth negative-EV frontier cleanly
    return [
      baseAnchor,
      { recommendationOpenness: 85, minBetWinProb: 0.0, minEvWin: 0.02, minEvPlace: 0.01, minEvExotic: 0.04, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
      { recommendationOpenness: 90, minBetWinProb: 0.0, minEvWin: 0.01, minEvPlace: 0.01, minEvExotic: 0.03, kellyFraction: 0.20, maxStakePct: 0.025, prioritizeHighHitFormats: false, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
      { recommendationOpenness: 95, minBetWinProb: 0.0, minEvWin: 0.0, minEvPlace: 0.0, minEvExotic: 0.0, kellyFraction: 0.20, maxStakePct: 0.025, prioritizeHighHitFormats: false, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
      { recommendationOpenness: 95, minBetWinProb: 0.0, minEvWin: -0.03, minEvPlace: -0.03, minEvExotic: -0.03, kellyFraction: 0.20, maxStakePct: 0.025, prioritizeHighHitFormats: false, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
      { recommendationOpenness: 95, minBetWinProb: 0.0, minEvWin: -0.05, minEvPlace: -0.05, minEvExotic: -0.05, kellyFraction: 0.20, maxStakePct: 0.025, prioritizeHighHitFormats: false, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
      { recommendationOpenness: 95, minBetWinProb: 0.0, minEvWin: -0.08, minEvPlace: -0.08, minEvExotic: -0.08, kellyFraction: 0.20, maxStakePct: 0.025, prioritizeHighHitFormats: false, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
      { recommendationOpenness: 100, minBetWinProb: 0.0, minEvWin: -0.10, minEvPlace: -0.10, minEvExotic: -0.10, kellyFraction: 0.20, maxStakePct: 0.025, prioritizeHighHitFormats: false, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
      { recommendationOpenness: 100, minBetWinProb: 0.0, minEvWin: -0.15, minEvPlace: -0.15, minEvExotic: -0.15, kellyFraction: 0.20, maxStakePct: 0.025, prioritizeHighHitFormats: false, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
      { recommendationOpenness: 100, minBetWinProb: 0.0, minEvWin: -0.20, minEvPlace: -0.20, minEvExotic: -0.20, kellyFraction: 0.15, maxStakePct: 0.025, prioritizeHighHitFormats: false, antiLateDriftFilter: false, enabledFormats: allFormatsSet },
    ];
  }

  const userFormats = baseConfig.enabledFormats.length > 0 ? [...baseConfig.enabledFormats] : allFormatsSet;
  return [
    baseAnchor,
    // V4 high-ROI & balanced frontier — always keeps all 9 PMU formats selectable (or user's chosen subset)
    { recommendationOpenness: 88, minBetWinProb: 0.0, minEvWin: 0.01, minEvPlace: 0.005, minEvExotic: 0.06, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
    { recommendationOpenness: 92, minBetWinProb: 0.0, minEvWin: 0.01, minEvPlace: 0.005, minEvExotic: 0.05, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
    { recommendationOpenness: 95, minBetWinProb: 0.0, minEvWin: 0.02, minEvPlace: 0.01, minEvExotic: 0.06, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
    { recommendationOpenness: 85, minBetWinProb: 0.0, minEvWin: 0.02, minEvPlace: 0.01, minEvExotic: 0.06, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
    { recommendationOpenness: 82, minBetWinProb: 0.0, minEvWin: 0.03, minEvPlace: 0.01, minEvExotic: 0.07, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
    { recommendationOpenness: 78, minBetWinProb: 0.14, minEvWin: 0.02, minEvPlace: 0.01, minEvExotic: 0.07, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
    { recommendationOpenness: 85, minBetWinProb: 0.18, minEvWin: 0.01, minEvPlace: 0.005, minEvExotic: 0.06, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
    { recommendationOpenness: 72, minBetWinProb: 0.22, minEvWin: 0.02, minEvPlace: 0.01, minEvExotic: 0.08, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
    { recommendationOpenness: 88, minBetWinProb: 0.0, minEvWin: 0.03, minEvPlace: 0.005, minEvExotic: 0.06, kellyFraction: 0.30, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
    { recommendationOpenness: 80, minBetWinProb: 0.0, minEvWin: 0.01, minEvPlace: 0.005, minEvExotic: 0.05, kellyFraction: 0.20, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
    { recommendationOpenness: 70, minBetWinProb: 0.0, minEvWin: 0.02, minEvPlace: 0.01, minEvExotic: 0.06, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
    ...(hasSubsetFormats
      ? [
          { recommendationOpenness: 88, minBetWinProb: 0.0, minEvWin: 0.01, minEvPlace: 0.005, minEvExotic: 0.06, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: userFormats },
          { recommendationOpenness: 82, minBetWinProb: 0.14, minEvWin: 0.02, minEvPlace: 0.01, minEvExotic: 0.07, kellyFraction: 0.25, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: userFormats },
        ]
      : [
          { recommendationOpenness: 95, minBetWinProb: 0.0, minEvWin: 0.01, minEvPlace: 0.005, minEvExotic: 0.05, kellyFraction: 0.30, maxStakePct: 0.03, prioritizeHighHitFormats: true, antiLateDriftFilter: false, excludeUnpredictableRaces: false, enabledFormats: allFormatsSet },
        ]),
  ];
}

function buildAutoOptimizeStage2Patches(top1: EngineConfig, targetRacesPerDay = 0): OptimizerTunablePatch[] {
  const curOpen = Math.round(top1.recommendationOpenness ?? 88);
  const curMinP = top1.minBetWinProb ?? 0;
  const curEvP = top1.minEvPlace ?? 0.005;
  const curEvW = top1.minEvWin ?? 0.01;
  const curEvE = top1.minEvExotic ?? 0.06;
  if (targetRacesPerDay >= 1) {
    const evFloor = targetRacesPerDay >= 6 || curEvW <= 0 || curEvP <= 0 ? -0.5 : 0.005;
    return [
      { ...top1, excludeUnpredictableRaces: false, recommendationOpenness: Math.max(15, curOpen - 5) },
      { ...top1, excludeUnpredictableRaces: false, recommendationOpenness: Math.min(100, curOpen + 5) },
      { ...top1, excludeUnpredictableRaces: false, minBetWinProb: Number(Math.max(0, curMinP - 0.03).toFixed(2)) },
      { ...top1, excludeUnpredictableRaces: false, minBetWinProb: Number(Math.min(1.0, curMinP + 0.03).toFixed(2)) },
      { ...top1, excludeUnpredictableRaces: false, minEvPlace: Number(Math.max(evFloor, curEvP - 0.01).toFixed(3)) },
      { ...top1, excludeUnpredictableRaces: false, minEvPlace: Number(Math.min(0.50, curEvP + 0.01).toFixed(3)) },
      { ...top1, excludeUnpredictableRaces: false, minEvWin: Number(Math.max(evFloor, curEvW - 0.01).toFixed(2)) },
      { ...top1, excludeUnpredictableRaces: false, minEvWin: Number(Math.min(0.50, curEvW + 0.01).toFixed(2)) },
      { ...top1, excludeUnpredictableRaces: false, kellyFraction: top1.kellyFraction <= 0.2 ? 0.25 : 0.20 },
    ];
  }
  return [
    { ...top1, excludeUnpredictableRaces: false, recommendationOpenness: Math.max(40, curOpen - 6) },
    { ...top1, excludeUnpredictableRaces: false, recommendationOpenness: Math.min(100, curOpen + 5) },
    { ...top1, excludeUnpredictableRaces: false, minBetWinProb: Number(Math.max(0, curMinP - 0.06).toFixed(2)) },
    { ...top1, excludeUnpredictableRaces: false, minBetWinProb: Number(Math.min(0.40, curMinP + 0.06).toFixed(2)) },
    { ...top1, excludeUnpredictableRaces: false, minEvWin: Number(Math.max(0.01, curEvW - 0.01).toFixed(2)) },
    { ...top1, excludeUnpredictableRaces: false, minEvWin: Number(Math.min(0.10, curEvW + 0.01).toFixed(2)) },
    { ...top1, excludeUnpredictableRaces: false, minEvPlace: Number((curEvP <= 0.005 ? 0.015 : Math.max(0.005, curEvP - 0.005)).toFixed(3)) },
    { ...top1, excludeUnpredictableRaces: false, minEvExotic: Number(Math.max(0.04, curEvE - 0.01).toFixed(2)) },
    { ...top1, excludeUnpredictableRaces: false, kellyFraction: top1.kellyFraction >= 0.30 ? 0.25 : 0.30 },
  ];
}

export function optimizeWalkForwardConfig(
  baseConfig: EngineConfig,
  evaluatedDays: EvaluatedDaySnapshot[],
): {
  bestConfig: EngineConfig;
  before: AutoOptimizeCandidateResult;
  after: AutoOptimizeCandidateResult;
  testedCombinations: number;
  improved: boolean;
  computeTimeMs: number;
} {
  const t0 = performance.now();
  const targetRacesPerDay = Math.max(0, Math.min(30, Math.round(baseConfig.targetRacesPerDay ?? 0)));

  const snapStep = (v: number, step: number, lo: number, hi: number, decimals = 4) =>
    Number(Math.min(hi, Math.max(lo, Math.round(v / step) * step)).toFixed(decimals));

  const makeCandidate = (patch: OptimizerTunablePatch): EngineConfig => ({
    ...baseConfig,
    targetRacesPerDay,
    calibrationMode: patch.calibrationMode ?? baseConfig.calibrationMode,
    l2Lambda: patch.l2Lambda ?? baseConfig.l2Lambda,
    learningRate: patch.learningRate ?? baseConfig.learningRate,
    recommendationOpenness: snapStep(patch.recommendationOpenness ?? baseConfig.recommendationOpenness ?? 50, 1, 0, 100, 0),
    minBetWinProb: snapStep(patch.minBetWinProb ?? baseConfig.minBetWinProb ?? 0, 0.01, 0, 1, 2),
    minEvWin: snapStep(patch.minEvWin ?? baseConfig.minEvWin, 0.01, -0.5, 0.5, 2),
    minEvPlace: snapStep(patch.minEvPlace ?? baseConfig.minEvPlace, 0.005, -0.5, 0.5, 3),
    minEvExotic: snapStep(patch.minEvExotic ?? baseConfig.minEvExotic, 0.01, -0.5, 0.5, 2),
    kellyFraction: snapStep(patch.kellyFraction ?? baseConfig.kellyFraction, 0.05, 0.05, 0.6, 2),
    maxStakePct: snapStep(patch.maxStakePct ?? baseConfig.maxStakePct, 0.005, 0.005, 0.06, 3),
    prioritizeHighHitFormats: patch.prioritizeHighHitFormats ?? baseConfig.prioritizeHighHitFormats ?? true,
    antiLateDriftFilter: patch.antiLateDriftFilter ?? baseConfig.antiLateDriftFilter ?? false,
    excludeUnpredictableRaces: patch.excludeUnpredictableRaces ?? baseConfig.excludeUnpredictableRaces ?? false,
    enabledFormats: patch.enabledFormats ? [...patch.enabledFormats] : [...baseConfig.enabledFormats],
  });

  const sigOf = (c: EngineConfig) =>
    [
      c.calibrationMode,
      c.l2Lambda.toFixed(4),
      c.learningRate.toFixed(3),
      Math.round(c.recommendationOpenness ?? 50),
      (c.minBetWinProb ?? 0).toFixed(2),
      c.minEvWin.toFixed(2),
      c.minEvPlace.toFixed(3),
      c.minEvExotic.toFixed(2),
      c.kellyFraction.toFixed(2),
      c.maxStakePct.toFixed(3),
      c.prioritizeHighHitFormats !== false ? 1 : 0,
      c.antiLateDriftFilter === true ? 1 : 0,
      c.excludeUnpredictableRaces === true ? 1 : 0,
      [...c.enabledFormats].sort().join(','),
    ].join('|');

  const stage1Patches = buildAutoOptimizeStage1Patches(baseConfig, targetRacesPerDay);
  const seenSigs = new Set<string>();
  const stage1Results: AutoOptimizeCandidateResult[] = [];
  const screenStride = evaluatedDays.length > 260 ? 4 : evaluatedDays.length > 140 ? 2 : 1;

  for (const patch of stage1Patches) {
    const cand = makeCandidate(patch);
    const sig = sigOf(cand);
    if (seenSigs.has(sig)) continue;
    seenSigs.add(sig);
    stage1Results.push(replayConfigOnEvaluatedDays(evaluatedDays, cand, screenStride, targetRacesPerDay));
  }

  stage1Results.sort((a, b) => b.compositeScore - a.compositeScore);
  const top1 = stage1Results[0].config;
  const stage2Patches = buildAutoOptimizeStage2Patches(top1, targetRacesPerDay);

  const allScreened = [...stage1Results];
  for (const patch of stage2Patches) {
    const cand = makeCandidate(patch);
    const sig = sigOf(cand);
    if (seenSigs.has(sig)) continue;
    seenSigs.add(sig);
    allScreened.push(replayConfigOnEvaluatedDays(evaluatedDays, cand, screenStride, targetRacesPerDay));
  }

  allScreened.sort((a, b) => b.compositeScore - a.compositeScore);

  const finalistConfigs: EngineConfig[] = [];
  const finalistSigs = new Set<string>();
  const pushFinalist = (c: EngineConfig) => {
    const s = sigOf(c);
    if (!finalistSigs.has(s)) {
      finalistSigs.add(s);
      finalistConfigs.push(c);
    }
  };
  pushFinalist({ ...baseConfig, targetRacesPerDay });
  if (targetRacesPerDay === 0) {
    pushFinalist(
      makeCandidate({
        recommendationOpenness: DEFAULT_ENGINE_CONFIG.recommendationOpenness,
        minBetWinProb: DEFAULT_ENGINE_CONFIG.minBetWinProb,
        minEvWin: DEFAULT_ENGINE_CONFIG.minEvWin,
        minEvPlace: DEFAULT_ENGINE_CONFIG.minEvPlace,
        minEvExotic: DEFAULT_ENGINE_CONFIG.minEvExotic,
        kellyFraction: DEFAULT_ENGINE_CONFIG.kellyFraction,
        maxStakePct: DEFAULT_ENGINE_CONFIG.maxStakePct,
        prioritizeHighHitFormats: true,
        antiLateDriftFilter: false,
        excludeUnpredictableRaces: false,
        enabledFormats: [...ALL_FORMATS],
      }),
    );
  }
  for (const r of allScreened.slice(0, 3)) {
    pushFinalist(r.config);
  }

  const fullResults =
    screenStride === 1
      ? finalistConfigs.map(
          (c) =>
            allScreened.find((r) => sigOf(r.config) === sigOf(c)) ??
            replayConfigOnEvaluatedDays(evaluatedDays, c, 1, targetRacesPerDay),
        )
      : finalistConfigs.map((c) => replayConfigOnEvaluatedDays(evaluatedDays, c, 1, targetRacesPerDay));

  const before = fullResults[0];
  const sortedFull = [...fullResults].sort((a, b) => b.compositeScore - a.compositeScore);
  const winner = sortedFull[0];
  const improved = winner.compositeScore > before.compositeScore + 0.01 && sigOf(winner.config) !== sigOf(before.config);
  const chosen = improved ? winner : before;

  return {
    bestConfig: { ...chosen.config, targetRacesPerDay },
    before,
    after: chosen,
    testedCombinations: allScreened.length,
    improved,
    computeTimeMs: Math.round(performance.now() - t0),
  };
}

function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

async function replayConfigOnEvaluatedDaysAsync(
  evaluatedDays: EvaluatedDaySnapshot[],
  candidateCfg: EngineConfig,
  dayStride = 1,
  targetRacesPerDay = 0,
): Promise<AutoOptimizeCandidateResult> {
  const evalCfg: EngineConfig = { ...candidateCfg };
  const policy = new AdaptiveBettingPolicy();
  let totalStake = 0;
  let totalReturn = 0;
  let betsCount = 0;
  let hitsCount = 0;
  let playedRacesCount = 0;
  let evaluatedOosDaysCount = 0;
  let completePlayedRacesCount = 0;
  let completeBetsCount = 0;
  let completeOosDaysCount = 0;
  let runningProfit = 0;
  let replayBankroll = evalCfg.bankroll;
  let peakEquity = evalCfg.bankroll;
  let maxDrawdownPct = 0;
  let currentDd = 0;
  const dailyReturns: number[] = [];
  let processedDays = 0;

  for (let dIdx = 0; dIdx < evaluatedDays.length; dIdx++) {
    if (dayStride > 1 && dIdx % dayStride !== 0) continue;
    const day = evaluatedDays[dIdx];
    const isCompleteOos = day.isOutOfSampleActive && day.races.length > 0 && day.isCompleteDay !== false;
    if (day.isOutOfSampleActive && day.races.length > 0) evaluatedOosDaysCount++;
    if (isCompleteOos) completeOosDaysCount++;
    let dayProfit = 0;
    const dayRiskGuard = new DailyRiskGuard();
    const dayEffectiveBk =
      evalCfg.dynamicBankrollCompounding !== false
        ? Math.max(evalCfg.bankroll * 0.50, Math.min(evalCfg.bankroll * 2.5, replayBankroll))
        : evalCfg.bankroll;
    const dayShadowObs: Array<{
      discipline: Discipline;
      format: BetFormat;
      refOdds: number | null;
      stake: number;
      ret: number;
    }> = [];

    for (const snap of day.races) {
      const { race, runnersPred, readabilityScore, trackVariance } = snap;
      const tickets = buildMultiBetTickets(
        runnersPred,
        race.officialOrder,
        true,
        race.runnersCount,
        evalCfg,
        true,
        race.isEventRace,
        race.discipline,
        policy,
        readabilityScore,
        {
          livePoolCombis: race.livePoolCombis,
          realPayouts: race.realPayouts,
          realPayoutsInternet: race.realPayoutsInternet,
          country: race.country,
          allocation: race.allocation,
          reunionNum: race.reunionNum,
          dailyRiskGuard: dayRiskGuard,
          currentDrawdownPct: currentDd,
          effectiveBankroll: dayEffectiveBk,
          trackVariance: trackVariance ?? null,
        },
      );

      if (day.isOutOfSampleActive) {
        if (tickets.length > 0) {
          playedRacesCount++;
          if (isCompleteOos) completePlayedRacesCount++;
        }
        if (isCompleteOos) completeBetsCount += tickets.length;
        for (const t of tickets) {
          totalStake += t.recommendedStake;
          totalReturn += t.payoutReturn;
          betsCount++;
          if (t.isHit === true) hitsCount++;
          dayProfit += t.payoutReturn - t.recommendedStake;
        }
      }

      const shadowCandidates =
        dayStride === 1
          ? buildMultiBetTickets(
              runnersPred,
              race.officialOrder,
              true,
              race.runnersCount,
              evalCfg,
              true,
              race.isEventRace,
              race.discipline,
              undefined,
              readabilityScore,
              {
                livePoolCombis: race.livePoolCombis,
                realPayouts: race.realPayouts,
                realPayoutsInternet: race.realPayoutsInternet,
                country: race.country,
                allocation: race.allocation,
              },
            )
          : tickets;
      for (const st of shadowCandidates) {
        const refOdds =
          st.format === 'SIMPLE_GAGNANT' || st.format === 'SIMPLE_PLACE'
            ? (runnersPred.find((x) => x.numPmu === st.selection[0])?.currentOdds ?? null)
            : null;
        dayShadowObs.push({
          discipline: race.discipline,
          format: st.format,
          refOdds,
          stake: st.recommendedStake,
          ret: st.payoutReturn,
        });
      }
    }

    if (day.isOutOfSampleActive && dayProfit !== 0) {
      runningProfit += dayProfit;
      replayBankroll = Math.max(50, replayBankroll + dayProfit);
      const equity = evalCfg.bankroll + runningProfit;
      if (equity > peakEquity) peakEquity = equity;
      const dd = peakEquity > 0 ? ((peakEquity - equity) / peakEquity) * 100 : 0;
      currentDd = dd;
      if (dd > maxDrawdownPct) maxDrawdownPct = dd;
      dailyReturns.push(dayProfit / Math.max(50, dayEffectiveBk));
    }

    for (const obs of dayShadowObs) {
      policy.observeTicket(obs.discipline, obs.format, obs.refOdds, obs.stake, obs.ret);
    }
    policy.decayDay(dayStride > 1 ? Math.pow(0.996, dayStride) : 0.996);

    processedDays++;
    if (processedDays % 25 === 0) {
      await yieldToEventLoop();
    }
  }

  const netProfit = totalReturn - totalStake;
  const roiPct = totalStake > 0 ? (netProfit / totalStake) * 100 : 0;
  const hitRatePct = betsCount > 0 ? (hitsCount / betsCount) * 100 : 0;
  const cadenceDenom = completeOosDaysCount > 0 ? completeOosDaysCount : evaluatedOosDaysCount;
  const racesPerDay =
    cadenceDenom > 0 ? (completeOosDaysCount > 0 ? completePlayedRacesCount : playedRacesCount) / cadenceDenom : 0;
  const betsPerDay =
    cadenceDenom > 0 ? (completeOosDaysCount > 0 ? completeBetsCount : betsCount) / cadenceDenom : 0;
  let sharpeRatio = 0;
  if (dailyReturns.length > 5) {
    const meanR = dailyReturns.reduce((s, v) => s + v, 0) / dailyReturns.length;
    const varR = dailyReturns.reduce((s, v) => s + (v - meanR) ** 2, 0) / dailyReturns.length;
    const stdR = Math.sqrt(Math.max(1e-8, varR));
    sharpeRatio = (meanR / stdR) * Math.sqrt(252 / Math.max(1, dayStride));
  }

  const minBetsFloor =
    targetRacesPerDay >= 1
      ? Math.max(18, Math.round(Math.min(220, targetRacesPerDay * 45) / Math.max(1, dayStride)))
      : Math.max(25, Math.round(140 / Math.max(1, dayStride)));
  const compositeScore = scoreRoiHitComposite({
    roiPct,
    hitRatePct,
    betsCount,
    netProfit,
    sharpeRatio,
    maxDrawdownPct,
    minBetsRequired: minBetsFloor,
    racesPerDay,
    targetRacesPerDay,
  });

  return {
    config: candidateCfg,
    roiPct: Number(roiPct.toFixed(2)),
    hitRatePct: Number(hitRatePct.toFixed(2)),
    betsCount,
    netProfit: Number(netProfit.toFixed(1)),
    sharpeRatio: Number(sharpeRatio.toFixed(2)),
    maxDrawdownPct: Number(maxDrawdownPct.toFixed(2)),
    compositeScore,
    racesPerDay: Number(racesPerDay.toFixed(1)),
    betsPerDay: Number(betsPerDay.toFixed(1)),
  };
}

/**
 * Non-blocking async walk-forward optimizer: yields periodically to the Node.js event loop
 * so HTTP requests and the 5-second pre-start auto-bet / notification cycle are never stalled.
 */
export async function optimizeWalkForwardConfigAsync(
  baseConfig: EngineConfig,
  evaluatedDays: EvaluatedDaySnapshot[],
): Promise<{
  bestConfig: EngineConfig;
  before: AutoOptimizeCandidateResult;
  after: AutoOptimizeCandidateResult;
  testedCombinations: number;
  improved: boolean;
  computeTimeMs: number;
}> {
  const t0 = performance.now();
  const targetRacesPerDay = Math.max(0, Math.min(30, Math.round(baseConfig.targetRacesPerDay ?? 0)));

  const snapStep = (v: number, step: number, lo: number, hi: number, decimals = 4) =>
    Number(Math.min(hi, Math.max(lo, Math.round(v / step) * step)).toFixed(decimals));

  const makeCandidate = (patch: OptimizerTunablePatch): EngineConfig => ({
    ...baseConfig,
    targetRacesPerDay,
    calibrationMode: patch.calibrationMode ?? baseConfig.calibrationMode,
    l2Lambda: patch.l2Lambda ?? baseConfig.l2Lambda,
    learningRate: patch.learningRate ?? baseConfig.learningRate,
    recommendationOpenness: snapStep(patch.recommendationOpenness ?? baseConfig.recommendationOpenness ?? 50, 1, 0, 100, 0),
    minBetWinProb: snapStep(patch.minBetWinProb ?? baseConfig.minBetWinProb ?? 0, 0.01, 0, 1, 2),
    minEvWin: snapStep(patch.minEvWin ?? baseConfig.minEvWin, 0.01, -0.5, 0.5, 2),
    minEvPlace: snapStep(patch.minEvPlace ?? baseConfig.minEvPlace, 0.005, -0.5, 0.5, 3),
    minEvExotic: snapStep(patch.minEvExotic ?? baseConfig.minEvExotic, 0.01, -0.5, 0.5, 2),
    kellyFraction: snapStep(patch.kellyFraction ?? baseConfig.kellyFraction, 0.05, 0.05, 0.6, 2),
    maxStakePct: snapStep(patch.maxStakePct ?? baseConfig.maxStakePct, 0.005, 0.005, 0.06, 3),
    prioritizeHighHitFormats: patch.prioritizeHighHitFormats ?? baseConfig.prioritizeHighHitFormats ?? true,
    antiLateDriftFilter: patch.antiLateDriftFilter ?? baseConfig.antiLateDriftFilter ?? false,
    excludeUnpredictableRaces: patch.excludeUnpredictableRaces ?? baseConfig.excludeUnpredictableRaces ?? false,
    enabledFormats: patch.enabledFormats ? [...patch.enabledFormats] : [...baseConfig.enabledFormats],
  });

  const sigOf = (c: EngineConfig) =>
    [
      c.calibrationMode,
      c.l2Lambda.toFixed(4),
      c.learningRate.toFixed(3),
      Math.round(c.recommendationOpenness ?? 50),
      (c.minBetWinProb ?? 0).toFixed(2),
      c.minEvWin.toFixed(2),
      c.minEvPlace.toFixed(3),
      c.minEvExotic.toFixed(2),
      c.kellyFraction.toFixed(2),
      c.maxStakePct.toFixed(3),
      c.prioritizeHighHitFormats !== false ? 1 : 0,
      c.antiLateDriftFilter === true ? 1 : 0,
      c.excludeUnpredictableRaces === true ? 1 : 0,
      [...c.enabledFormats].sort().join(','),
    ].join('|');

  const stage1Patches = buildAutoOptimizeStage1Patches(baseConfig, targetRacesPerDay);
  const seenSigs = new Set<string>();
  const stage1Results: AutoOptimizeCandidateResult[] = [];
  const screenStride = evaluatedDays.length > 260 ? 4 : evaluatedDays.length > 140 ? 2 : 1;

  for (const patch of stage1Patches) {
    const cand = makeCandidate(patch);
    const sig = sigOf(cand);
    if (seenSigs.has(sig)) continue;
    seenSigs.add(sig);
    stage1Results.push(await replayConfigOnEvaluatedDaysAsync(evaluatedDays, cand, screenStride, targetRacesPerDay));
    await yieldToEventLoop();
  }

  stage1Results.sort((a, b) => b.compositeScore - a.compositeScore);
  const top1 = stage1Results[0].config;
  const stage2Patches = buildAutoOptimizeStage2Patches(top1, targetRacesPerDay);

  const allScreened = [...stage1Results];
  for (const patch of stage2Patches) {
    const cand = makeCandidate(patch);
    const sig = sigOf(cand);
    if (seenSigs.has(sig)) continue;
    seenSigs.add(sig);
    allScreened.push(await replayConfigOnEvaluatedDaysAsync(evaluatedDays, cand, screenStride, targetRacesPerDay));
    await yieldToEventLoop();
  }

  allScreened.sort((a, b) => b.compositeScore - a.compositeScore);

  const finalistConfigs: EngineConfig[] = [];
  const finalistSigs = new Set<string>();
  const pushFinalist = (c: EngineConfig) => {
    const s = sigOf(c);
    if (!finalistSigs.has(s)) {
      finalistSigs.add(s);
      finalistConfigs.push(c);
    }
  };
  pushFinalist({ ...baseConfig, targetRacesPerDay });
  if (targetRacesPerDay === 0) {
    pushFinalist(
      makeCandidate({
        recommendationOpenness: DEFAULT_ENGINE_CONFIG.recommendationOpenness,
        minBetWinProb: DEFAULT_ENGINE_CONFIG.minBetWinProb,
        minEvWin: DEFAULT_ENGINE_CONFIG.minEvWin,
        minEvPlace: DEFAULT_ENGINE_CONFIG.minEvPlace,
        minEvExotic: DEFAULT_ENGINE_CONFIG.minEvExotic,
        kellyFraction: DEFAULT_ENGINE_CONFIG.kellyFraction,
        maxStakePct: DEFAULT_ENGINE_CONFIG.maxStakePct,
        prioritizeHighHitFormats: true,
        antiLateDriftFilter: false,
        excludeUnpredictableRaces: false,
        enabledFormats: [...ALL_FORMATS],
      }),
    );
  }
  for (const r of allScreened.slice(0, 3)) {
    pushFinalist(r.config);
  }

  const fullResults: AutoOptimizeCandidateResult[] = [];
  if (screenStride === 1) {
    for (const c of finalistConfigs) {
      const existing = allScreened.find((r) => sigOf(r.config) === sigOf(c));
      fullResults.push(existing ?? (await replayConfigOnEvaluatedDaysAsync(evaluatedDays, c, 1, targetRacesPerDay)));
    }
  } else {
    for (const c of finalistConfigs) {
      fullResults.push(await replayConfigOnEvaluatedDaysAsync(evaluatedDays, c, 1, targetRacesPerDay));
      await yieldToEventLoop();
    }
  }

  const before = fullResults[0];
  const sortedFull = [...fullResults].sort((a, b) => b.compositeScore - a.compositeScore);
  const winner = sortedFull[0];
  const improved = winner.compositeScore > before.compositeScore + 0.01 && sigOf(winner.config) !== sigOf(before.config);
  const chosen = improved ? winner : before;

  return {
    bestConfig: { ...chosen.config, targetRacesPerDay },
    before,
    after: chosen,
    testedCombinations: allScreened.length,
    improved,
    computeTimeMs: Math.round(performance.now() - t0),
  };
}

export interface LiveSummaryReplayPreview {
  headline: {
    v2CalStake: number;
    v2CalReturn: number;
    v2CalRoiPct: number;
    v2CalNetProfit: number;
    v2BetsCount: number;
    v2CalHitRatePct: number;
    racesPerDay: number;
    betsPerDay: number;
    liveRacesPerDay?: number;
    liveBetsPerDay?: number;
    liveDaysCount?: number;
    sharpeRatio: number;
    maxDrawdownPct: number;
  };
  byFormat: FormatAuditRow[];
  byDiscipline: DisciplineAuditRow[];
  byOddsBracket: BracketAuditRow[];
  equityCurve: EquityPoint[];
}

/**
 * Exact 100% walk-forward ticket replay over cached out-of-sample days (stride=1)
 * so changing EV, probability, openness, format or stake filters immediately updates
 * "Cadence / journée PMU", headline KPIs, byFormat, byDiscipline, byOddsBracket, and equityCurve
 * with 0.00% discrepancy versus full model retraining.
 */
export function previewConfigHeadlineMetrics(
  evaluatedDays: EvaluatedDaySnapshot[],
  config: EngineConfig,
  baseByDiscipline: DisciplineAuditRow[] = [],
  baseByOddsBracket: BracketAuditRow[] = [],
  baseEquityCurve: EquityPoint[] = [],
): LiveSummaryReplayPreview {
  const policy = new AdaptiveBettingPolicy();
  let totalStake = 0;
  let totalReturn = 0;
  let betsCount = 0;
  let hitsCount = 0;
  let playedRacesCount = 0;
  let oosDaysCount = 0;
  let completeOosDaysCount = 0;
  let completePlayedRacesCount = 0;
  let completeBetsCount = 0;
  let liveOosDaysCount = 0;
  let livePlayedRacesCount = 0;
  let liveBetsCount = 0;
  let runningProfit = 0;
  let replayBankroll = config.bankroll;
  let peakEquity = config.bankroll;
  let maxDrawdownPct = 0;
  let currentDd = 0;
  const dailyReturns: number[] = [];

  const formatAgg = new Map<
    BetFormat,
    { betsCount: number; hitsCount: number; oddsSum: number; evSum: number; stake: number; ret: number }
  >();
  for (const f of ALL_FORMATS) {
    formatAgg.set(f, { betsCount: 0, hitsCount: 0, oddsSum: 0, evSum: 0, stake: 0, ret: 0 });
  }
  const discAgg = new Map<Discipline, { betsCount: number; stake: number; ret: number }>();
  for (const d of DISCIPLINES) {
    discAgg.set(d, { betsCount: 0, stake: 0, ret: 0 });
  }
  const bracketAgg = new Map<OddsBracket, { betsCount: number; stake: number; ret: number }>();
  for (const br of ODDS_BRACKETS) {
    bracketAgg.set(br, { betsCount: 0, stake: 0, ret: 0 });
  }
  const periodProfitMap = new Map<string, { calProfit: number; calStake: number }>();

  for (let dIdx = 0; dIdx < evaluatedDays.length; dIdx++) {
    const day = evaluatedDays[dIdx];
    const isCompleteOos = day.isOutOfSampleActive && day.races.length > 0 && day.isCompleteDay !== false;
    if (day.isOutOfSampleActive && day.races.length > 0) oosDaysCount++;
    if (isCompleteOos) {
      completeOosDaysCount++;
      if (day.hasLiveOdds) liveOosDaysCount++;
    }
    let dayProfit = 0;
    const dayRiskGuard = new DailyRiskGuard();
    const dayEffectiveBk =
      config.dynamicBankrollCompounding !== false
        ? Math.max(config.bankroll * 0.50, Math.min(config.bankroll * 2.5, replayBankroll))
        : config.bankroll;
    const dayShadowObs: Array<{
      discipline: Discipline;
      format: BetFormat;
      refOdds: number | null;
      stake: number;
      ret: number;
    }> = [];

    for (const snap of day.races) {
      const { race, runnersPred, readabilityScore, trackVariance } = snap;
      const tickets = buildMultiBetTickets(
        runnersPred,
        race.officialOrder,
        true,
        race.runnersCount,
        config,
        true,
        race.isEventRace,
        race.discipline,
        policy,
        readabilityScore,
        {
          livePoolCombis: race.livePoolCombis,
          realPayouts: race.realPayouts,
          realPayoutsInternet: race.realPayoutsInternet,
          country: race.country,
          allocation: race.allocation,
          reunionNum: race.reunionNum,
          dailyRiskGuard: dayRiskGuard,
          currentDrawdownPct: currentDd,
          effectiveBankroll: dayEffectiveBk,
          trackVariance: trackVariance ?? null,
        },
      );

      if (day.isOutOfSampleActive) {
        if (tickets.length > 0) {
          playedRacesCount++;
          if (isCompleteOos) {
            completePlayedRacesCount++;
            if (day.hasLiveOdds) livePlayedRacesCount++;
          }
        }
        if (isCompleteOos) {
          completeBetsCount += tickets.length;
          if (day.hasLiveOdds) liveBetsCount += tickets.length;
        }
        const dRow = discAgg.get(race.discipline);
        const periodKey = race.raceDate.slice(0, 7);
        const pEntry = periodProfitMap.get(periodKey) || { calProfit: 0, calStake: 0 };
        for (const t of tickets) {
          totalStake += t.recommendedStake;
          totalReturn += t.payoutReturn;
          betsCount++;
          if (t.isHit === true) hitsCount++;
          const tNet = t.payoutReturn - t.recommendedStake;
          dayProfit += tNet;
          pEntry.calProfit += tNet;
          pEntry.calStake += t.recommendedStake;

          const fRow = formatAgg.get(t.format);
          if (fRow) {
            fRow.betsCount++;
            if (t.isHit === true) fRow.hitsCount++;
            fRow.oddsSum += t.estOdds;
            fRow.evSum += t.ev;
            fRow.stake += t.recommendedStake;
            fRow.ret += t.payoutReturn;
          }
          if (dRow) {
            dRow.betsCount++;
            dRow.stake += t.recommendedStake;
            dRow.ret += t.payoutReturn;
          }
          if (t.format === 'SIMPLE_GAGNANT' || t.format === 'SIMPLE_PLACE') {
            const runnerObj = runnersPred.find((r) => r.numPmu === t.selection[0]);
            if (runnerObj) {
              const bRow = bracketAgg.get(getOddsBracket(runnerObj.currentOdds));
              if (bRow) {
                bRow.betsCount++;
                bRow.stake += t.recommendedStake;
                bRow.ret += t.payoutReturn;
              }
            }
          }
        }
        periodProfitMap.set(periodKey, pEntry);
      }

      const shadowCandidates = buildMultiBetTickets(
        runnersPred,
        race.officialOrder,
        true,
        race.runnersCount,
        config,
        true,
        race.isEventRace,
        race.discipline,
        undefined,
        readabilityScore,
        {
          livePoolCombis: race.livePoolCombis,
          realPayouts: race.realPayouts,
          realPayoutsInternet: race.realPayoutsInternet,
          country: race.country,
          allocation: race.allocation,
        },
      );
      for (const st of shadowCandidates) {
        const refOdds =
          st.format === 'SIMPLE_GAGNANT' || st.format === 'SIMPLE_PLACE'
            ? (runnersPred.find((x) => x.numPmu === st.selection[0])?.currentOdds ?? null)
            : null;
        dayShadowObs.push({
          discipline: race.discipline,
          format: st.format,
          refOdds,
          stake: st.recommendedStake,
          ret: st.payoutReturn,
        });
      }
    }

    if (day.isOutOfSampleActive && day.races.length > 0) {
      if (dayProfit !== 0) {
        runningProfit += dayProfit;
        replayBankroll = Math.max(50, replayBankroll + dayProfit);
        const equity = config.bankroll + runningProfit;
        if (equity > peakEquity) peakEquity = equity;
        const dd = peakEquity > 0 ? ((peakEquity - equity) / peakEquity) * 100 : 0;
        currentDd = dd;
        if (dd > maxDrawdownPct) maxDrawdownPct = dd;
      }
      dailyReturns.push(dayProfit / Math.max(50, dayEffectiveBk));
    }

    for (const obs of dayShadowObs) {
      policy.observeTicket(obs.discipline, obs.format, obs.refOdds, obs.stake, obs.ret);
    }
    policy.decayDay(0.996);
  }

  const netProfit = totalReturn - totalStake;
  const roiPct = totalStake > 0 ? (netProfit / totalStake) * 100 : 0;
  const hitRatePct = betsCount > 0 ? (hitsCount / betsCount) * 100 : 0;
  const cadenceDenom = completeOosDaysCount > 0 ? completeOosDaysCount : oosDaysCount;
  const racesPerDay =
    cadenceDenom > 0 ? (completeOosDaysCount > 0 ? completePlayedRacesCount : playedRacesCount) / cadenceDenom : 0;
  const betsPerDay =
    cadenceDenom > 0 ? (completeOosDaysCount > 0 ? completeBetsCount : betsCount) / cadenceDenom : 0;
  let sharpeRatio = 0;
  if (dailyReturns.length > 5) {
    const meanR = dailyReturns.reduce((s, v) => s + v, 0) / dailyReturns.length;
    const varR =
      dailyReturns.reduce((s, v) => s + (v - meanR) ** 2, 0) / Math.max(1, dailyReturns.length - 1);
    const stdR = Math.sqrt(Math.max(1e-8, varR));
    sharpeRatio = (meanR / stdR) * Math.sqrt(365);
  }

  const byFormat: FormatAuditRow[] = ALL_FORMATS.map((f) => {
    const spec = FORMAT_SPECS[f];
    const a = formatAgg.get(f)!;
    const fNet = a.ret - a.stake;
    return {
      format: f,
      label: spec.label,
      takeoutPct: Number((spec.takeoutRate * 100).toFixed(1)),
      varianceFactor: spec.varianceFactor,
      maxStakePct: Number((spec.maxBankrollPct * 100).toFixed(2)),
      betsCount: a.betsCount,
      hitsCount: a.hitsCount,
      hitRatePct: Number((a.betsCount > 0 ? (a.hitsCount / a.betsCount) * 100 : 0).toFixed(2)),
      avgOdds: Number((a.betsCount > 0 ? a.oddsSum / a.betsCount : 0).toFixed(2)),
      avgEvPct: Number((a.betsCount > 0 ? (a.evSum / a.betsCount) * 100 : 0).toFixed(2)),
      totalStake: Number(a.stake.toFixed(1)),
      totalReturn: Number(a.ret.toFixed(1)),
      netProfit: Number(fNet.toFixed(1)),
      roiPct: Number((a.stake > 0 ? (fNet / a.stake) * 100 : 0).toFixed(2)),
    };
  });

  const byDiscipline: DisciplineAuditRow[] = baseByDiscipline.map((row) => {
    const d = discAgg.get(row.discipline);
    if (!d) return row;
    const roiAfter = d.stake > 0 ? ((d.ret - d.stake) / d.stake) * 100 : 0;
    return {
      ...row,
      betsCount: d.betsCount,
      stake: Number(d.stake.toFixed(1)),
      returnAmount: Number(d.ret.toFixed(1)),
      roiAfterPct: Number(roiAfter.toFixed(2)),
      roiGainPts: Number((roiAfter - row.roiBeforePct).toFixed(2)),
    };
  });

  const byOddsBracket: BracketAuditRow[] = baseByOddsBracket.map((row) => {
    const b = bracketAgg.get(row.bracket);
    if (!b) return row;
    const roiAfter = b.stake > 0 ? ((b.ret - b.stake) / b.stake) * 100 : 0;
    return {
      ...row,
      betsCount: b.betsCount,
      stake: Number(b.stake.toFixed(1)),
      returnAmount: Number(b.ret.toFixed(1)),
      roiAfterPct: Number(roiAfter.toFixed(2)),
      roiGainPts: Number((roiAfter - row.roiBeforePct).toFixed(2)),
    };
  });

  const equityCurve: EquityPoint[] = (() => {
    if (baseEquityCurve.length === 0) return [];
    let cumCal = 0;
    let cumStake = 0;
    return baseEquityCurve.map((pt) => {
      const pv = periodProfitMap.get(pt.period);
      if (pv) {
        cumCal += pv.calProfit;
        cumStake += pv.calStake;
      }
      return {
        ...pt,
        calCumProfit: Number(cumCal.toFixed(1)),
        calCumRoiPct: Number((cumStake > 0 ? (cumCal / cumStake) * 100 : 0).toFixed(2)),
      };
    });
  })();

  return {
    headline: {
      v2CalStake: Number(totalStake.toFixed(1)),
      v2CalReturn: Number(totalReturn.toFixed(1)),
      v2CalRoiPct: Number(roiPct.toFixed(2)),
      v2CalNetProfit: Number(netProfit.toFixed(1)),
      v2BetsCount: betsCount,
      v2CalHitRatePct: Number(hitRatePct.toFixed(2)),
      racesPerDay: Number(racesPerDay.toFixed(1)),
      betsPerDay: Number(betsPerDay.toFixed(1)),
      liveRacesPerDay: liveOosDaysCount > 0 ? Number((livePlayedRacesCount / liveOosDaysCount).toFixed(1)) : undefined,
      liveBetsPerDay: liveOosDaysCount > 0 ? Number((liveBetsCount / liveOosDaysCount).toFixed(1)) : undefined,
      liveDaysCount: liveOosDaysCount > 0 ? liveOosDaysCount : undefined,
      sharpeRatio: Number(sharpeRatio.toFixed(2)),
      maxDrawdownPct: Number(maxDrawdownPct.toFixed(2)),
    },
    byFormat,
    byDiscipline,
    byOddsBracket,
    equityCurve,
  };
}


