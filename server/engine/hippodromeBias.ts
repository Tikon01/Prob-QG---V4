import type { Discipline, HippodromeBiasEntry, HippodromeBiasReport, HippodromeProfileSummary, RaceStartType } from '../../src/types/turf.ts';
import type { LoadedDataset, RawRace, RawRunner } from './csvLoader.ts';
import { computeDisciplineHeneryPlaceProbs } from './v3QuantModules.ts';

export function classifyRaceStartType(race: Pick<RawRace, 'discipline' | 'distance' | 'title' | 'runners'>): RaceStartType {
  if (race.discipline === 'PLAT') return 'PLAT_STALLES';
  if (race.discipline === 'OBSTACLE') return 'OBSTACLE';
  const hasRecul = race.runners.some((ru) => Math.abs((ru.handicapDistance || race.distance) - race.distance) >= 20);
  if (hasRecul) return 'TROT_VOLTE_RECUL';
  const titleUpper = (race.title || '').toUpperCase();
  const distinctStalls = new Set(race.runners.map((ru) => ru.stallOrPost || ru.numPmu)).size;
  if (
    race.discipline === 'ATTELE' &&
    (titleUpper.includes('AUTOSTART') || (race.distance <= 2450 && distinctStalls >= Math.min(6, race.runners.length)))
  ) {
    return 'TROT_AUTOSTART';
  }
  return 'TROT_VOLTE';
}

export function getRunnerStartPosition(race: Pick<RawRace, 'discipline' | 'distance' | 'title' | 'runners'>, runner: RawRunner, startType?: RaceStartType): number {
  const st = startType ?? classifyRaceStartType(race);
  if (st === 'PLAT_STALLES' || st === 'TROT_AUTOSTART') {
    return runner.stallOrPost > 0 ? runner.stallOrPost : runner.numPmu;
  }
  return runner.numPmu;
}

export function getRunnerStartZone(
  race: Pick<RawRace, 'discipline' | 'distance' | 'title' | 'runners' | 'runnersCount'>,
  runner: RawRunner,
  startType?: RaceStartType,
): { code: string; label: string } {
  const st = startType ?? classifyRaceStartType(race);
  const n = Math.max(1, race.runnersCount || race.runners.length);
  const pos = getRunnerStartPosition(race, runner, st);

  if (st === 'TROT_AUTOSTART') {
    if (pos <= 4) return { code: 'AUTO_1_4', label: '1re ligne corde (1–4)' };
    if (pos <= 8) return { code: 'AUTO_5_8', label: '1re ligne ext. (5–8)' };
    if (pos <= 12) return { code: 'AUTO_9_12', label: '2e ligne int. (9–12)' };
    return { code: 'AUTO_13_PLUS', label: '2e ligne ext. (13+)' };
  }
  if (st === 'TROT_VOLTE_RECUL') {
    const recul = Math.max(0, (runner.handicapDistance || race.distance) - race.distance);
    if (recul >= 20) return { code: 'RECUL_25M', label: 'Recul +25m / +50m' };
    return { code: 'POTEAU_0M', label: '1er poteau (0m)' };
  }
  if (st === 'PLAT_STALLES') {
    const ratio = pos / n;
    if (ratio <= 0.34) return { code: 'CORDE_INT', label: 'Corde int. (1–33%)' };
    if (ratio <= 0.67) return { code: 'CORDE_MID', label: 'Milieu (34–67%)' };
    return { code: 'CORDE_EXT', label: 'Extérieur (68–100%)' };
  }
  const ratio = runner.numPmu / n;
  if (ratio <= 0.34) return { code: 'NUM_LOW', label: 'Petits n° (1er tiers)' };
  if (ratio <= 0.67) return { code: 'NUM_MID', label: 'Milieu (2e tiers)' };
  return { code: 'NUM_HIGH', label: 'Gros n° (3e tiers)' };
}

export const START_TYPE_LABELS: Record<RaceStartType, string> = {
  TROT_AUTOSTART: 'Trot Autostart',
  TROT_VOLTE_RECUL: 'Trot Volte + Recul',
  TROT_VOLTE: 'Trot Volte égal',
  PLAT_STALLES: 'Plat Stalles / Corde',
  OBSTACLE: 'Obstacle',
};

interface OnlineBiasStat {
  starts: number;
  wins: number;
  places: number;
  expWins: number;
  expPlaces: number;
}

export interface RunnerHippodromeBiasSignal {
  startType: RaceStartType;
  startZoneLabel: string;
  startPos: number;
  /** Leak-free Empirical-Bayes market-controlled logit boost (centered at 0) */
  winLogitBoost: number;
  placeLogitBoost: number;
  /** Best statistically backed z-score (Win or Place) */
  zScore: number;
  sampleSize: number;
  /** Human-readable explanation when significant, else undefined */
  biasLabel?: string;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function computeZScore(obs: number, exp: number, n: number): number {
  if (n <= 0 || exp <= 0) return 0;
  const p = clamp(exp / n, 0.005, 0.99);
  const variance = Math.max(0.5, exp * (1 - p));
  return (obs - exp) / Math.sqrt(variance);
}

/**
 * Strictly chronological, zero-leakage Walk-Forward tracker of market-controlled
 * Hippodrome x Discipline x StartType x (Zone & Exact Number) residuals.
 * Day J predictions only use completed races from days < J.
 */
export class HippodromeBiasTracker {
  private readonly globalZoneStats = new Map<string, OnlineBiasStat>();
  private readonly hippoZoneStats = new Map<string, OnlineBiasStat>();
  private readonly hippoNumStats = new Map<string, OnlineBiasStat>();

  private addObs(
    map: Map<string, OnlineBiasStat>,
    key: string,
    win: number,
    place: number,
    expWin: number,
    expPlace: number,
  ): void {
    let s = map.get(key);
    if (!s) {
      s = { starts: 0, wins: 0, places: 0, expWins: 0, expPlaces: 0 };
      map.set(key, s);
    }
    s.starts += 1;
    s.wins += win;
    s.places += place;
    s.expWins += expWin;
    s.expPlaces += expPlace;
  }

  public evaluateRunner(
    race: RawRace,
    runner: RawRunner,
    strictConfirmed = true,
  ): RunnerHippodromeBiasSignal {
    const startType = classifyRaceStartType(race);
    const zone = getRunnerStartZone(race, runner, startType);
    const pos = getRunnerStartPosition(race, runner, startType);

    const gKey = `${race.discipline}|${startType}|${zone.code}`;
    const hzKey = `${race.hippodrome}|${race.discipline}|${startType}|${zone.code}`;
    const hnKey = `${race.hippodrome}|${race.discipline}|${startType}|P${pos}`;

    const gStat = this.globalZoneStats.get(gKey);
    const hzStat = this.hippoZoneStats.get(hzKey);
    const hnStat = this.hippoNumStats.get(hnKey);

    let winLogitBoost = 0;
    let placeLogitBoost = 0;
    let bestZ = 0;
    let bestSample = 0;
    let biasLabel: string | undefined;

    const minZ = strictConfirmed ? 1.95 : 1.35;
    const minStartsNum = strictConfirmed ? 40 : 22;
    const minStartsZone = strictConfirmed ? 70 : 35;

    // 1. Global structural start-type x zone prior (e.g. Autostart 1st row ext vs 2nd row rail)
    if (gStat && gStat.starts >= 250) {
      const zW = computeZScore(gStat.wins, gStat.expWins, gStat.starts);
      const zP = computeZScore(gStat.places, gStat.expPlaces, gStat.starts);
      if (Math.abs(zW) >= 1.85) {
        const shrink = gStat.starts / (gStat.starts + 500);
        const ratio = (gStat.wins + 12 * (gStat.expWins / gStat.starts)) / (gStat.expWins + 12 * (gStat.expWins / gStat.starts));
        winLogitBoost += clamp(Math.log(clamp(ratio, 0.82, 1.24)) * shrink * 0.22, -0.035, 0.045);
      }
      if (Math.abs(zP) >= 1.85) {
        const shrink = gStat.starts / (gStat.starts + 500);
        const ratio = (gStat.places + 18 * (gStat.expPlaces / gStat.starts)) / (gStat.expPlaces + 18 * (gStat.expPlaces / gStat.starts));
        placeLogitBoost += clamp(Math.log(clamp(ratio, 0.84, 1.22)) * shrink * 0.22, -0.035, 0.045);
      }
    }

    // 2. Hippodrome x Discipline x StartType x Zone bias (Empirical-Bayes shrunk)
    if (hzStat && hzStat.starts >= minStartsZone) {
      const zW = computeZScore(hzStat.wins, hzStat.expWins, hzStat.starts);
      const zP = computeZScore(hzStat.places, hzStat.expPlaces, hzStat.starts);
      const shrink = hzStat.starts / (hzStat.starts + 240);
      if (Math.abs(zW) >= minZ) {
        const lift = (hzStat.wins + 8) / (hzStat.expWins + 8);
        winLogitBoost += clamp(Math.log(clamp(lift, 0.76, 1.38)) * shrink * 0.28, -0.05, 0.065);
      }
      if (Math.abs(zP) >= minZ) {
        const lift = (hzStat.places + 16) / (hzStat.expPlaces + 16);
        placeLogitBoost += clamp(Math.log(clamp(lift, 0.78, 1.32)) * shrink * 0.28, -0.05, 0.065);
      }
      const domZ = Math.abs(zP) >= Math.abs(zW) ? zP : zW;
      if (Math.abs(domZ) >= minZ) {
        bestZ = domZ;
        bestSample = hzStat.starts;
        biasLabel = `${race.hippodrome} · ${zone.label} (z=${domZ >= 0 ? '+' : ''}${domZ.toFixed(1)}, n=${hzStat.starts})`;
      }
    }

    // 3. Hippodrome x Discipline x StartType x Exact Starting Number/Stall (high-precision specialist bias)
    if (hnStat && hnStat.starts >= minStartsNum) {
      const zW = computeZScore(hnStat.wins, hnStat.expWins, hnStat.starts);
      const zP = computeZScore(hnStat.places, hnStat.expPlaces, hnStat.starts);
      const shrink = hnStat.starts / (hnStat.starts + 200);
      if (Math.abs(zW) >= minZ) {
        const lift = (hnStat.wins + 7) / (hnStat.expWins + 7);
        winLogitBoost += clamp(Math.log(clamp(lift, 0.72, 1.44)) * shrink * 0.30, -0.055, 0.075);
      }
      if (Math.abs(zP) >= minZ) {
        const lift = (hnStat.places + 14) / (hnStat.expPlaces + 14);
        placeLogitBoost += clamp(Math.log(clamp(lift, 0.76, 1.36)) * shrink * 0.30, -0.055, 0.075);
      }
      const domZ = Math.abs(zP) >= Math.abs(zW) ? zP : zW;
      if (Math.abs(domZ) >= minZ && Math.abs(domZ) >= Math.abs(bestZ)) {
        bestZ = domZ;
        bestSample = hnStat.starts;
        const posName = startType === 'PLAT_STALLES' ? `Corde ${pos}` : `N°${pos}`;
        biasLabel = `${race.hippodrome} · ${START_TYPE_LABELS[startType]} · ${posName} (z=${domZ >= 0 ? '+' : ''}${domZ.toFixed(1)}, n=${hnStat.starts})`;
      }
    }

    return {
      startType,
      startZoneLabel: zone.label,
      startPos: pos,
      winLogitBoost: clamp(winLogitBoost, -0.06, 0.085),
      placeLogitBoost: clamp(placeLogitBoost, -0.06, 0.085),
      zScore: Number(bestZ.toFixed(2)),
      sampleSize: bestSample,
      biasLabel,
    };
  }

  public updateAfterRace(race: RawRace, marketWinProbs: number[]): void {
    if (!race.isFinished || race.runners.length < 6) return;
    const startType = classifyRaceStartType(race);
    const kPlaces = race.runners.length <= 7 ? 2 : 3;
    const marketPlaceProbs = computeDisciplineHeneryPlaceProbs(marketWinProbs, race.runners.length, race.discipline);

    for (let i = 0; i < race.runners.length; i++) {
      const ru = race.runners[i];
      const win = ru.finishPosition === 1 ? 1 : 0;
      const place = ru.finishPosition !== null && ru.finishPosition > 0 && ru.finishPosition <= kPlaces ? 1 : 0;
      const expWin = marketWinProbs[i] ?? 1 / race.runners.length;
      const expPlace = marketPlaceProbs[i] ?? kPlaces / race.runners.length;

      const zone = getRunnerStartZone(race, ru, startType);
      const pos = getRunnerStartPosition(race, ru, startType);

      this.addObs(this.globalZoneStats, `${race.discipline}|${startType}|${zone.code}`, win, place, expWin, expPlace);
      this.addObs(this.hippoZoneStats, `${race.hippodrome}|${race.discipline}|${startType}|${zone.code}`, win, place, expWin, expPlace);
      if (pos >= 1 && pos <= 18) {
        this.addObs(this.hippoNumStats, `${race.hippodrome}|${race.discipline}|${startType}|P${pos}`, win, place, expWin, expPlace);
      }
    }
  }
}

interface ReportBucket {
  hippodrome: string;
  country: string;
  discipline: Discipline;
  startType: RaceStartType;
  segmentKey: string;
  segmentLabel: string;
  segmentKind: 'ZONE' | 'NUMBER';
  numberPos?: number;
  races: Set<number>;
  starts: number;
  wins: number;
  places: number;
  expWins: number;
  expPlaces: number;
  sgReturn: number;
  spReturn: number;
  spStarts: number;
}

function removeOverround(odds: number[]): number[] {
  const inv = odds.map((o) => 1 / Math.max(1.05, o));
  const sumInv = inv.reduce((s, v) => s + v, 0) || 1;
  const prop = inv.map((v) => v / sumInv);
  if (sumInv <= 1.002 || odds.length < 2) return prop;
  let lo = 1.0;
  let hi = 1.45;
  for (let it = 0; it < 12; it++) {
    const mid = 0.5 * (lo + hi);
    let s = 0;
    for (let i = 0; i < inv.length; i++) s += Math.pow(inv[i], mid);
    if (s > 1) lo = mid;
    else hi = mid;
  }
  const g = 0.5 * (lo + hi);
  const pw = inv.map((v) => Math.pow(v, g));
  const sumPw = pw.reduce((s, v) => s + v, 0) || 1;
  const blend = prop.map((p, i) => 0.15 * p + 0.85 * (pw[i] / sumPw));
  const sb = blend.reduce((s, v) => s + v, 0) || 1;
  return blend.map((v) => v / sb);
}

function bucketToEntry(b: ReportBucket): HippodromeBiasEntry {
  const winRatePct = b.starts > 0 ? (b.wins / b.starts) * 100 : 0;
  const expectedWinRatePct = b.starts > 0 ? (b.expWins / b.starts) * 100 : 0;
  const placeRatePct = b.starts > 0 ? (b.places / b.starts) * 100 : 0;
  const expectedPlaceRatePct = b.starts > 0 ? (b.expPlaces / b.starts) * 100 : 0;
  const winLiftPct = b.expWins > 0.1 ? ((b.wins / b.expWins) - 1) * 100 : 0;
  const placeLiftPct = b.expPlaces > 0.1 ? ((b.places / b.expPlaces) - 1) * 100 : 0;
  const zWin = computeZScore(b.wins, b.expWins, b.starts);
  const zPlace = computeZScore(b.places, b.expPlaces, b.starts);
  const sgRoiPct = b.starts > 0 ? ((b.sgReturn / b.starts) - 1) * 100 : 0;
  const spRoiPct = b.spStarts > 0 ? ((b.spReturn / b.spStarts) - 1) * 100 : 0;

  const domZ = Math.abs(zPlace) >= Math.abs(zWin) ? zPlace : zWin;
  const shrink = b.segmentKind === 'NUMBER' ? b.starts / (b.starts + 55) : b.starts / (b.starts + 75);
  const rawLiftRatio =
    Math.abs(zPlace) >= Math.abs(zWin)
      ? (b.places + 6) / (b.expPlaces + 6)
      : (b.wins + 3) / (b.expWins + 3);
  const engineFactorPct =
    Math.abs(domZ) >= 1.55 && b.starts >= (b.segmentKind === 'NUMBER' ? 25 : 45)
      ? Number(((Math.exp(clamp(Math.log(clamp(rawLiftRatio, 0.62, 1.58)) * shrink * 0.62, -0.18, 0.22)) - 1) * 100).toFixed(1))
      : 0;

  let verdict: HippodromeBiasEntry['verdict'] = 'NEUTRE';
  if (b.starts >= (b.segmentKind === 'NUMBER' ? 25 : 45)) {
    if (domZ >= 1.96) verdict = 'AVANTAGE_FORT';
    else if (domZ >= 1.55) verdict = 'AVANTAGE_MODERE';
    else if (domZ <= -1.96) verdict = 'PIEGE_FORT';
    else if (domZ <= -1.55) verdict = 'PIEGE_MODERE';
  }

  return {
    hippodrome: b.hippodrome,
    country: b.country,
    discipline: b.discipline,
    startType: b.startType,
    startTypeLabel: START_TYPE_LABELS[b.startType],
    segmentKind: b.segmentKind,
    segmentLabel: b.segmentLabel,
    numberPos: b.numberPos,
    racesCount: b.races.size,
    starts: b.starts,
    wins: b.wins,
    places: b.places,
    winRatePct: Number(winRatePct.toFixed(1)),
    expectedWinRatePct: Number(expectedWinRatePct.toFixed(1)),
    winLiftPct: Number(winLiftPct.toFixed(1)),
    placeRatePct: Number(placeRatePct.toFixed(1)),
    expectedPlaceRatePct: Number(expectedPlaceRatePct.toFixed(1)),
    placeLiftPct: Number(placeLiftPct.toFixed(1)),
    zWin: Number(zWin.toFixed(2)),
    zPlace: Number(zPlace.toFixed(2)),
    sgRoiPct: Number(sgRoiPct.toFixed(1)),
    spRoiPct: Number(spRoiPct.toFixed(1)),
    engineFactorPct,
    verdict,
  };
}

/**
 * Computes the complete factual 2026 Hippodrome & Starting-Position bias audit
 * across every finished race in the dataset, controlling strictly for PMU market odds.
 */
export function computeHippodromeBiasReport(dataset: LoadedDataset): HippodromeBiasReport {
  const globalZones = new Map<string, ReportBucket>();
  const hippoZones = new Map<string, ReportBucket>();
  const hippoNums = new Map<string, ReportBucket>();
  const hippoMeta = new Map<
    string,
    {
      hippodrome: string;
      country: string;
      races: Set<number>;
      runners: number;
      disciplines: Set<Discipline>;
      startTypes: Set<RaceStartType>;
    }
  >();

  let analyzedRaces = 0;
  let analyzedRunners = 0;

  const upsert = (
    map: Map<string, ReportBucket>,
    key: string,
    init: Omit<ReportBucket, 'races' | 'starts' | 'wins' | 'places' | 'expWins' | 'expPlaces' | 'sgReturn' | 'spReturn' | 'spStarts'>,
    raceId: number,
    win: number,
    place: number,
    expWin: number,
    expPlace: number,
    sgRet: number,
    spRet: number | null,
  ) => {
    let b = map.get(key);
    if (!b) {
      b = {
        ...init,
        races: new Set<number>(),
        starts: 0,
        wins: 0,
        places: 0,
        expWins: 0,
        expPlaces: 0,
        sgReturn: 0,
        spReturn: 0,
        spStarts: 0,
      };
      map.set(key, b);
    }
    b.races.add(raceId);
    b.starts += 1;
    b.wins += win;
    b.places += place;
    b.expWins += expWin;
    b.expPlaces += expPlace;
    b.sgReturn += sgRet;
    if (spRet !== null) {
      b.spStarts += 1;
      b.spReturn += spRet;
    }
  };

  for (const r of dataset.races) {
    if (!r.isFinished || r.runners.length < 6) continue;
    analyzedRaces++;
    const st = classifyRaceStartType(r);
    const kPlaces = r.runners.length <= 7 ? 2 : 3;
    const mktW = removeOverround(r.runners.map((ru) => ru.currentOdds));
    const mktP = computeDisciplineHeneryPlaceProbs(mktW, r.runners.length, r.discipline);

    let hm = hippoMeta.get(r.hippodrome);
    if (!hm) {
      hm = {
        hippodrome: r.hippodrome,
        country: r.country,
        races: new Set<number>(),
        runners: 0,
        disciplines: new Set<Discipline>(),
        startTypes: new Set<RaceStartType>(),
      };
      hippoMeta.set(r.hippodrome, hm);
    }
    hm.races.add(r.raceId);
    hm.runners += r.runners.length;
    hm.disciplines.add(r.discipline);
    hm.startTypes.add(st);

    for (let i = 0; i < r.runners.length; i++) {
      const ru = r.runners[i];
      analyzedRunners++;
      const win = ru.finishPosition === 1 ? 1 : 0;
      const place = ru.finishPosition !== null && ru.finishPosition > 0 && ru.finishPosition <= kPlaces ? 1 : 0;
      const sgRet = win ? (r.realPayouts?.simpleGagnant?.[String(ru.numPmu)] ?? ru.currentOdds) : 0;
      const spRet = r.realPayouts?.simplePlace
        ? place
          ? (r.realPayouts.simplePlace[String(ru.numPmu)] ?? 0)
          : 0
        : null;

      const zone = getRunnerStartZone(r, ru, st);
      const pos = getRunnerStartPosition(r, ru, st);

      upsert(
        globalZones,
        `${r.discipline}|${st}|${zone.code}`,
        {
          hippodrome: 'TOUS HIPPODROMES',
          country: 'ALL',
          discipline: r.discipline,
          startType: st,
          segmentKey: zone.code,
          segmentLabel: zone.label,
          segmentKind: 'ZONE',
        },
        r.raceId,
        win,
        place,
        mktW[i],
        mktP[i],
        sgRet,
        spRet,
      );

      upsert(
        hippoZones,
        `${r.hippodrome}|${r.discipline}|${st}|${zone.code}`,
        {
          hippodrome: r.hippodrome,
          country: r.country,
          discipline: r.discipline,
          startType: st,
          segmentKey: zone.code,
          segmentLabel: zone.label,
          segmentKind: 'ZONE',
        },
        r.raceId,
        win,
        place,
        mktW[i],
        mktP[i],
        sgRet,
        spRet,
      );

      if (pos >= 1 && pos <= 16) {
        const posLabel = st === 'PLAT_STALLES' ? `Corde ${pos}` : `N°${pos}`;
        upsert(
          hippoNums,
          `${r.hippodrome}|${r.discipline}|${st}|P${pos}`,
          {
            hippodrome: r.hippodrome,
            country: r.country,
            discipline: r.discipline,
            startType: st,
            segmentKey: `P${pos}`,
            segmentLabel: posLabel,
            segmentKind: 'NUMBER',
            numberPos: pos,
          },
          r.raceId,
          win,
          place,
          mktW[i],
          mktP[i],
          sgRet,
          spRet,
        );
      }
    }
  }

  const globalStartZones = Array.from(globalZones.values())
    .filter((b) => b.starts >= 150)
    .map(bucketToEntry)
    .sort((a, b) => a.discipline.localeCompare(b.discipline) || a.startType.localeCompare(b.startType) || a.segmentLabel.localeCompare(b.segmentLabel));

  const allZoneEntries = Array.from(hippoZones.values())
    .filter((b) => b.starts >= 45)
    .map(bucketToEntry);

  const allNumberEntries = Array.from(hippoNums.values())
    .filter((b) => b.starts >= 25)
    .map(bucketToEntry);

  const significantZoneBiases = allZoneEntries
    .filter((e) => e.verdict !== 'NEUTRE')
    .sort((a, b) => Math.max(Math.abs(b.zPlace), Math.abs(b.zWin)) - Math.max(Math.abs(a.zPlace), Math.abs(a.zWin)));

  const significantNumberBiases = allNumberEntries
    .filter((e) => e.verdict !== 'NEUTRE')
    .sort((a, b) => Math.max(Math.abs(b.zPlace), Math.abs(b.zWin)) - Math.max(Math.abs(a.zPlace), Math.abs(a.zWin)));

  // Build hippodrome profile directory (top 80 active tracks with >= 25 finished races)
  const zoneByHippo = new Map<string, HippodromeBiasEntry[]>();
  for (const e of allZoneEntries) {
    const arr = zoneByHippo.get(e.hippodrome) ?? [];
    arr.push(e);
    zoneByHippo.set(e.hippodrome, arr);
  }
  const numByHippo = new Map<string, HippodromeBiasEntry[]>();
  for (const e of allNumberEntries) {
    const arr = numByHippo.get(e.hippodrome) ?? [];
    arr.push(e);
    numByHippo.set(e.hippodrome, arr);
  }

  const hippodromes: HippodromeProfileSummary[] = Array.from(hippoMeta.values())
    .filter((h) => h.races.size >= 25)
    .map((h) => {
      const zones = (zoneByHippo.get(h.hippodrome) ?? []).sort(
        (a, b) => a.discipline.localeCompare(b.discipline) || a.startType.localeCompare(b.startType) || a.segmentLabel.localeCompare(b.segmentLabel),
      );
      const numbers = (numByHippo.get(h.hippodrome) ?? []).sort(
        (a, b) => a.discipline.localeCompare(b.discipline) || a.startType.localeCompare(b.startType) || (a.numberPos ?? 0) - (b.numberPos ?? 0),
      );
      const positiveCount = [...zones, ...numbers].filter(
        (e) => e.verdict === 'AVANTAGE_FORT' || e.verdict === 'AVANTAGE_MODERE',
      ).length;
      const negativeCount = [...zones, ...numbers].filter(
        (e) => e.verdict === 'PIEGE_FORT' || e.verdict === 'PIEGE_MODERE',
      ).length;
      return {
        hippodrome: h.hippodrome,
        country: h.country,
        racesCount: h.races.size,
        runnersCount: h.runners,
        disciplines: Array.from(h.disciplines).sort(),
        startTypes: Array.from(h.startTypes).sort(),
        positiveBiasesCount: positiveCount,
        negativeBiasesCount: negativeCount,
        zones,
        numbers,
      };
    })
    .sort((a, b) => b.racesCount - a.racesCount)
    .slice(0, 90);

  return {
    dateStart: dataset.dateStart,
    dateEnd: dataset.dateEnd,
    analyzedRaces,
    analyzedRunners,
    totalHippodromes: hippoMeta.size,
    confirmedPositiveBiases: [...significantZoneBiases, ...significantNumberBiases].filter(
      (e) => e.verdict === 'AVANTAGE_FORT' || e.verdict === 'AVANTAGE_MODERE',
    ).length,
    confirmedNegativeBiases: [...significantZoneBiases, ...significantNumberBiases].filter(
      (e) => e.verdict === 'PIEGE_FORT' || e.verdict === 'PIEGE_MODERE',
    ).length,
    globalStartZones,
    significantZoneBiases: significantZoneBiases.slice(0, 120),
    significantNumberBiases: significantNumberBiases.slice(0, 160),
    hippodromes,
  };
}
