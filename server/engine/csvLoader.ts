import fs from 'fs';
import path from 'path';
import zlib from 'zlib';
import type { Discipline } from '../../src/types/turf.ts';

export const DEFAULT_HISTORICAL_DATASET_PATH = 'public/assets/pmu-2026-full.json.gz';

export interface RawRunner {
  runnerId: number;
  numPmu: number;
  horseName: string;
  age: number;
  sex: string;
  musique: string;
  earnings: number;
  racesCount: number;
  winsCount: number;
  placesCount: number;
  shoeing: string;
  blinkers: string;
  jockeyDriver: string;
  trainer: string;
  jockeyWinRate: number;
  trainerWinRate: number;
  duoSynergy: number;
  stallOrPost: number;
  handicapDistance: number;
  isDebutant: boolean;
  morningOdds: number;
  t30Odds: number;
  t5Odds: number;
  currentOdds: number;
  finishPosition: number | null;
  internetOdds?: number;
  internetRefOdds?: number;
  internetTrend?: number;
  officialTrend?: number;
  grossePrise?: boolean;
  trainerAdvice?: 'POSITIF' | 'NEUTRE' | 'NEGATIF';
  driverChange?: boolean;
  recentYearEarnings?: number;
  supplemented?: boolean;
  livePlaceOdds?: number;
  livePlacePoolShare?: number;
  reductionKm?: number;
  recordRedKm?: number;
  handicapValeur?: number;
  handicapWeightKg?: number;
  weightAllowanceKg?: number;
  placesSecond?: number;
  placesThird?: number;
}

export interface LivePoolCombis {
  simplePlaceTotalEur?: number;
  coupleGagnant?: Record<string, number>;
  coupleGagnantTotalEur?: number;
  couplePlace?: Record<string, number>;
  couplePlaceTotalEur?: number;
  deuxSurQuatre?: Record<string, number>;
  deuxSurQuatreTotalEur?: number;
  trio?: Record<string, number>;
  trioTotalEur?: number;
  updatedAt?: string;
}

export interface RawRaceRealPayouts {
  simpleGagnant?: Record<string, number>;
  simplePlace?: Record<string, number>;
  coupleGagnant?: Record<string, number>;
  couplePlace?: Record<string, number>;
  coupleOrdre?: Record<string, number>;
  deuxSurQuatre?: number;
  trio?: Record<string, number>;
  trioOrdre?: Record<string, number>;
  multi?: Record<string, number>;
  pick5?: number;
  quinteDesordre?: number;
}

export interface RawRace {
  raceId: number;
  raceKey: string;
  raceDate: string;
  reunionNum: number;
  courseNum: number;
  hippodrome: string;
  country: string;
  title: string;
  discipline: Discipline;
  distance: number;
  allocation: number;
  corde: string;
  runnersCount: number;
  going: string;
  weather: string;
  startTime: string;
  isFinished: boolean;
  isEventRace: boolean;
  officialOrder: number[];
  legacyConfidence: number;
  legacyBrier: number;
  legacyStake: number;
  legacyReturn: number;
  legacyHitSg: boolean;
  legacyHitSp: boolean;
  legacyHitCouple: boolean;
  legacyHit2s4: boolean;
  legacyHitTrio: boolean;
  legacyHitQuinte: boolean;
  runners: RawRunner[];
  livePoolCombis?: LivePoolCombis;
  realPayouts?: RawRaceRealPayouts;
  realPayoutsInternet?: RawRaceRealPayouts;
}

export interface LoadedDataset {
  races: RawRace[];
  totalRunners: number;
  uniqueHorses: number;
  repeatHorses: number;
  dateStart: string;
  dateEnd: string;
  baseArchiveEndDate?: string;
  raceDays: number;
  loadTimeMs: number;
}

function normalizeDiscipline(raw: string): Discipline {
  const up = raw.trim().toUpperCase();
  if (up.startsWith('ATT')) return 'ATTELE';
  if (up.startsWith('MON')) return 'MONTE';
  if (up.startsWith('PLA')) return 'PLAT';
  return 'OBSTACLE';
}

function parseCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      inQuotes = !inQuotes;
    } else if (ch === ',' && !inQuotes) {
      out.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out;
}

function parseOrder(raw: string): number[] {
  if (!raw || raw === '[]') return [];
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.map((n) => Number(n)).filter((n) => Number.isFinite(n) && n > 0);
    }
  } catch {
    // Fallback parse for bracketed list
    const cleaned = raw.replace(/[\[\]\s]/g, '');
    if (!cleaned) return [];
    return cleaned
      .split(',')
      .map((s) => Number(s))
      .filter((n) => Number.isFinite(n) && n > 0);
  }
  return [];
}

function safeFloat(val: string, fallback = 0): number {
  if (!val) return fallback;
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function safeOdds(val: string, fallback: number): number {
  const n = safeFloat(val, fallback);
  return n > 1.01 ? n : fallback;
}

function finalizeLoadedRaces(rawRaces: RawRace[], t0: number): LoadedDataset {
  const horseCounts = new Map<string, number>();
  const datesSet = new Set<string>();
  let totalRunners = 0;

  // Sort races strictly chronologically for zero-leakage Walk-Forward
  const races = rawRaces
    .filter((r) => r.runners && r.runners.length >= 2)
    .map((r) => {
      datesSet.add(r.raceDate);
      if (r.runnersCount < r.runners.length) {
        r.runnersCount = r.runners.length;
      }
      if (r.officialOrder.length === 0 && r.isFinished) {
        const ordered = r.runners
          .filter((ru) => ru.finishPosition !== null && ru.finishPosition > 0)
          .sort((a, b) => (a.finishPosition || 99) - (b.finishPosition || 99));
        r.officialOrder = ordered.map((ru) => ru.numPmu);
      }
      if (r.officialOrder.length > 0) {
        const posByNum = new Map<number, number>();
        r.officialOrder.forEach((num, idx) => posByNum.set(num, idx + 1));
        for (const ru of r.runners) {
          if (ru.finishPosition === null) {
            const p = posByNum.get(ru.numPmu);
            if (p !== undefined) ru.finishPosition = p;
          }
        }
      }
      r.runners.sort((a, b) => a.numPmu - b.numPmu);
      for (const ru of r.runners) {
        horseCounts.set(ru.horseName, (horseCounts.get(ru.horseName) || 0) + 1);
        totalRunners++;
      }
      return r;
    })
    .sort((a, b) => {
      if (a.raceDate !== b.raceDate) return a.raceDate < b.raceDate ? -1 : 1;
      if (a.startTime !== b.startTime) return a.startTime < b.startTime ? -1 : 1;
      return a.raceId - b.raceId;
    });

  // Preserve real PMU Quinté+ event flags when present; backfill at most 1 FRA event race/day for dates without one
  const hasEventByDate = new Set<string>();
  for (const r of races) {
    if (r.isEventRace) hasEventByDate.add(r.raceDate);
  }
  const eventCandidateByDate = new Map<string, RawRace>();
  for (const r of races) {
    if (hasEventByDate.has(r.raceDate)) continue;
    if (r.country !== 'FRA' || r.runnersCount < 14) continue;
    const prev = eventCandidateByDate.get(r.raceDate);
    if (!prev) {
      eventCandidateByDate.set(r.raceDate, r);
      continue;
    }
    const rIsR1 = r.reunionNum === 1 ? 1 : 0;
    const prevIsR1 = prev.reunionNum === 1 ? 1 : 0;
    if (rIsR1 > prevIsR1) {
      eventCandidateByDate.set(r.raceDate, r);
    } else if (rIsR1 === prevIsR1) {
      if (r.allocation > prev.allocation || (r.allocation === prev.allocation && r.courseNum < prev.courseNum)) {
        eventCandidateByDate.set(r.raceDate, r);
      }
    }
  }
  for (const evRace of eventCandidateByDate.values()) {
    evRace.isEventRace = true;
  }

  let repeatHorses = 0;
  for (const count of horseCounts.values()) {
    if (count > 1) repeatHorses++;
  }

  const sortedDates = Array.from(datesSet).sort();
  return {
    races,
    totalRunners,
    uniqueHorses: horseCounts.size,
    repeatHorses,
    dateStart: sortedDates[0] || '',
    dateEnd: sortedDates[sortedDates.length - 1] || '',
    baseArchiveEndDate: sortedDates[sortedDates.length - 1] || '',
    raceDays: sortedDates.length,
    loadTimeMs: Math.round(performance.now() - t0),
  };
}

export function loadHistoricalDataset(datasetRelativePath = DEFAULT_HISTORICAL_DATASET_PATH): LoadedDataset {
  const t0 = performance.now();
  const absPath = path.resolve(process.cwd(), datasetRelativePath);

  if (absPath.endsWith('.json.gz') || absPath.endsWith('.json')) {
    const rawBuf = fs.readFileSync(absPath);
    const jsonText = absPath.endsWith('.gz') ? zlib.gunzipSync(rawBuf).toString('utf8') : rawBuf.toString('utf8');
    const parsed = JSON.parse(jsonText);
    const rawRaces: RawRace[] = Array.isArray(parsed) ? parsed : Array.isArray(parsed?.races) ? parsed.races : [];
    return finalizeLoadedRaces(rawRaces, t0);
  }

  const content = fs.readFileSync(absPath, 'utf8');
  const lines = content.split(/\r?\n/);

  const racesMap = new Map<number, RawRace>();
  const datesSet = new Set<string>();

  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    if (!line || line.length < 20) continue;
    const cols = parseCsvLine(line);
    if (cols.length < 44) continue;

    const raceId = Number(cols[0]);
    if (!Number.isFinite(raceId)) continue;

    let race = racesMap.get(raceId);
    if (!race) {
      const raceDate = cols[2];
      datesSet.add(raceDate);
      race = {
        raceId,
        raceKey: cols[1],
        raceDate,
        reunionNum: Number(cols[3]) || 1,
        courseNum: Number(cols[4]) || 1,
        hippodrome: cols[5] || 'INCONNU',
        country: cols[6] || 'FRA',
        title: cols[7] || `Course ${cols[1]}`,
        discipline: normalizeDiscipline(cols[8] || 'ATTELE'),
        distance: Number(cols[9]) || 2100,
        allocation: Number(cols[10]) || 0,
        corde: (cols[11] || 'GAUCHE').toUpperCase(),
        runnersCount: Number(cols[12]) || 0,
        going: cols[13] || 'Bon',
        weather: cols[14] || 'Clair',
        startTime: cols[15] || `${raceDate}T13:00:00.000Z`,
        isFinished: cols[16] === 'true',
        isEventRace: false,
        officialOrder: parseOrder(cols[17]),
        legacyConfidence: safeFloat(cols[43], 55),
        legacyBrier: safeFloat(cols[44], 0),
        legacyStake: safeFloat(cols[45], 0),
        legacyReturn: safeFloat(cols[46], 0),
        legacyHitSg: cols[47] === 'true',
        legacyHitSp: cols[48] === 'true',
        legacyHitCouple: cols[49] === 'true',
        legacyHit2s4: cols[50] === 'true',
        legacyHitTrio: cols[51] === 'true',
        legacyHitQuinte: cols[52] === 'true',
        runners: [],
      };
      racesMap.set(raceId, race);
    }

    const currentOdds = safeOdds(cols[41], safeOdds(cols[40], safeOdds(cols[39], safeOdds(cols[38], 15))));
    const morningOdds = safeOdds(cols[38], currentOdds);
    const t30Odds = safeOdds(cols[39], morningOdds);
    const t5Odds = safeOdds(cols[40], t30Odds);
    const finRaw = cols[42]?.trim();
    const finishPosition = finRaw ? Number(finRaw) : null;

    const horseName = (cols[20] || 'INCONNU').trim();

    race.runners.push({
      runnerId: Number(cols[18]) || i,
      numPmu: Number(cols[19]) || race.runners.length + 1,
      horseName,
      age: Number(cols[21]) || 4,
      sex: cols[22] || 'H',
      musique: cols[23] || '',
      earnings: safeFloat(cols[24], 0),
      racesCount: Number(cols[25]) || 0,
      winsCount: Number(cols[26]) || 0,
      placesCount: Number(cols[27]) || 0,
      shoeing: (cols[28] || 'F').trim().toUpperCase(),
      blinkers: (cols[29] || 'SANS').trim().toUpperCase(),
      jockeyDriver: (cols[30] || 'Inconnu').trim(),
      trainer: (cols[31] || 'Inconnu').trim(),
      jockeyWinRate: safeFloat(cols[32], 0.1),
      trainerWinRate: safeFloat(cols[33], 0.1),
      duoSynergy: safeFloat(cols[34], 0.12),
      stallOrPost: Number(cols[35]) || 1,
      handicapDistance: Number(cols[36]) || race.distance,
      isDebutant: cols[37] === 'true',
      morningOdds,
      t30Odds,
      t5Odds,
      currentOdds,
      finishPosition: finishPosition && Number.isFinite(finishPosition) && finishPosition > 0 ? finishPosition : null,
    });
  }

  return finalizeLoadedRaces(Array.from(racesMap.values()), t0);
}
