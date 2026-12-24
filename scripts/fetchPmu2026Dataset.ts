import fs from 'fs';
import path from 'path';
import zlib from 'zlib';
import type { Discipline } from '../src/types/turf.ts';
import type { RawRace, RawRaceRealPayouts, RawRunner } from '../server/engine/csvLoader.ts';

const PMU_BASE = 'https://online.turfinfo.api.pmu.fr/rest/client/61/programme';
const OUT_GZ_PATH = path.resolve(process.cwd(), 'public', 'assets', 'pmu-2026-full.json.gz');
const CHECKPOINT_DIR = path.resolve(process.cwd(), 'data', 'pmu-2026-chunks');

const START_DATE = '2026-01-01';
const END_DATE = '2026-12-23';
const PROG_CONCURRENCY = 20;
const RACE_CONCURRENCY = 36;

function isoToPmuDate(isoDate: string): string {
  const [y, m, d] = isoDate.split('-');
  return `${d}${m}${y}`;
}

function listIsoDates(startIso: string, endIso: string): string[] {
  const out: string[] = [];
  const cur = new Date(`${startIso}T12:00:00Z`);
  const end = new Date(`${endIso}T12:00:00Z`);
  while (cur <= end) {
    const y = cur.getUTCFullYear();
    const m = String(cur.getUTCMonth() + 1).padStart(2, '0');
    const d = String(cur.getUTCDate()).padStart(2, '0');
    out.push(`${y}-${m}-${d}`);
    cur.setUTCDate(cur.getUTCDate() + 1);
  }
  return out;
}

function normalizeDiscipline(raw: unknown): Discipline {
  const up = String(raw || '').trim().toUpperCase();
  if (up.startsWith('ATT')) return 'ATTELE';
  if (up.startsWith('MON')) return 'MONTE';
  if (up.startsWith('PLA')) return 'PLAT';
  return 'OBSTACLE';
}

function normalizeShoeing(raw: unknown): string {
  const up = String(raw || '').trim().toUpperCase();
  if (up.includes('QUATRE') || up === 'D4') return 'D4';
  if (up.includes('ANTERIEURS') || up === 'DA') return 'DA';
  if (up.includes('POSTERIEURS') || up === 'DP') return 'DP';
  return 'F';
}

function normalizeBlinkers(raw: unknown): string {
  const up = String(raw || '').trim().toUpperCase();
  if (!up || up.includes('SANS')) return 'SANS';
  if (up.includes('AUSTRALIENNE')) return 'AUSTRALIENNES';
  return 'OEILLERES';
}

function normalizeSex(raw: unknown): string {
  const up = String(raw || '').trim().toUpperCase();
  if (up.startsWith('F') || up.startsWith('J')) return 'F';
  if (up.startsWith('M') || up.startsWith('E')) return 'M';
  return 'H';
}

function flattenArrivee(raw: unknown): number[] {
  if (!Array.isArray(raw)) return [];
  const out: number[] = [];
  for (const item of raw) {
    if (Array.isArray(item)) {
      for (const n of item) {
        const num = Number(n);
        if (Number.isFinite(num) && num > 0) out.push(num);
      }
    } else {
      const num = Number(item);
      if (Number.isFinite(num) && num > 0) out.push(num);
    }
  }
  return out;
}

function isDefinitiveArrivalStatus(rawStatus: unknown, officialOrder: number[]): boolean {
  const up = String(rawStatus || '').trim().toUpperCase();
  if (up.includes('ARRIVEE_DEFINITIVE')) return true;
  if ((up === 'FIN_COURSE' || up.includes('TERMINEE')) && officialOrder.length >= 2) return true;
  return false;
}

function parsePmuOdds(rapportObj: any): number | null {
  const raw = Number(rapportObj?.rapport);
  if (!Number.isFinite(raw) || raw <= 1.01) return null;
  return Number(raw.toFixed(2));
}

function parseTrainerAdvice(raw: unknown): 'POSITIF' | 'NEUTRE' | 'NEGATIF' | undefined {
  const up = String(raw || '').trim().toUpperCase();
  if (up === 'POSITIF' || up === 'NEUTRE' || up === 'NEGATIF') return up;
  return undefined;
}

function parseOptionalTrend(rapportObj: any): number | undefined {
  const v = Number(rapportObj?.nombreIndicateurTendance);
  return Number.isFinite(v) ? Number(v.toFixed(2)) : undefined;
}

function parseFinitePositive(raw: unknown): number | undefined {
  const n = Number(raw);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

function parseFiniteNonNeg(raw: unknown): number | undefined {
  const n = Number(raw);
  return Number.isFinite(n) && n >= 0 ? n : undefined;
}

function parseCombiNums(raw: unknown): number[] {
  if (Array.isArray(raw)) {
    return raw.map((x) => Number(x)).filter((n) => Number.isFinite(n) && n > 0);
  }
  const str = String(raw || '').trim();
  if (!str) return [];
  const matches = str.match(/\d+/g);
  if (!matches) return [];
  return matches.map((m) => Number(m)).filter((n) => Number.isFinite(n) && n > 0);
}

function sortedComboKey(nums: number[]): string {
  return [...nums].sort((a, b) => a - b).join('-');
}

function orderedComboKey(nums: number[]): string {
  return nums.join('-');
}

function parseDefinitivePayoutsPayload(json: any): RawRaceRealPayouts | undefined {
  const blocks: any[] = Array.isArray(json)
    ? json
    : Array.isArray(json?.rapportsDefinitifs)
      ? json.rapportsDefinitifs
      : Array.isArray(json?.rapports)
        ? json.rapports
        : [];
  if (blocks.length === 0) return undefined;

  const out: RawRaceRealPayouts = {};
  let hasAny = false;

  for (const blk of blocks) {
    const rawType = String(blk?.typePari || '').trim().toUpperCase();
    const typePari = rawType.startsWith('E_') ? rawType.slice(2) : rawType;
    const rapports: any[] = Array.isArray(blk?.rapports) ? blk.rapports : [];
    for (const rp of rapports) {
      const divCents = Number(rp?.dividendePourUnEuro ?? rp?.dividende);
      if (!Number.isFinite(divCents) || divCents < 100) continue;
      const mult = Number((divCents / 100).toFixed(2));
      const nums = parseCombiNums(rp?.combinaison);
      const lib = String(rp?.libelle || '').toUpperCase();

      if (typePari === 'SIMPLE_GAGNANT' && nums.length === 1) {
        if (!out.simpleGagnant) out.simpleGagnant = {};
        out.simpleGagnant[String(nums[0])] = mult;
        hasAny = true;
      } else if (typePari === 'SIMPLE_PLACE' && nums.length === 1) {
        if (!out.simplePlace) out.simplePlace = {};
        out.simplePlace[String(nums[0])] = mult;
        hasAny = true;
      } else if (typePari === 'COUPLE_GAGNANT' && nums.length >= 2) {
        if (!out.coupleGagnant) out.coupleGagnant = {};
        out.coupleGagnant[sortedComboKey(nums)] = mult;
        hasAny = true;
      } else if (typePari === 'COUPLE_PLACE' && nums.length >= 2) {
        if (!out.couplePlace) out.couplePlace = {};
        out.couplePlace[sortedComboKey(nums)] = mult;
        hasAny = true;
      } else if (typePari === 'COUPLE_ORDRE' && nums.length >= 2) {
        if (!out.coupleOrdre) out.coupleOrdre = {};
        out.coupleOrdre[orderedComboKey(nums)] = mult;
        hasAny = true;
      } else if (typePari === 'DEUX_SUR_QUATRE') {
        if (!out.deuxSurQuatre || mult > 1) {
          out.deuxSurQuatre = mult;
          hasAny = true;
        }
      } else if (typePari === 'TRIO' && nums.length >= 3) {
        if (!out.trio) out.trio = {};
        out.trio[sortedComboKey(nums)] = mult;
        hasAny = true;
      } else if (typePari === 'TRIO_ORDRE' && nums.length >= 3) {
        if (!out.trioOrdre) out.trioOrdre = {};
        out.trioOrdre[orderedComboKey(nums)] = mult;
        hasAny = true;
      } else if (typePari.startsWith('MULTI') || typePari.startsWith('MINI_MULTI')) {
        const match = lib.match(/EN\s*([4567])/) || typePari.match(/([4567])/);
        const k = match?.[1];
        if (k) {
          if (!out.multi) out.multi = {};
          out.multi[k] = mult;
          hasAny = true;
        }
      } else if (typePari === 'PICK5') {
        if (!lib.includes('ORDRE') || lib.includes('DESORDRE')) {
          if (!out.pick5 || lib.includes('DESORDRE')) {
            out.pick5 = mult;
            hasAny = true;
          }
        }
      } else if (typePari === 'QUINTE_PLUS') {
        if (lib.includes('DESORDRE')) {
          out.quinteDesordre = mult;
          hasAny = true;
        }
      }
    }
  }
  return hasAny ? out : undefined;
}

let nextAllowedReqAt = 0;
let globalCooldownUntil = 0;
let consecutive403 = 0;
const MIN_REQ_INTERVAL_MS = 18; // ~55 req/s max (well below CloudFront ~140 req/s burst trigger)

async function waitPacedSlot(): Promise<void> {
  for (;;) {
    const now = Date.now();
    if (now < globalCooldownUntil) {
      await new Promise((r) => setTimeout(r, globalCooldownUntil - now + 200));
      continue;
    }
    const target = Math.max(now, nextAllowedReqAt);
    nextAllowedReqAt = target + MIN_REQ_INTERVAL_MS;
    const waitMs = target - now;
    if (waitMs > 0) {
      await new Promise((r) => setTimeout(r, waitMs));
    }
    if (Date.now() >= globalCooldownUntil) return;
  }
}

async function fetchJsonRetry(url: string, retries = 5): Promise<any | null> {
  for (let attempt = 0; attempt <= retries; attempt++) {
    await waitPacedSlot();
    try {
      const res = await fetch(url, {
        headers: { Accept: 'application/json' },
        signal: AbortSignal.timeout(10000),
      });
      if (res.status === 404 || res.status === 204) {
        consecutive403 = 0;
        return null;
      }
      if (res.ok) {
        consecutive403 = 0;
        return await res.json();
      }
      if (res.status === 403 || res.status === 429) {
        const now = Date.now();
        if (now >= globalCooldownUntil) {
          consecutive403++;
          const coolMs = Math.min(75000, 35000 + consecutive403 * 10000);
          globalCooldownUntil = now + coolMs;
          console.warn(
            `[PMU 2026] HTTP ${res.status} rate-limit hit -> pausing all workers for ${(coolMs / 1000).toFixed(0)}s...`,
          );
        }
        continue;
      }
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 350 * (attempt + 1)));
      }
    } catch {
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 400 * (attempt + 1)));
      }
    }
  }
  return null;
}

interface CourseStub {
  isoDate: string;
  ddmmyyyy: string;
  rNum: number;
  cNum: number;
  raceKey: string;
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
  isEventRace: boolean;
  officialOrder: number[];
}

async function fetchDayRaces(isoDate: string): Promise<RawRace[]> {
  const chunkFile = path.join(CHECKPOINT_DIR, `${isoDate}.json`);
  if (fs.existsSync(chunkFile)) {
    try {
      const cached = JSON.parse(fs.readFileSync(chunkFile, 'utf8'));
      if (Array.isArray(cached)) return cached as RawRace[];
    } catch {
      // re-fetch corrupted chunk
    }
  }

  const ddmmyyyy = isoToPmuDate(isoDate);
  const prog = await fetchJsonRetry(`${PMU_BASE}/${ddmmyyyy}?specialisation=OFFLINE`, 4);
  if (!prog || !prog.programme) {
    console.warn(`[PMU 2026] Warning: programme fetch failed for ${isoDate} (not caching empty chunk)`);
    return [];
  }
  const reunions: any[] = prog.programme.reunions || [];
  if (reunions.length === 0) {
    fs.writeFileSync(chunkFile, '[]', 'utf8');
    return [];
  }

  const stubs: CourseStub[] = [];
  for (const reunion of reunions) {
    const rNum = Number(reunion.numOfficiel) || 1;
    const hippodrome = String(
      reunion.hippodrome?.libelleCourt || reunion.hippodrome?.libelleLong || 'PMU',
    )
      .trim()
      .toUpperCase();
    const country = String(reunion.pays?.code || 'FRA')
      .trim()
      .toUpperCase();
    const weather = String(reunion.meteo?.nebulositeLibelleCourt || 'Clair').trim();

    for (const course of reunion.courses || []) {
      if (course?.courseExclusiveInternet === true) continue;
      const officialOrder = flattenArrivee(course.ordreArrivee);
      if (!isDefinitiveArrivalStatus(course.statut, officialOrder)) continue;
      const cNum = Number(course.numOrdre) || 1;
      const parisList: any[] = Array.isArray(course.paris) ? course.paris : [];
      const isEventRace = parisList.some((p) => String(p?.typePari || '').includes('QUINTE_PLUS'));
      const startMs = Number(course.heureDepart);
      const startTime =
        Number.isFinite(startMs) && startMs > 0
          ? new Date(startMs).toISOString()
          : `${isoDate}T13:00:00.000Z`;
      const rawCorde = String(course.corde || '').toUpperCase();
      const corde = rawCorde.includes('DROITE') ? 'DROITE' : 'GAUCHE';
      const going = String(
        course.penetrometre?.intitule || course.typePiste || 'Bon',
      ).trim();

      stubs.push({
        isoDate,
        ddmmyyyy,
        rNum,
        cNum,
        raceKey: `${ddmmyyyy}-R${rNum}-C${cNum}`,
        hippodrome,
        country,
        title: String(course.libelle || `Course R${rNum}C${cNum}`).trim(),
        discipline: normalizeDiscipline(course.discipline),
        distance: Number(course.distance) || 2100,
        allocation: Number(course.montantPrix) || 0,
        corde,
        runnersCount: Number(course.nombreDeclaresPartants) || 0,
        going,
        weather,
        startTime,
        isEventRace,
        officialOrder,
      });
    }
  }

  const races: RawRace[] = [];
  let cursor = 0;
  const worker = async () => {
    while (cursor < stubs.length) {
      const s = stubs[cursor++];
      const [pJson, rJson] = await Promise.all([
        fetchJsonRetry(
          `${PMU_BASE}/${s.ddmmyyyy}/R${s.rNum}/C${s.cNum}/participants?specialisation=OFFLINE`,
          2,
        ),
        fetchJsonRetry(
          `${PMU_BASE}/${s.ddmmyyyy}/R${s.rNum}/C${s.cNum}/rapports-definitifs?specialisation=OFFLINE`,
          2,
        ),
      ]);
      const rawParticipants: any[] = Array.isArray(pJson?.participants) ? pJson.participants : [];
      const active = rawParticipants.filter(
        (p) => !String(p?.statut || '').toUpperCase().includes('NON_PARTANT'),
      );
      if (active.length < 2) continue;

      const realPayouts = rJson ? parseDefinitivePayoutsPayload(rJson) : undefined;
      const runners: RawRunner[] = active
        .map((p) => {
          const numPmu = Number(p.numPmu) || 1;
          const directOdds = parsePmuOdds(p.dernierRapportDirect);
          const refOdds = parsePmuOdds(p.dernierRapportReference);
          const currentOdds = directOdds ?? refOdds ?? 15;
          const morningOdds = refOdds ?? currentOdds;
          const posFromOrder = s.officialOrder.indexOf(numPmu);
          const pFinish = Number(p.ordreArrivee);
          const finishPosition =
            posFromOrder >= 0
              ? posFromOrder + 1
              : Number.isFinite(pFinish) && pFinish > 0
                ? pFinish
                : null;

          const rawGains = Number(p.gainsParticipant?.gainsCarriere);
          const earnings = Number.isFinite(rawGains) ? Math.round(rawGains / 100) : 0;
          const rawRecent = Number(p.gainsParticipant?.gainsAnneeEnCours);
          const recentYearEarnings = Number.isFinite(rawRecent) ? Math.round(rawRecent / 100) : undefined;

          const rawWeight = parseFinitePositive(p?.handicapPoids);
          const handicapWeightKg = rawWeight !== undefined ? Number((rawWeight / 10).toFixed(1)) : undefined;
          const rawCondWeight = parseFinitePositive(p?.poidsConditionMonte);
          const weightAllowanceKg =
            rawWeight !== undefined && rawCondWeight !== undefined && rawWeight > rawCondWeight
              ? Number(((rawWeight - rawCondWeight) / 10).toFixed(1))
              : undefined;
          const rawRedKm = parseFinitePositive(p?.reductionKilometrique);
          const reductionKm = rawRedKm !== undefined ? Number((rawRedKm / 1000).toFixed(2)) : undefined;
          const rawRec = parseFinitePositive(p?.recordAbsolu);
          const parsedRec = rawRec !== undefined ? Number((rawRec / 1000).toFixed(2)) : undefined;
          const recordRedKm = parsedRec !== undefined && parsedRec > 60 && parsedRec < 115 ? parsedRec : undefined;

          const runner: RawRunner = {
            runnerId: 0,
            numPmu,
            horseName: String(p.nom || `CHEVAL ${numPmu}`).trim(),
            age: Number(p.age) || 4,
            sex: normalizeSex(p.sexe),
            musique: String(p.musique ?? ''),
            earnings,
            racesCount: Number(p.nombreCourses) || 0,
            winsCount: Number(p.nombreVictoires) || 0,
            placesCount: Number(p.nombrePlaces) || 0,
            shoeing: normalizeShoeing(p.deferre),
            blinkers: normalizeBlinkers(p.oeilleres),
            jockeyDriver: String(p.driver || p.jockey || 'Inconnu').trim(),
            trainer: String(p.entraineur || 'Inconnu').trim(),
            jockeyWinRate: 0.1,
            trainerWinRate: 0.1,
            duoSynergy: 0.12,
            stallOrPost: Number(p.placeCorde) || numPmu,
            handicapDistance: Number(p.handicapDistance) || s.distance,
            isDebutant: Boolean(p.indicateurInedit),
            morningOdds,
            t30Odds: morningOdds,
            t5Odds: currentOdds,
            currentOdds,
            finishPosition,
          };

          const officialTrend = parseOptionalTrend(p.dernierRapportDirect);
          if (officialTrend !== undefined) runner.officialTrend = officialTrend;
          if (p.dernierRapportDirect?.grossePrise) runner.grossePrise = true;
          const trainerAdvice = parseTrainerAdvice(p.avisEntraineur);
          if (trainerAdvice) runner.trainerAdvice = trainerAdvice;
          if (p.driverChange === true) runner.driverChange = true;
          if (recentYearEarnings !== undefined) runner.recentYearEarnings = recentYearEarnings;
          if (Number(p.supplement) > 0) runner.supplemented = true;
          if (reductionKm !== undefined) runner.reductionKm = reductionKm;
          if (recordRedKm !== undefined) runner.recordRedKm = recordRedKm;
          const handicapValeur = parseFinitePositive(p?.handicapValeur);
          if (handicapValeur !== undefined) runner.handicapValeur = handicapValeur;
          if (handicapWeightKg !== undefined) runner.handicapWeightKg = handicapWeightKg;
          if (weightAllowanceKg !== undefined) runner.weightAllowanceKg = weightAllowanceKg;
          const p2 = parseFiniteNonNeg(p?.nombrePlacesSecond);
          if (p2 !== undefined) runner.placesSecond = p2;
          const p3 = parseFiniteNonNeg(p?.nombrePlacesTroisieme);
          if (p3 !== undefined) runner.placesThird = p3;

          return runner;
        })
        .sort((a, b) => a.numPmu - b.numPmu);

      let officialOrder = s.officialOrder;
      if (officialOrder.length === 0) {
        officialOrder = runners
          .filter((ru) => ru.finishPosition !== null && ru.finishPosition > 0)
          .sort((a, b) => (a.finishPosition || 99) - (b.finishPosition || 99))
          .map((ru) => ru.numPmu);
      }
      if (officialOrder.length < 2) continue;

      races.push({
        raceId: 0,
        raceKey: s.raceKey,
        raceDate: s.isoDate,
        reunionNum: s.rNum,
        courseNum: s.cNum,
        hippodrome: s.hippodrome,
        country: s.country,
        title: s.title,
        discipline: s.discipline,
        distance: s.distance,
        allocation: s.allocation,
        corde: s.corde,
        runnersCount: runners.length,
        going: s.going,
        weather: s.weather,
        startTime: s.startTime,
        isFinished: true,
        isEventRace: s.isEventRace,
        officialOrder,
        legacyConfidence: 55,
        legacyBrier: 0,
        legacyStake: 0,
        legacyReturn: 0,
        legacyHitSg: false,
        legacyHitSp: false,
        legacyHitCouple: false,
        legacyHit2s4: false,
        legacyHitTrio: false,
        legacyHitQuinte: false,
        runners,
        ...(realPayouts ? { realPayouts } : {}),
      });
    }
  };

  await Promise.all(Array.from({ length: Math.min(4, Math.max(1, stubs.length)) }, worker));
  if (stubs.length > 0 && races.length < Math.floor(stubs.length * 0.7)) {
    console.warn(
      `[PMU 2026] Warning: incomplete day ${isoDate} (${races.length}/${stubs.length} races) - not caching`,
    );
    return races;
  }
  races.sort((a, b) => a.startTime.localeCompare(b.startTime) || a.reunionNum - b.reunionNum || a.courseNum - b.courseNum);
  fs.writeFileSync(chunkFile, JSON.stringify(races), 'utf8');
  return races;
}

function getArg(prefix: string): string | undefined {
  const found = process.argv.find((a) => a.startsWith(prefix));
  return found ? found.slice(prefix.length) : undefined;
}

async function main() {
  const t0 = Date.now();
  fs.mkdirSync(CHECKPOINT_DIR, { recursive: true });
  fs.mkdirSync(path.dirname(OUT_GZ_PATH), { recursive: true });

  const buildOnly = process.argv.includes('--build-only');
  const startArg = getArg('--start=') || START_DATE;
  const endArg = getArg('--end=') || END_DATE;
  const batchDates = listIsoDates(startArg, endArg);

  if (!buildOnly) {
    const cachedCount = batchDates.filter((d) => fs.existsSync(path.join(CHECKPOINT_DIR, `${d}.json`))).length;
    console.log(
      `[PMU 2026] Fetching ${batchDates.length} days (${startArg} -> ${endArg}), already cached: ${cachedCount}`,
    );

    // 3 days x 6 race workers x 2 endpoints = max 36 concurrent HTTP requests (0 rate-limits)
    const DAY_CONC = 3;
    let cursor = 0;
    let doneDays = 0;
    let totalRacesRunning = 0;

    const dayWorker = async () => {
      while (cursor < batchDates.length) {
        const isoDate = batchDates[cursor++];
        const dayRaces = await fetchDayRaces(isoDate);
        doneDays++;
        totalRacesRunning += dayRaces.length;
        if (doneDays % 20 === 0 || doneDays === batchDates.length) {
          const elapsedSec = ((Date.now() - t0) / 1000).toFixed(1);
          console.log(
            `[PMU 2026] ${doneDays}/${batchDates.length} days (${isoDate}) | batchRaces=${totalRacesRunning} | ${elapsedSec}s`,
          );
        }
      }
    };

    await Promise.all(Array.from({ length: Math.min(DAY_CONC, PROG_CONCURRENCY) }, dayWorker));

    // If running a partial date range without --build-only, exit right after caching chunks
    if (startArg !== START_DATE || endArg !== END_DATE) {
      console.log(
        `[PMU 2026] Batch ${startArg} -> ${endArg} cached in ${((Date.now() - t0) / 1000).toFixed(1)}s (${totalRacesRunning} races).`,
      );
      return;
    }
  }

  // Merge strictly chronologically across all full-year dates from cached chunks
  const allDates = listIsoDates(START_DATE, END_DATE);
  const missingDays: string[] = [];
  const allRaces: RawRace[] = [];
  let nextRaceId = 1;
  let nextRunnerId = 1;
  let payoutsCount = 0;
  let fraCount = 0;

  for (const isoDate of allDates) {
    const chunkFile = path.join(CHECKPOINT_DIR, `${isoDate}.json`);
    if (!fs.existsSync(chunkFile)) {
      missingDays.push(isoDate);
      continue;
    }
    const dayRaces = JSON.parse(fs.readFileSync(chunkFile, 'utf8')) as RawRace[];
    for (const r of dayRaces) {
      r.raceId = nextRaceId++;
      for (const ru of r.runners) {
        ru.runnerId = nextRunnerId++;
      }
      if (r.realPayouts) payoutsCount++;
      if (r.country === 'FRA') fraCount++;
      allRaces.push(r);
    }
  }

  if (missingDays.length > 0) {
    console.warn(`[PMU 2026] Warning: ${missingDays.length} missing day chunks:`, missingDays.slice(0, 10));
  }

  const payload = {
    version: 1,
    source: 'PMU_API_2026_FULL',
    generatedAt: new Date().toISOString(),
    dateStart: allRaces[0]?.raceDate || START_DATE,
    dateEnd: allRaces[allRaces.length - 1]?.raceDate || END_DATE,
    racesCount: allRaces.length,
    races: allRaces,
  };

  const jsonBuf = Buffer.from(JSON.stringify(payload), 'utf8');
  const gzBuf = zlib.gzipSync(jsonBuf, { level: 9 });
  const tmpPath = `${OUT_GZ_PATH}.tmp`;
  fs.writeFileSync(tmpPath, gzBuf);
  fs.renameSync(tmpPath, OUT_GZ_PATH);

  console.log(
    `[PMU 2026] DONE in ${((Date.now() - t0) / 1000).toFixed(1)}s | races=${allRaces.length} (FRA=${fraCount}, withRealPayouts=${payoutsCount}, missingDays=${missingDays.length}) | raw=${(jsonBuf.length / 1024 / 1024).toFixed(1)}MB | gz=${(gzBuf.length / 1024 / 1024).toFixed(1)}MB -> ${OUT_GZ_PATH}`,
  );
}

main().catch((err) => {
  console.error('[PMU 2026] Fatal:', err);
  process.exit(1);
});
