// Which functions of app.js the last run with COVERAGE=1 never entered:
//   COVERAGE=1 npx playwright test --project=chromium && npm run coverage
import { readdirSync, readFileSync, rmSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "test-results", "coverage");

export function clearCoverage() {
  rmSync(DIR, { recursive: true, force: true });
}

export function saveCoverage(entries, id) {
  const script = entries.find((entry) => new URL(entry.url).pathname.endsWith("/app.js"));
  if (!script) return;
  mkdirSync(DIR, { recursive: true });
  const functions = script.functions.map(({ functionName, ranges }) => [functionName, ranges[0].startOffset, ranges[0].count]);
  writeFileSync(join(DIR, `${id}.json`), JSON.stringify(functions));
}

function report() {
  const functions = new Map();
  for (const file of readdirSync(DIR)) {
    for (const [name, start, count] of JSON.parse(readFileSync(join(DIR, file), "utf8"))) {
      const known = functions.get(start) ?? { name, count: 0 };
      known.count += count;
      functions.set(start, known);
    }
  }
  const named = [...functions.values()].filter(({ name }) => name);
  const missed = named.filter(({ count }) => count === 0).map(({ name }) => name);
  console.log(`${named.length - missed.length} of ${named.length} named functions entered`);
  if (missed.length) console.log(`never: ${missed.join(", ")}`);
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) report();
