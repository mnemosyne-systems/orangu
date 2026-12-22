// Once per run: finds the server to test and writes the test model.
import { existsSync, mkdirSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { clearCoverage } from "./coverage.js";
import { writeModel } from "./model.js";

const here = dirname(fileURLToPath(import.meta.url));
const exe = process.platform === "win32" ? "orangu-server.exe" : "orangu-server";

function findServer() {
  if (process.env.ORANGU_SERVER) return process.env.ORANGU_SERVER;
  const target = process.env.CARGO_TARGET_DIR ?? join(here, "../../../target");
  const built = ["release", "release-with-debug", "debug"]
    .map((profile) => join(target, profile, exe))
    .filter(existsSync)
    .sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs);
  if (!built.length) {
    throw new Error("no orangu-server found: run `cargo build --release --bin orangu-server`, or set ORANGU_SERVER to one");
  }
  return built[0];
}

export default function setup() {
  process.env.ORANGU_SERVER = findServer();
  const dir = join(here, "../test-results/models");
  mkdirSync(dir, { recursive: true });
  process.env.ORANGU_WEBTEST_MODELS = dir;
  writeModel(join(dir, "webtest.gguf"));
  if (process.env.COVERAGE) clearCoverage();
  console.log(`Testing ${process.env.ORANGU_SERVER}`);
}
