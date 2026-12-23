// A real orangu-server for one test: its own home directory, configuration,
// ports and chats, so no test sees what another left behind.
import { spawn } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { writeVirtual } from "./model.js";

function freePort() {
  return new Promise((resolve, reject) => {
    const probe = createServer();
    probe.on("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const { port } = probe.address();
      probe.close(() => resolve(port));
    });
  });
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export class Server {
  // `web` and `sections` are lines of the configuration file; `models` names
  // the copies of the test model its models directory holds; `documents` maps
  // file names to texts, which a virtual model called handbook reads.
  static async start({ web = [], sections = [], models = ["webtest.gguf"], documents = null } = {}) {
    // Another program can take a port between finding it free and using it.
    for (let attempt = 1; ; attempt++) {
      const server = new Server();
      try {
        await server.#start({ web, sections, models, documents });
        return server;
      } catch (err) {
        await server.stop();
        if (attempt === 3) throw err;
      }
    }
  }

  async #start({ web, sections, models, documents }) {
    this.home = mkdtempSync(join(tmpdir(), "orangu-webtest-"));
    this.models = join(this.home, "models");
    this.config = join(this.home, "orangu-server.conf");
    mkdirSync(this.models);
    for (const name of models) {
      copyFileSync(join(process.env.ORANGU_WEBTEST_MODELS, "webtest.gguf"), join(this.models, name));
    }
    if (documents) {
      this.documents = join(this.home, "documents");
      mkdirSync(this.documents);
      for (const [name, text] of Object.entries(documents)) writeFileSync(join(this.documents, name), text);
      writeVirtual(join(this.models, "handbook.gguf"), "handbook", models[0]);
      sections = [...sections, "[virtual:directory:handbook]", "model = handbook.gguf", `path = ${this.documents}`];
    }
    const [api, port] = [await freePort(), await freePort()];
    this.port = port;
    this.url = `http://127.0.0.1:${port}`;
    writeFileSync(
      this.config,
      [
        "[orangu-server]", `models = ${this.models}`, "host = 127.0.0.1", `port = ${api}`, "backend = cpu", "threads = 2", "",
        "[web]", "host = 127.0.0.1", `port = ${port}`, ...web, "",
        ...sections, "",
      ].join("\n"),
    );
    this.output = "";
    // No setting of the person running the tests reaches the server.
    const env = Object.fromEntries(Object.entries(process.env).filter(([key]) => !/^(ORANGU|HF)_/.test(key)));
    // Nor does it reach the Hub: a download fails at once, on this machine.
    Object.assign(env, { HOME: this.home, USERPROFILE: this.home, HF_ENDPOINT: "http://127.0.0.1:9" });
    this.process = spawn(process.env.ORANGU_SERVER, ["-c", this.config, join(this.models, models[0])], { cwd: this.home, env });
    const keep = (chunk) => (this.output += chunk);
    this.process.stdout.on("data", keep);
    this.process.stderr.on("data", keep);
    this.exited = new Promise((resolve) => this.process.on("close", resolve));
    this.process.on("error", keep);

    const deadline = Date.now() + 20_000;
    while (Date.now() < deadline && this.process.exitCode === null) {
      try {
        await fetch(`${this.url}/static/app.css`);
        return;
      } catch {
        await sleep(50);
      }
    }
    throw new Error(`orangu-server did not start:\n${this.output}`);
  }

  readConfig() {
    return readFileSync(this.config, "utf8");
  }

  async stop() {
    if (this.process) {
      this.process.kill();
      const forced = setTimeout(() => this.process.kill("SIGKILL"), 5000);
      await this.exited;
      clearTimeout(forced);
    }
    if (this.home) rmSync(this.home, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
}
