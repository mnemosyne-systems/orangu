// A stand-in for Keycloak: one realm, a sign-in page that asks only for a
// name, and the endpoints orangu-server speaks to.
import { createHash, randomUUID } from "node:crypto";
import { createServer } from "node:http";

export const CLIENT = "console";

const jwt = (claims) => `e30.${Buffer.from(JSON.stringify(claims)).toString("base64url")}.unsigned`;

export class Keycloak {
  // `users`: the realm roles of each, by name.
  static async start(users) {
    const keycloak = new Keycloak();
    keycloak.users = users;
    keycloak.codes = new Map();
    keycloak.server = createServer((req, res) => keycloak.#answer(req, res));
    await new Promise((resolve) => keycloak.server.listen(0, "127.0.0.1", resolve));
    keycloak.url = `http://127.0.0.1:${keycloak.server.address().port}`;
    keycloak.issuer = `${keycloak.url}/realms/orangu`;
    return keycloak;
  }

  // The `[keycloak]` section that uses it.
  section(...lines) {
    return ["[keycloak]", `url = ${this.url}`, "realm = orangu", `client_id = ${CLIENT}`, ...lines];
  }

  async stop() {
    this.server.closeAllConnections();
    await new Promise((resolve) => this.server.close(resolve));
  }

  async #answer(req, res) {
    const url = new URL(req.url, this.url);
    const path = url.pathname.replace("/realms/orangu", "");
    let body = "";
    for await (const chunk of req) body += chunk;
    const form = new URLSearchParams(body);
    const json = (status, value) => res.writeHead(status, { "Content-Type": "application/json" }).end(JSON.stringify(value));
    const page = (html) => res.writeHead(200, { "Content-Type": "text/html" }).end(html);

    if (path === "/.well-known/openid-configuration") {
      return json(200, {
        issuer: this.issuer,
        authorization_endpoint: `${this.issuer}/auth`,
        token_endpoint: `${this.issuer}/token`,
        end_session_endpoint: `${this.issuer}/logout`,
      });
    }
    if (path === "/auth" && req.method === "GET") {
      return page(`<title>Keycloak</title><form method="post"><input name="user"><button>Log in</button></form>`);
    }
    if (path === "/auth") {
      const asked = url.searchParams;
      const code = randomUUID();
      this.codes.set(code, { user: form.get("user"), asked });
      const back = new URL(asked.get("redirect_uri"));
      back.searchParams.set("state", asked.get("state"));
      if (form.get("user")) back.searchParams.set("code", code);
      else back.searchParams.set("error", "access_denied");
      return res.writeHead(302, { Location: back.href }).end();
    }
    if (path === "/token") {
      const { user, asked } = this.codes.get(form.get("code")) ?? {};
      this.codes.delete(form.get("code"));
      const proof = createHash("sha256").update(form.get("code_verifier") ?? "").digest("base64url");
      if (!user || proof !== asked.get("code_challenge") || form.get("redirect_uri") !== asked.get("redirect_uri")) {
        return json(400, { error: "invalid_grant" });
      }
      const exp = Math.floor(Date.now() / 1000) + 60;
      const id = { iss: this.issuer, aud: CLIENT, azp: CLIENT, sub: `id-of-${user}`, name: user, nonce: asked.get("nonce"), exp };
      return json(200, { id_token: jwt(id), access_token: jwt({ realm_access: { roles: this.users[user] ?? [] } }) });
    }
    if (path === "/logout") {
      return page(`<title>Logged out</title><a href="${url.searchParams.get("post_logout_redirect_uri")}">Back</a>`);
    }
    res.writeHead(404).end();
  }
}
