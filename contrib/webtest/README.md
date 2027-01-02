# Web console tests

Browser tests for the web console of `orangu-server`. Nothing here is part of
a build or a release.

## Running

Needs Node.js 22 or later, and an `orangu-server` built from this tree.

```sh
cargo build --profile release-with-debug --bin orangu-server
cd contrib/webtest
npm ci
npx playwright install chromium firefox   # once
npx playwright test
```

The newest `orangu-server` under `target` is tested, or the one named by
`ORANGU_SERVER`.

| | |
|---|---|
| One browser | `npx playwright test --project=chromium` |
| One file | `npx playwright test tests/chat.spec.js` |
| One test | `npx playwright test -g "wrong password"` |
| Watch it happen | `npx playwright test --headed --workers=1` |
| Step through it | `npx playwright test --debug` |
| Look for one that fails now and then | `npx playwright test --repeat-each=10` |
| See what a failed test saw | `npx playwright show-report` |
| List the functions of `app.js` no test enters | `COVERAGE=1 npx playwright test --project=chromium && npm run coverage` |

## What is where

| | |
|---|---|
| `tests/sign-in.spec.js` | The password, sign-out, and what is closed without it |
| `tests/keycloak.spec.js` | Signing in through Keycloak, whose chats are whose, and what takes an admin |
| `tests/chat.spec.js` | Asking, stopping, editing, regenerating, statistics, failures |
| `tests/history.spec.js` | Reopening, searching, renaming, branching and deleting chats |
| `tests/answers.spec.js` | Markdown, code, math, diagrams, copying, saving, preview |
| `tests/attachments.spec.js` | Files and pictures sent along with a question |
| `tests/settings.spec.js` | Chat settings, MCP servers, models, monitor |
| `tests/media.spec.js` | Image, video, audio, speech and workers |
| `tests/page.spec.js` | Theme, keyboard, screen sizes, names for screen readers |
| `lib/server.js` | Starts one `orangu-server`, with a home directory of its own |
| `lib/keycloak.js` | A stand-in for Keycloak |
| `lib/console.js` | The page, as the tests speak of it |
| `lib/model.js`, `lib/replies.js` | The model, and what it says |

Each test starts its own server, so tests can run side by side and none sees
what another left behind. A test also fails when the page throws an error
that nothing catches.

The panes in `media.spec.js` need models far too large for a test. There, the
server's description of the model is made up in the test, and the page is real.

## The model

`lib/model.js` writes a GGUF that the engine loads like any other. Every token
in it leads to exactly one next token, so its answers are scripts: a question
with `[code]` in it gets the reply called `code` in `lib/replies.js`, and any
other question gets the default one. To add an answer, add it there.
`npm run model` writes the file on its own, for use with another server.
