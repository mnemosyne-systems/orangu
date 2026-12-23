// What the test model answers. A question holding `[name]` gets the reply of
// that name; `when` replaces that rule with a condition of the chat template's
// own, where `q` is the question and `turns` counts the questions so far.
// Any other question gets DEFAULT_REPLY.

// Text a test puts in an attached file, to see that it reaches the model.
export const FILE_NEEDLE = "banana-ledger-1853";

const F = "```";

export const DEFAULT_REPLY = { text: "Hello from the test model." };

// Given instead of the default to `[system]` when the chat has a system prompt.
export const SYSTEM_REPLY = { text: "I was given a system prompt." };

export const REPLIES = {
  file: { when: "'[file]' in q and 'FILE_NEEDLE' in q", text: "I can read the attached ledger." },
  passage: { when: "'<passage' in q and '[data]' in q", text: "I was given a passage." },
  second: { when: "'[turn]' in q and turns == 2", text: "This is the second question." },
  third: { when: "'[turn]' in q and turns == 3", text: "This is the third question." },
  turn: { text: "This is the first question." },
  one: { text: "Answer number one." },
  two: { text: "Answer number two." },
  // Never ends by itself: for stopping it, and for running into a limit.
  long: { repeat: true, text: Array.from({ length: 60 }, (_, i) => ` word${i}`).join("") },
  think: { text: "<think>First I weigh the options.</think>The answer is forty-two." },
  markdown: {
    text: `# A heading

Some **bold**, some *slanted* and some \`inline\` text with a [link](https://example.com/page).

- first point
- second point

1. step one
2. step two

> quoted words

| Fruit | Count |
| :-- | --: |
| Mango | 3 |
| Durian | 5 |
`,
  },
  math: { text: "Euler wrote $e^{i\\pi} + 1 = 0$ and also\n\n$$\n\\int_0^1 x^2 dx = \\frac{1}{3}\n$$\n" },
  code: { text: `Two files:\n\n${F}rust src/main.rs\nfn main() {\n    println!("a < b && c");\n}\n${F}\n\n${F}python\nprint("two")\n${F}\n` },
  json: { text: `${F}json\n{"plain": true}\n${F}\n` },
  wide: { text: `${F}\n${"x".repeat(400)}\n${F}\n\n| ${Array.from({ length: 14 }, (_, i) => `Column${i}`).join(" | ")} |\n|${" -- |".repeat(14)}\n` },
  html: {
    text: `A page:\n\n${F}html\n<!DOCTYPE html>\n<h1>Preview heading</h1>\n<button onclick="this.textContent='pressed'">press</button>\n${F}\n`,
  },
  svg: { text: `${F}svg\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 10"><rect id="box" width="20" height="10" fill="teal"/></svg>\n${F}\n` },
  mermaid: { text: `${F}mermaid\nflowchart TD\n    A[Start] --> B[End]\n${F}\n` },
  plantuml: { text: `${F}plantuml\n@startuml\nAlice -> Bob: hello\n@enduml\n${F}\n` },
  inject: { text: `Careful: <img src=x onerror="window.pwned=1"><script>window.pwned=1</script> [click](javascript:window.pwned=1) done.` },
};
