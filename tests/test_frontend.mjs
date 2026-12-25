import test from "node:test";
import assert from "node:assert/strict";
import { createHmac } from "node:crypto";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { createContext, runInContext } from "node:vm";
import { renderMarkdown } from "../app/static/js/markdown.js";
import { storageGet, storageSet, responseJson, takeLaunchToken, sessionFetch, SERVER_UNPROVEN, authRequiredMessage, migrateSelection, MAX_ROLE_LENGTH, roleLine, normalizeRole, loadRoles, councilorRequest, localTimestamp, replyNotices, chairNotices, progressKey, readEvents, saveDraft, takeDraft, signInResult } from "../app/static/js/ui-utils.js";

test("Markdown preserves safe links, nested emphasis and code without rewriting generated tags", () => {
  const html = renderMarkdown('[**bold** and _italic_](https://example.com/a_b_(c)?x=1&y=2) and __bold *inside*__\n\n`<script>` \0' + '0\0');
  assert.match(html, /href="https:\/\/example.com\/a_b_\(c\)\?x=1&amp;y=2"/);
  assert.match(html, /target="_blank" rel="noopener noreferrer"/);
  assert.match(html, /<strong>bold<\/strong> and <em>italic<\/em>/);
  assert.match(html, /<strong>bold <em>inside<\/em><\/strong>/);
  assert.match(html, /<code>&lt;script&gt;<\/code>/);
  assert.doesNotMatch(html, /undefined/);
  assert.equal((html.match(/<code>/g) || []).length, 1);
});

test("Markdown renders tables, loose nested ordered lists, quotes and hard breaks", () => {
  const html = renderMarkdown('| A | B |\r\n| --- | --- |\r\n| one | two |\r\n\r\n3. third\r\n\r\n   continued\r\n   - child\r\n4. fourth\r\n\r\n> quote  \r\n> next');
  assert.match(html, /<table>/);
  assert.match(html, /<th>A<\/th>/);
  assert.match(html, /<td>two<\/td>/);
  assert.match(html, /<ol start="3">[\s\S]*continued[\s\S]*<ul>[\s\S]*child[\s\S]*<\/ul>[\s\S]*fourth[\s\S]*<\/ol>/);
  assert.equal((html.match(/<ol/g) || []).length, 1);
  assert.match(html, /<blockquote>[\s\S]*quote<br>[\s\S]*next/);
  assert.doesNotMatch(html, /\r/);
});

test("Aligned tables use CSP-compatible classes rather than inline styles", () => {
  const html = renderMarkdown("| A | B | C |\n| :--- | :---: | ---: |\n| x | y | z |");
  assert.match(html, /class="align-left"/);
  assert.match(html, /class="align-center"/);
  assert.match(html, /class="align-right"/);
  assert.doesNotMatch(html, /style=/);
});

test("Markdown supports four-backtick and tilde fences, spaced thematic rules", () => {
  const html = renderMarkdown('````text\n```inside\n````\n\nafter\n\n~~~\nsecond\n~~~\n\n* * *\n\n* spaced *');
  assert.match(html, /<pre><code class="language-text">```inside\n<\/code><\/pre>/);
  assert.match(html, /<p>after<\/p>/);
  assert.match(html, /<pre><code>second\n<\/code><\/pre>/);
  assert.match(html, /<hr>/);
  assert.doesNotMatch(html, /<em> spaced <\/em>/);
});

// Read rendered start tags the way a browser's tokenizer does: another
// attribute may follow a quoted value without whitespace, so an unescaped
// quote in `href="x"onmouseover="y"` shows up as an extra attribute.
function htmlTags(html) {
  const tags = [];
  let index = 0;
  for (let open = html.indexOf("<"); open >= 0; open = html.indexOf("<", index)) {
    const start = /^<(\/?)([a-z][^\s/>]*)/i.exec(html.slice(open));
    assert.ok(start, `unescaped "<" in ${JSON.stringify(html.slice(open, open + 40))}`);
    index = open + start[0].length;
    const attributes = [];
    for (;;) {
      while (/[\s/]/.test(html[index] ?? "")) index++;
      assert.ok(index < html.length, "unterminated tag");
      if (html[index] === ">") { index++; break; }
      let name = html[index++];
      while (index < html.length && !/[\s/>=]/.test(html[index])) name += html[index++];
      while (/\s/.test(html[index] ?? "")) index++;
      let value = "";
      if (html[index] === "=") {
        index++;
        while (/\s/.test(html[index] ?? "")) index++;
        if (html[index] === '"' || html[index] === "'") {
          const end = html.indexOf(html[index], index + 1);
          assert.ok(end > 0, "unterminated attribute value");
          value = html.slice(index + 1, end);
          index = end + 1;
        } else {
          while (index < html.length && !/[\s>]/.test(html[index])) value += html[index++];
        }
      }
      attributes.push([name.toLowerCase(), value]);
    }
    tags.push({ name: start[2].toLowerCase(), close: Boolean(start[1]), attributes });
  }
  return tags;
}

const allowedAttributes = {
  a: ["href", "title", "target", "rel"], code: ["class"], ol: ["start"], p: ["class"], pre: ["class"],
  div: ["class", "tabindex", "role", "aria-label"], th: ["class"], td: ["class"],
  ...Object.fromEntries("em strong s ul li blockquote h1 h2 h3 h4 h5 h6 hr br table thead tbody tr".split(" ").map((name) => [name, []])),
};

// Every tag and attribute is one the app emits; attribute values contain only
// the parser's own escapes, so a browser decodes no other character reference.
function safeTags(html) {
  const tags = htmlTags(html);
  for (const { name, close, attributes } of tags) {
    assert.ok(Object.hasOwn(allowedAttributes, name), `unexpected <${name}> in ${html}`);
    if (close) continue;
    const names = attributes.map(([attribute]) => attribute);
    assert.equal(new Set(names).size, names.length, `duplicate attribute in ${html}`);
    for (const [attribute, value] of attributes) {
      assert.ok(allowedAttributes[name].includes(attribute), `unexpected ${attribute} on <${name}> in ${html}`);
      assert.doesNotMatch(value.replace(/&(?:amp|quot|lt|gt);/g, ""), /[&<>"]/, `unescaped ${attribute} value in ${html}`);
    }
  }
  return tags.filter((tag) => !tag.close).map(({ name, attributes }) => ({
    name,
    attributes: Object.fromEntries(attributes.map(([attribute, value]) => [attribute, value.replace(/&(quot|lt|gt|amp);/g, (_, entity) => ({ quot: '"', lt: "<", gt: ">", amp: "&" })[entity])])),
  }));
}

function renderedLinks(src) {
  const links = safeTags(renderMarkdown(src)).filter((tag) => tag.name === "a");
  for (const { attributes } of links) {
    assert.deepEqual(Object.keys(attributes).filter((name) => name !== "title"), ["href", "target", "rel"]);
    assert.match(attributes.href, /^https?:\/\/[^\s\0-\x1f]+$/i);
    assert.equal(attributes.target, "_blank");
    assert.equal(attributes.rel, "noopener noreferrer");
  }
  return links.map((link) => link.attributes);
}

test("Untrusted Markdown cannot inject raw HTML, unsafe schemes or external images", () => {
  const html = renderMarkdown('<script>alert(1)</script>\n\n<img src=x onerror=alert(1)>\n\n<a href="javascript:alert(1)">raw</a> <svg onload=alert(1)> <!-- hidden -->\n\n![private](https://tracker.example/pixel) ![x"onerror="alert(1)](https://tracker.example/x)');
  assert.deepEqual(safeTags(html).map((tag) => tag.name), ["p", "p", "p", "p"]);
  assert.match(html, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);
  assert.match(html, /private/);

  // Only explicit http(s) destinations become links. markdown-it's own check
  // already refuses javascript:, vbscript:, file: and most data: URLs; the
  // rest are refused only by the app's http(s) rule.
  const refused = [
    "javascript:alert(1)", "JaVaScRiPt:alert(1)", "javascript&#58;alert(1)", "&#x6A;avascript:alert(1)",
    "java&#x09;script:alert(1)", "<java script:alert(1)>", "<\x01javascript:alert(1)>", " javascript:alert(1)",
    "vbscript:msgbox(1)", "file:///etc/passwd", "data:text/html,hi", "data:image/png;base64,AAAA",
    "/api/history/1", "//evil.example/x", "mailto:a@b.c", "#top", "?q=1", "evil.example", "/r?to=https://evil.example",
  ];
  for (const destination of refused) {
    assert.deepEqual(renderedLinks(`[x](${destination})`), [], destination);
    assert.deepEqual(renderedLinks(`[x]\n\n[x]: ${destination}`), [], `reference ${destination}`);
  }
  for (const autolink of ["<javascript:alert(1)>", "<data:image/png;base64,AAAA>", "<mailto:a@b.c>", "<a@b.c>"]) {
    assert.deepEqual(renderedLinks(autolink), [], autolink);
  }

  // Quotes in destinations, titles and autolinks stay inside their attribute.
  const link = (src) => { const links = renderedLinks(src); assert.equal(links.length, 1, src); return links[0]; };
  assert.equal(link('[q](https://example.com/"onmouseover="evil)').href, "https://example.com/%22onmouseover=%22evil");
  assert.equal(link('<https://example.com/"onmouseover="evil>').href, "https://example.com/%22onmouseover=%22evil");
  assert.equal(link("[q](<https://example.com/a b>)").href, "https://example.com/a%20b");
  assert.equal(link("[q](HTTPS://example.com/)").href, "HTTPS://example.com/");
  assert.deepEqual(link('[q](https://example.com/ "t\\" onmouseover=\\"evil")'), { href: "https://example.com/", title: 't" onmouseover="evil', target: "_blank", rel: "noopener noreferrer" });
  assert.equal(link("[q](https://example.com/ 'a\" onclick=\"evil')").title, 'a" onclick="evil');

  // Fence info strings become a class name and nothing else.
  for (const [fence, language] of [['```js" onclick="alert(1)', 'js"'], ['```x"onmouseover="alert(1)', 'x"onmouseover="alert(1)'], ["~~~ <script>", "<script>"]]) {
    const code = safeTags(renderMarkdown(`${fence}\ncode\n${fence.slice(0, 3)}`)).find((tag) => tag.name === "code");
    assert.deepEqual(code.attributes, { class: `language-${language}` }, fence);
  }
});

test("Adversarial brackets parse promptly and oversized responses are retained as escaped text", () => {
  const started = performance.now();
  const html = renderMarkdown('['.repeat(30_000) + 'x'.repeat(30_000));
  assert.ok(html.length >= 60_000);
  assert.ok(performance.now() - started < 2000);
  const long = '<script>'.repeat(30_000);
  const large = renderMarkdown(long);
  assert.match(large, /Large response shown as plain text/);
  assert.doesNotMatch(large, /<script>/);
  assert.equal((large.match(/&lt;script&gt;/g) || []).length, 30_000);
});

test("Markdown nested to the parser's limit is shown in full as escaped plain text", () => {
  const nested = (levels, last = `item${levels}`) =>
    Array.from({ length: levels }, (_, index) => `${"  ".repeat(index)}- ${index === levels - 1 ? last : `item${index + 1}`}`).join("\n") +
    "\n\nTRAILING paragraph\n\n# TRAILING heading\n";
  const shallow = renderMarkdown(nested(19));
  assert.equal((shallow.match(/<ul>/g) || []).length, 19);
  assert.match(shallow, /<li>item19<\/li>[\s\S]*<p>TRAILING paragraph<\/p>\n<h1>TRAILING heading<\/h1>/);
  for (const levels of [20, 21, 60]) {
    const html = renderMarkdown(nested(levels, "<script>alert(1)</script>"));
    assert.match(html, /^<p class="notice">Deeply nested response shown as plain text\.<\/p><pre class="plain-response">/);
    assert.ok(html.includes(`${"  ".repeat(levels - 1)}- &lt;script&gt;alert(1)&lt;/script&gt;\n\nTRAILING paragraph\n\n# TRAILING heading\n</pre>`));
    assert.doesNotMatch(html, /<script|<ul|<li/);
  }
  for (const depth of [38, 39, 40, 41, 100]) {
    const html = renderMarkdown(`${">".repeat(depth)} DEEP text\n\nAFTER quote\n`);
    assert.match(html, /DEEP text/);
    assert.match(html, /AFTER quote/);
  }
  // Deep nesting in near-limit responses still parses promptly.
  for (const src of [`${">".repeat(39)} x\n${"lazy\n".repeat(39_000)}`, `${"> - ".repeat(30)}x\n`.repeat(1_600)]) {
    assert.ok(src.length < 200_000);
    const started = performance.now();
    const html = renderMarkdown(src);
    assert.ok(performance.now() - started < 2000);
    assert.match(html, /Deeply nested response shown as plain text/);
    assert.ok(html.length > src.length);
  }
});

test("Long responses keep literal nesting markers in code and detect deep blocks after the first line", () => {
  const literal = ">".repeat(50);
  const text = "example ".repeat(5000);
  const code = renderMarkdown(`    ${literal} code\n\n# Notes\n\n${text}`);
  assert.match(code, /<pre><code>/);
  assert.match(code, /<h1>Notes<\/h1>/);
  const deep = renderMarkdown(`Notes\n\n${literal} deeper\n\n${text}\n\n<script>`);
  assert.match(deep, /Deeply nested response shown as plain text/);
  assert.ok(deep.endsWith("&lt;script&gt;</pre>"));
});

test("Blocked site storage never prevents preference reads or writes", () => {
  Object.defineProperty(globalThis, "localStorage", { configurable: true, get() { throw new Error("SecurityError"); } });
  assert.equal(storageGet("anything"), null);
  assert.doesNotThrow(() => storageSet("anything", "value"));
  delete globalThis.localStorage;
});

test("Server errors expose validation details and tolerate non-JSON failures", async () => {
  await assert.rejects(responseJson(new Response(JSON.stringify({ detail: [{ loc: ["body", "prompt"], msg: "too long" }] }), { status: 422 })), /prompt: too long/);
  await assert.rejects(responseJson(new Response('<h1>server failed</h1>', { status: 500 })), /unreadable response \(HTTP 500\)/);
  await assert.rejects(responseJson(new Response(JSON.stringify({ detail: "Rejected" }), { status: 400 })), /Rejected/);
  await assert.rejects(responseJson(new Response(JSON.stringify({ detail: "Deliberation not found" }), { status: 404 })), { message: "Deliberation not found", status: 404 });
});

const LAUNCH_REQUIRED = "Open the launch link printed in the terminal where the council is running.";
const launchRequired = () => new Response(JSON.stringify({ detail: LAUNCH_REQUIRED, auth_required: true }), { status: 401, headers: { "content-type": "application/json" } });

test("Only a 401 marked auth_required is read as a missing launch-link session", async () => {
  const response = launchRequired();
  assert.equal(await authRequiredMessage(response), LAUNCH_REQUIRED);
  // The body is still readable by the caller.
  assert.deepEqual(await response.json(), { detail: LAUNCH_REQUIRED, auth_required: true });
  assert.equal(await authRequiredMessage(new Response(JSON.stringify({ auth_required: true }), { status: 401 })), LAUNCH_REQUIRED);
  assert.equal(await authRequiredMessage(new Response(JSON.stringify({ detail: "Nope" }), { status: 401 })), null);
  assert.equal(await authRequiredMessage(new Response("<h1>401</h1>", { status: 401 })), null);
  assert.equal(await authRequiredMessage(new Response(JSON.stringify({ detail: "x", auth_required: true }), { status: 403 })), null);
  assert.equal(await authRequiredMessage(new Response("{}", { status: 200 })), null);
});

// The council's side of the launch-link challenge, written here independently
// of ui-utils.js: HMAC-SHA256 of the newline-joined parts, base64url.
const ORIGIN = "http://127.0.0.1:8765";
const HOST = "127.0.0.1:8765";
const mac = (token, ...parts) => createHmac("sha256", token).update(parts.join("\n")).digest("base64url");
const TOKEN = "t".repeat(43);
const ROTATED = ["r", "n", "m", "f"].map((letter) => letter.repeat(43));
// "signed by <token>" when a request carries a correct proof for its own
// method, path and query from one of the test tokens; otherwise its header.
function signedBy({ url, options }) {
  const header = options?.headers?.Authorization;
  const match = /^Council ([A-Za-z0-9_-]+)\.([A-Za-z0-9_-]+)$/.exec(header ?? "");
  if (!match) return header;
  const target = new URL(url, ORIGIN);
  const token = [TOKEN, ...ROTATED].find((candidate) =>
    mac(candidate, "council-request", match[1], (options.method || "GET").toUpperCase(), target.pathname + target.search, HOST) === match[2]);
  return token ? `signed by ${token}` : header;
}
const signed = (token) => `signed by ${token}`;
// Answers challenges as a council holding `server.token` does, unless
// `server.challenge` answers them instead (another account's listener).
function challengeServer(server) {
  const issued = new Set();
  let count = 0;
  return {
    answer(url, options) {
      if (server.challenge) return server.challenge(url, options);
      const client = new URL(url, ORIGIN).searchParams.get("client");
      const nonce = `nonce${(count += 1)}`;
      issued.add(nonce);
      return new Response(JSON.stringify({ nonce, proof: mac(server.token, "council-server", client, nonce, HOST) }), { status: 200 });
    },
    // Whether the council would accept the request: signed by its token, with
    // a nonce it issued and that was not used before.
    accepts(request) {
      const nonce = /^Council ([^.]+)\./.exec(request.options?.headers?.Authorization ?? "")?.[1];
      if (signedBy(request) !== signed(server.token) || !issued.delete(nonce)) return false;
      return true;
    },
  };
}
const isChallenge = (url) => url.startsWith("/auth/challenge?");

// Run the real apiFetch/requestJson/adoptLaunchToken with a scripted fetch
// and site storage (null: storage is blocked). Challenges are answered by
// `server`; other requests get the scripted responses in order. loadProviders
// stands in for the real one: it requests /api/providers and records the
// request's promise. loadHistory only counts its calls.
async function apiUi(responses, storage = {}, server = { token: TOKEN }) {
  const source = await readFile(new URL("../app/static/js/app.js", import.meta.url), "utf8");
  const banner = { hidden: true, textContent: "" };
  const status = { textContent: "" };
  const historyStatus = { textContent: "" };
  const calls = [];
  const sent = [];
  const challenges = [];
  const loads = [];
  const histories = [];
  const council = challengeServer(server);
  const context = createContext({
    el: { "auth-required": banner, status, "history-status": historyStatus }, authRequiredMessage, responseJson, sessionFetch, loads,
    loadHistory: () => { histories.push(historyStatus.textContent); },
    location: new URL(`${ORIGIN}/`),
    STORAGE_KEYS: { session: "council.session" },
    setStatus: (message) => { status.textContent = message || ""; },
    storageGet: (key) => storage?.[key] ?? null,
    storageSet: (key, value) => { if (storage) storage[key] = value; },
    fetch: async (url, options) => {
      if (isChallenge(url)) { challenges.push({ url, options }); return council.answer(url, options); }
      calls.push(url); sent.push({ url, options }); return responses.shift()();
    },
  });
  runInContext(source.slice(source.indexOf("let launchSession ="), source.indexOf("const jsonOptions =")), context);
  runInContext("function loadProviders() { const loading = requestJson('/api/providers'); loads.push(loading); return loading; }", context);
  return {
    banner, status, historyStatus, calls, sent, challenges, storage, loads, histories, context, server, council,
    request: (url, options) => runInContext(`requestJson(${JSON.stringify(url)}, ${JSON.stringify(options)})`, context),
    adopt: (token) => runInContext(`adoptLaunchToken(${JSON.stringify(token)})`, context),
    signers: () => sent.map((request) => [request.url, signedBy(request)]),
    // Everything this tab sent, as another account's listener would log it.
    wire: () => JSON.stringify([...challenges, ...sent]),
  };
}
const ok = (body = { status: "ok" }) => () => new Response(JSON.stringify(body), { status: 200 });

test("A server refusal shows a lasting launch-link banner and is not retried", async () => {
  const ui = await apiUi([launchRequired, () => new Response(JSON.stringify({ detail: "Deliberation not found" }), { status: 404 }), launchRequired], { "council.session": TOKEN });
  await assert.rejects(ui.request("/api/providers"), { message: LAUNCH_REQUIRED });
  assert.equal(ui.banner.hidden, false);
  assert.equal(ui.banner.textContent, LAUNCH_REQUIRED);
  assert.deepEqual(ui.calls, ["/api/providers"]);
  // Other failures keep their own message and leave the banner up.
  await assert.rejects(ui.request("/api/history/9"), { message: "Deliberation not found", status: 404 });
  assert.equal(ui.banner.hidden, false);
  await assert.rejects(ui.request("/api/history"), { message: LAUNCH_REQUIRED });
  assert.deepEqual(ui.calls, ["/api/providers", "/api/history/9", "/api/history"]);
});

test("Responses with a session do not show the launch-link banner", async () => {
  const ui = await apiUi([ok({ providers: [] })], { "council.session": TOKEN });
  assert.deepEqual(await ui.request("/api/providers"), { providers: [] });
  assert.equal(ui.banner.hidden, true);
});

test("The launch-link banner is an alert outside the drawers", async () => {
  const html = await readFile(new URL("../app/templates/index.html", import.meta.url), "utf8");
  assert.match(html, /<main class="stage">\s*<p id="auth-required" class="notice" role="alert" tabindex="-1" hidden><\/p>/);
});

test("The launch link's fragment token is taken once and dropped from the address bar", () => {
  const browser = (url) => {
    const replaced = [];
    const location = new URL(url);
    return {
      replaced, location,
      history: { state: { kept: true }, replaceState: (state, _title, next) => replaced.push({ state, next }) },
    };
  };
  const launched = browser(`http://127.0.0.1:8765/#token=${TOKEN}`);
  assert.equal(takeLaunchToken(launched), TOKEN);
  assert.deepEqual(launched.replaced, [{ state: { kept: true }, next: "/" }]);
  const withQuery = browser(`http://127.0.0.1:8765/?connected=google#token=${TOKEN}`);
  assert.equal(takeLaunchToken(withQuery), TOKEN);
  assert.equal(withQuery.replaced[0].next, "/?connected=google");
  const empty = browser("http://127.0.0.1:8765/#token=");
  assert.equal(takeLaunchToken(empty), null);
  assert.equal(empty.replaced.length, 1);
  for (const url of ["http://127.0.0.1:8765/", "http://127.0.0.1:8765/#results", `http://127.0.0.1:8765/?token=${TOKEN}`]) {
    const other = browser(url);
    assert.equal(takeLaunchToken(other), null, url);
    assert.deepEqual(other.replaced, [], url);
  }
});

test("Requests are signed with the launch token, which never leaves the page", async () => {
  const options = { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" };
  const ui = await apiUi([ok({ providers: [] }), ok({ ok: true }), ok({ items: [] }), ok({ ok: true })], { "council.session": TOKEN });
  await ui.request("/api/providers");
  await ui.request("/api/connections/reset", options);
  await ui.request("/api/history?limit=50&offset=0");
  await ui.request("/api/history/7", { method: "DELETE" });
  assert.deepEqual(ui.signers(), [
    ["/api/providers", signed(TOKEN)], ["/api/connections/reset", signed(TOKEN)],
    ["/api/history?limit=50&offset=0", signed(TOKEN)], ["/api/history/7", signed(TOKEN)],
  ]);
  assert.equal(ui.sent[1].options.headers["Content-Type"], "application/json");
  assert.equal(ui.sent[1].options.body, "{}");
  assert.deepEqual(options.headers, { "Content-Type": "application/json" });
  assert.ok(ui.sent.every(({ options }) => options.credentials === undefined && !("Cookie" in options.headers)));
  // Each request had its own challenge, which carries no credentials.
  assert.equal(ui.challenges.length, 4);
  for (const { url, options: sentOptions } of ui.challenges) {
    assert.match(url, /^\/auth\/challenge\?client=[A-Za-z0-9_-]{43}$/);
    assert.equal(sentOptions.headers, undefined);
    assert.equal(sentOptions.cache, "no-store");
  }
  assert.equal(new Set(ui.challenges.map(({ url }) => url)).size, 4);
  assert.equal(new Set(ui.sent.map(({ options }) => options.headers.Authorization)).size, 4);
  assert.ok(!ui.wire().includes(TOKEN));
  // Without a saved token the page asks for the link locally.
  const anonymous = await apiUi([], {});
  await assert.rejects(anonymous.request("/api/providers"), { message: LAUNCH_REQUIRED });
  assert.deepEqual(anonymous.sent, []);
  assert.deepEqual(anonymous.challenges, []);
  assert.equal(anonymous.banner.hidden, false);
});

test("Losing site storage in an open tab prevents all key and prompt dispatch", async () => {
  const ui = await apiUi([ok(), ok({ providers: [] })]);
  await ui.adopt(TOKEN);
  await ui.request("/api/providers");
  const before = ui.wire();
  delete ui.storage["council.session"];
  for (const [url, data] of [
    ["/api/connections/api-key", { provider: "openai", api_key: "fake-secret" }],
    ["/api/deliberate/stream", { prompt: "Private question" }],
  ]) {
    await assert.rejects(ui.request(url, { method: "POST", body: JSON.stringify(data) }), { message: LAUNCH_REQUIRED });
    assert.equal(ui.wire(), before);
    assert.equal(ui.banner.hidden, false);
  }
});

test("An open tab sends another account's listener on the council's port no token and no request", async () => {
  // While the council is stopped, another account listens on its port and
  // answers the tab's challenges as best it can without the token.
  const listeners = {
    "a made-up proof": () => new Response(JSON.stringify({ nonce: "n".repeat(54), proof: "p".repeat(43) }), { status: 200 }),
    "a proof from another token": (url) => {
      const client = new URL(url, ORIGIN).searchParams.get("client");
      return new Response(JSON.stringify({ nonce: "nonce", proof: mac("x".repeat(43), "council-server", client, "nonce", HOST) }), { status: 200 });
    },
    "a nonce that is not base64url": (url) => {
      const client = new URL(url, ORIGIN).searchParams.get("client");
      return new Response(JSON.stringify({ nonce: "a.b", proof: mac(TOKEN, "council-server", client, "a.b", HOST) }), { status: 200 });
    },
    "no challenge": () => new Response("{}", { status: 200 }),
    "an error page": () => new Response("<h1>Not Found</h1>", { status: 404 }),
    "a launch-link refusal": launchRequired,
    "a success for everything": () => new Response(JSON.stringify({ ok: true, items: [], providers: [] }), { status: 200 }),
  };
  for (const [name, challenge] of Object.entries(listeners)) {
    const ui = await apiUi([ok({ ok: true }), ok({ items: [] })], { "council.session": TOKEN }, { token: TOKEN, challenge });
    await assert.rejects(ui.request("/api/connections/api-key", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ provider: "openai", api_key: "sk-OWNER" }) }), { message: SERVER_UNPROVEN }, name);
    await assert.rejects(ui.request("/api/history?limit=50&offset=0"), { message: SERVER_UNPROVEN }, name);
    assert.deepEqual(ui.sent, [], name);
    assert.equal(ui.challenges.length, 2, name);
    assert.ok(!ui.wire().includes(TOKEN), name);
    assert.ok(!ui.wire().includes("sk-OWNER"), name);
    assert.equal(ui.banner.hidden, false, name);
    assert.equal(ui.banner.textContent, SERVER_UNPROVEN, name);
  }
  // The real council comes back: the same tab's next request works again.
  const ui = await apiUi([ok({ items: [] })], { "council.session": TOKEN }, { token: TOKEN, challenge: listeners["a made-up proof"] });
  await assert.rejects(ui.request("/api/history"), { message: SERVER_UNPROVEN });
  delete ui.server.challenge;
  assert.deepEqual(await ui.request("/api/history"), { items: [] });
  assert.equal(ui.banner.hidden, true);
  assert.deepEqual(ui.signers(), [["/api/history", signed(TOKEN)]]);
});

test("A refusal at localhost says which address works under the uvicorn command", async () => {
  // That council holds only one of the addresses localhost reaches, so it does
  // not answer the challenge there.
  const refused = async (host, token) => {
    const location = new URL(`http://${host}:8765/`);
    const response = await sessionFetch("/api/history", {}, token, { location, fetch: async () => new Response("{}", { status: 400 }) });
    return authRequiredMessage(response);
  };
  for (const [token, reason] of [[null, LAUNCH_REQUIRED], [TOKEN, SERVER_UNPROVEN]]) {
    assert.equal(await refused("127.0.0.1", token), reason);
    assert.equal(await refused("localhost", token), `${reason} If you started the council with uvicorn, open it at 127.0.0.1 instead of localhost.`);
  }
});

test("A stale challenge is asked for once more, and only once", async () => {
  const stale = () => new Response(JSON.stringify({ detail: "The council's challenge for this request expired or was already used. Try again.", challenge_stale: true }), { status: 401 });
  const ui = await apiUi([stale, ok({ items: [] }), stale, stale], { "council.session": TOKEN });
  assert.deepEqual(await ui.request("/api/history"), { items: [] });
  assert.equal(ui.challenges.length, 2);
  assert.deepEqual(ui.signers(), [["/api/history", signed(TOKEN)], ["/api/history", signed(TOKEN)]]);
  assert.notEqual(ui.sent[0].options.headers.Authorization, ui.sent[1].options.headers.Authorization);
  await assert.rejects(ui.request("/api/history"), /challenge for this request expired/);
  assert.equal(ui.sent.length, 4);
  assert.equal(ui.banner.hidden, true);
});

test("Challenges follow the request's cancellation, and signing needs Web Crypto", async () => {
  const controller = new AbortController();
  const calls = [];
  const server = challengeServer({ token: TOKEN });
  const send = async (url, options) => { calls.push({ url, options }); return isChallenge(url) ? server.answer(url) : ok()(); };
  await sessionFetch("/api/deliberate/stream", { method: "post", signal: controller.signal, body: "{}" }, TOKEN, { fetch: send, location: new URL(`${ORIGIN}/`) });
  assert.equal(calls[0].options.signal, controller.signal);
  assert.equal(calls[1].options.signal, controller.signal);
  assert.equal(signedBy(calls[1]), signed(TOKEN));
  assert.ok(server.accepts(calls[1]));
  assert.ok(!server.accepts(calls[1]), "a nonce is accepted once");
  calls.length = 0;
  await assert.rejects(sessionFetch("/api/history", {}, TOKEN, { fetch: send, location: new URL(`${ORIGIN}/`), crypto: {} }), { name: "SigningUnavailable", message: /Web Crypto/ });
  assert.deepEqual(calls, []);
});

test("A request cancelled, or a connection lost, while its challenge is read fails as such, without the banner", async () => {
  // A loopback server sends each challenge's headers at once and holds its
  // body, so the page's real fetch has an answer whose body is still unread.
  const held = [];
  const server = createServer((_request, response) => {
    response.writeHead(200, { "content-type": "application/json" });
    response.flushHeaders();
    held.push(response);
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const base = `http://127.0.0.1:${server.address().port}`;
  // `then` runs once the headers have arrived, before the body is read.
  const answered = (then) => async (url, options) => {
    const response = await fetch(new URL(url, base), options);
    then();
    return response;
  };
  try {
    // Cancel (a deliberation, a closed History drawer, a superseded history
    // load) lands there: the request fails as cancelled.
    const controller = new AbortController();
    const cancelled = await apiUi([ok({ items: [] })], { "council.session": TOKEN }, { token: TOKEN, challenge: answered(() => controller.abort()) });
    cancelled.context.signal = controller.signal;
    await assert.rejects(runInContext("requestJson('/api/history', { signal })", cancelled.context), { name: "AbortError" });
    assert.equal(cancelled.challenges.length, 1);
    assert.deepEqual(cancelled.sent, []);
    assert.equal(cancelled.banner.hidden, true);
    assert.equal(cancelled.banner.textContent, "");
    // The council stops while the challenge is read: a network error.
    const dropped = await apiUi([ok({ items: [] })], { "council.session": TOKEN }, { token: TOKEN, challenge: answered(() => held.at(-1).socket.destroy()) });
    await assert.rejects(dropped.request("/api/history"), { message: /^Network error/ });
    assert.deepEqual(dropped.sent, []);
    assert.equal(dropped.banner.hidden, true);
    // An answer that arrives whole but is not JSON is still a server that
    // cannot prove it holds the token.
    const garbled = await apiUi([ok({ items: [] })], { "council.session": TOKEN }, { token: TOKEN, challenge: answered(() => held.at(-1).end("{\"nonce\": ")) });
    await assert.rejects(garbled.request("/api/history"), { message: SERVER_UNPROVEN });
    assert.deepEqual(garbled.sent, []);
    assert.equal(garbled.banner.hidden, false);
  } finally {
    for (const response of held) response.destroy();
    server.closeAllConnections();
    server.close();
  }
});

test("A launch link's token is saved only after the server accepts it", async () => {
  const ui = await apiUi([ok(), ok({ providers: [] })], {});
  await ui.adopt(TOKEN);
  assert.deepEqual(ui.signers(), [["/api/health", signed(TOKEN)]]);
  assert.equal(ui.storage["council.session"], TOKEN);
  await ui.request("/api/providers");
  assert.equal(signedBy(ui.sent[1]), signed(TOKEN));
  // The token already in use is not checked again.
  await ui.adopt(TOKEN);
  assert.equal(ui.sent.length, 2);
  assert.equal(ui.challenges.length, 2);

  // A wrong or forged link keeps the working session and shows no banner: the
  // council cannot answer its challenge, so nothing is sent with it.
  const forged = await apiUi([ok({ providers: [] })], { "council.session": TOKEN });
  await forged.adopt(ROTATED[3]);
  assert.equal(forged.challenges.length, 1);
  assert.deepEqual(forged.sent, []);
  assert.equal(forged.storage["council.session"], TOKEN);
  assert.equal(forged.banner.hidden, true);
  await forged.request("/api/providers");
  assert.equal(signedBy(forged.sent[0]), signed(TOKEN));
  // A council that answers the challenge but refuses the request is not adopted either.
  const refused = await apiUi([launchRequired], {});
  await refused.adopt(TOKEN);
  assert.deepEqual(refused.storage, {});
  assert.equal(refused.banner.hidden, true);
  const offline = await apiUi([], {}, { challenge: () => { throw new TypeError("Failed to fetch"); } });
  await offline.adopt(TOKEN);
  assert.deepEqual(offline.storage, {});

  // With site storage blocked, the token still serves this tab from memory.
  const blocked = await apiUi([ok(), ok({ providers: [] })], null);
  await blocked.adopt(TOKEN);
  await blocked.request("/api/providers");
  assert.equal(signedBy(blocked.sent[1]), signed(TOKEN));
});

test("A token another tab saved replaces the one this tab adopted", async () => {
  // This tab opened the launch link; after a rotation another tab opened the
  // new link and saved its token.
  const ui = await apiUi([ok(), ok({ providers: [] })], {});
  await ui.adopt(TOKEN);
  const rotated = ROTATED[0];
  ui.server.token = rotated;
  ui.storage["council.session"] = rotated;
  await ui.request("/api/providers");
  assert.equal(signedBy(ui.sent[1]), signed(rotated));
});

test("A refused tab clears the banner and loads councilors once a request succeeds", async () => {
  const ui = await apiUi([ok({ items: [] }), ok({ providers: [] })], {});
  await assert.rejects(ui.request("/api/providers"), { message: LAUNCH_REQUIRED });
  ui.status.textContent = LAUNCH_REQUIRED; // as the failed startup load leaves it
  assert.equal(ui.banner.hidden, false);
  // The link was then opened in another tab, and History is opened here.
  ui.storage["council.session"] = TOKEN;
  assert.deepEqual(await ui.request("/api/history"), { items: [] });
  assert.equal(ui.banner.hidden, true);
  assert.equal(ui.status.textContent, "");
  // The councilors the refused request could not load are loaded now.
  assert.equal(ui.loads.length, 1);
  await Promise.all(ui.loads);
  assert.deepEqual(ui.signers(), [["/api/history", signed(TOKEN)], ["/api/providers", signed(TOKEN)]]);
  // A successful councilor load does not load them again, and a status that is
  // not the banner's is kept.
  const again = await apiUi([launchRequired, ok({ providers: [] })], { "council.session": TOKEN });
  await assert.rejects(again.request("/api/history"), { message: LAUNCH_REQUIRED });
  again.status.textContent = "Copy failed — clipboard unavailable";
  await again.request("/api/providers");
  assert.equal(again.banner.hidden, true);
  assert.equal(again.status.textContent, "Copy failed — clipboard unavailable");
  assert.equal(again.loads.length, 0);
});

test("A recovered tab reloads an open History list that showed the refusal, unless a History request recovered it", async () => {
  const ui = await apiUi([launchRequired, ok({ providers: [] })], { "council.session": TOKEN });
  await assert.rejects(ui.request("/api/history?limit=50&offset=0"), { message: LAUNCH_REQUIRED });
  ui.historyStatus.textContent = LAUNCH_REQUIRED; // as the failed list load leaves it
  await ui.request("/api/providers");
  assert.equal(ui.banner.hidden, true);
  assert.deepEqual(ui.histories, [LAUNCH_REQUIRED]);
  // Opening a row the drawer still lists recovers the tab itself; reloading
  // the list then would cancel that open.
  const opened = await apiUi([launchRequired, ok({ id: 7 }), ok({ providers: [] })], { "council.session": TOKEN });
  await assert.rejects(opened.request("/api/history?limit=50&offset=0"), { message: LAUNCH_REQUIRED });
  opened.historyStatus.textContent = LAUNCH_REQUIRED;
  assert.deepEqual(await opened.request("/api/history/7"), { id: 7 });
  await Promise.all(opened.loads);
  assert.equal(opened.banner.hidden, true);
  assert.deepEqual(opened.histories, []);
});

// WebCrypto signs off the main thread, so on a busy machine a signature can
// outlast any fixed number of event-loop turns. pageUi's settle() waits for
// the signing operations in flight as well.
const signing = new Set();
for (const name of ["importKey", "sign"]) {
  const original = crypto.subtle[name];
  crypto.subtle[name] = function (...args) {
    const operation = original.apply(this, args);
    signing.add(operation);
    const done = () => signing.delete(operation);
    operation.then(done, done);
    return operation;
  };
}

// Run the page's real startup code and launch-link listeners in a fake tab at
// `url`, against a fake server that accepts only `server.token`.
async function pageUi(url, server, storage = {}, draft = null) {
  const source = await readFile(new URL("../app/static/js/app.js", import.meta.url), "utf8");
  const listeners = {};
  const location = new URL(url);
  const win = {
    location,
    history: { state: null, replaceState: (_state, _title, next) => { location.href = new URL(next, location.href).href; } },
    addEventListener: (name, callback) => { listeners[name] = callback; },
  };
  const ui = await apiUi([], storage, server);
  const state = { signIn: null };
  const heard = [];
  const drafts = [...(draft === null ? [] : [draft])];
  const doc = { visibilityState: "visible", addEventListener: (name, callback) => { listeners[name] = callback; } };
  const respond = (request) => {
    if (!ui.council.accepts(request)) return launchRequired();
    return ok(request.url === "/api/health" ? { status: "ok" } : { providers: [] })();
  };
  Object.assign(ui.context, {
    STORAGE_KEYS: { session: "council.session", selected: "council.selected", roles: "council.roles" },
    selectionChanged: () => heard.push("selected"), rolesChanged: () => heard.push("roles"),
    window: win, document: doc, state, URLSearchParams, takeLaunchToken, takeDraft: () => drafts.shift() ?? null,
    fetch: async (requestUrl, options) => {
      if (isChallenge(requestUrl)) { ui.challenges.push({ url: requestUrl, options }); return ui.council.answer(requestUrl, options); }
      ui.sent.push({ url: requestUrl, options });
      return respond({ url: requestUrl, options });
    },
  });
  ui.context.el.prompt = { value: "" };
  runInContext(source.slice(source.indexOf("const draft = takeDraft();")), ui.context);
  // Ten idle event-loop turns, counted again after each signature.
  const settle = async () => {
    for (let turn = 0; turn < 10; turn += 1) {
      await new Promise((resolve) => setImmediate(resolve));
      if (signing.size) { await Promise.allSettled([...signing]); turn = -1; }
    }
  };
  await settle();
  return {
    ...ui, location, settle, state, heard, drafts, pageshow: (event) => listeners.pageshow(event), prompt: ui.context.el.prompt,
    // A link opened in this tab differs only in its fragment, so the browser
    // keeps the page and fires hashchange instead of loading it again.
    open: async (next) => { location.href = next; listeners.hashchange(); await settle(); },
    storageEvent: async (key, newValue) => { listeners.storage({ key, newValue }); await settle(); },
    // The owner switches to this tab (visible), away from it (hidden), or
    // back to the browser window from another application (focus).
    visibility: async (state) => { doc.visibilityState = state; listeners.visibilitychange(); await settle(); },
    focus: async () => { listeners.focus(); await settle(); },
    authorization: () => ui.signers(),
  };
}

test("The page adopts the launch link's token before it loads councilors", async () => {
  const page = await pageUi(`http://127.0.0.1:8765/#token=${TOKEN}`, { token: TOKEN });
  assert.deepEqual(page.authorization(), [["/api/health", signed(TOKEN)], ["/api/providers", signed(TOKEN)]]);
  assert.ok(!page.wire().includes(TOKEN));
  assert.equal(page.storage["council.session"], TOKEN);
  assert.equal(page.location.href, "http://127.0.0.1:8765/");
  assert.equal(page.banner.hidden, true);
});

test("The page follows choices and roles that another tab saves", async () => {
  const page = await pageUi("http://127.0.0.1:8765/", { token: TOKEN }, { "council.session": TOKEN });
  await page.storageEvent("council.selected", "{}");
  await page.storageEvent("council.roles", "{}");
  await page.storageEvent("council.effort", "low");
  assert.deepEqual(page.heard, ["selected", "roles"]);
});

test("A question typed before Google sign-in is back in the editor after it", async () => {
  const page = await pageUi("http://127.0.0.1:8765/?google_error=cancelled", { token: TOKEN }, { "council.session": TOKEN }, "Should we ship?");
  assert.equal(page.prompt.value, "Should we ship?");
  assert.equal(page.state.signIn.get("google_error"), "cancelled");
  assert.equal(page.location.href, "http://127.0.0.1:8765/");
  // Back from Google can restore the page itself, which leaves the copy unread.
  const back = await pageUi("http://127.0.0.1:8765/", { token: TOKEN }, { "council.session": TOKEN });
  back.drafts.push("Should we ship?");
  back.pageshow({ persisted: false });
  assert.equal(back.drafts.length, 1);
  back.pageshow({ persisted: true });
  assert.equal(back.drafts.length, 0);
  assert.equal(back.prompt.value, "");
  const plain = await pageUi("http://127.0.0.1:8765/", { token: TOKEN }, { "council.session": TOKEN });
  assert.equal(plain.prompt.value, "");
  assert.equal(plain.state.signIn, null);
  // The draft is this tab's only, is read once, and storage may be blocked.
  const kept = new Map();
  globalThis.sessionStorage = { setItem: (key, value) => kept.set(key, value), getItem: (key) => kept.get(key) ?? null, removeItem: (key) => kept.delete(key) };
  try {
    saveDraft("Draft");
    assert.equal(takeDraft(), "Draft");
    assert.equal(takeDraft(), null);
    Object.defineProperty(globalThis, "sessionStorage", { configurable: true, get() { throw new Error("blocked"); } });
    saveDraft("Draft");
    assert.equal(takeDraft(), null);
  } finally { delete globalThis.sessionStorage; }
});

test("Opening the launch link in a tab already showing the banner signs it in", async () => {
  const page = await pageUi("http://127.0.0.1:8765/", { token: TOKEN });
  assert.equal(page.banner.hidden, false);
  assert.equal(page.status.textContent, LAUNCH_REQUIRED);
  await page.open(`http://127.0.0.1:8765/#token=${TOKEN}`);
  assert.equal(page.location.href, "http://127.0.0.1:8765/");
  assert.equal(page.storage["council.session"], TOKEN);
  assert.equal(page.banner.hidden, true);
  assert.equal(page.status.textContent, "");
  assert.deepEqual(page.authorization(), [["/api/health", signed(TOKEN)], ["/api/providers", signed(TOKEN)]]);
  // Other fragments leave the page alone.
  await page.open("http://127.0.0.1:8765/#results");
  assert.equal(page.sent.length, 2);
  assert.equal(page.location.hash, "#results");
});

test("After a rotation, a tab with the old token takes the new link or another tab's token", async () => {
  const server = { token: TOKEN };
  const page = await pageUi(`http://127.0.0.1:8765/#token=${TOKEN}`, server);
  assert.equal(page.banner.hidden, true);
  // Rotation: the council no longer holds the old token, so it cannot answer
  // the tab's challenge and the tab sends nothing.
  server.token = ROTATED[1];
  const before = page.sent.length;
  await assert.rejects(page.request("/api/history"), { message: SERVER_UNPROVEN });
  assert.equal(page.sent.length, before);
  assert.equal(page.banner.hidden, false);
  // The new link opened in this tab replaces the old token.
  await page.open(`http://127.0.0.1:8765/#token=${server.token}`);
  assert.equal(page.storage["council.session"], server.token);
  assert.equal(page.banner.hidden, true);
  assert.equal(page.location.href, "http://127.0.0.1:8765/");

  // Rotate again; this time the new link is opened in another tab.
  server.token = ROTATED[2];
  await assert.rejects(page.request("/api/history"), { message: SERVER_UNPROVEN });
  assert.equal(page.banner.hidden, false);
  const sent = page.sent.length;
  await page.storageEvent("council.selected", "{}");
  assert.equal(page.sent.length, sent);
  page.storage["council.session"] = server.token;
  await page.storageEvent("council.session", server.token);
  assert.deepEqual(page.authorization().at(-1), ["/api/providers", signed(server.token)]);
  assert.equal(page.banner.hidden, true);
  // A working tab does not reload councilors for every saved token.
  await page.storageEvent("council.session", server.token);
  assert.equal(page.sent.length, sent + 1);
});

test("A refused tab tries again when the owner returns to it, as after a restart with the same token", async () => {
  // A signed-in tab; the council stops and another account's listener on its
  // port answers the tab's challenges.
  const server = { token: TOKEN };
  const page = await pageUi(`http://127.0.0.1:8765/#token=${TOKEN}`, server);
  server.challenge = () => new Response("{}", { status: 200 });
  await assert.rejects(page.request("/api/history?limit=50&offset=0"), { message: SERVER_UNPROVEN });
  page.historyStatus.textContent = SERVER_UNPROVEN; // History was open
  assert.equal(page.banner.hidden, false);
  const sent = page.sent.length;
  // Coming back to the tab while the listener is there sends it only challenges.
  await page.visibility("visible");
  await page.focus();
  assert.equal(page.sent.length, sent);
  assert.equal(page.banner.hidden, false);
  // The council restarts with the same token file, and its printed link is
  // opened in another tab. That token is the one already saved, so storage
  // changes nothing and this tab hears nothing; switching away does not retry.
  delete server.challenge;
  await page.visibility("hidden");
  assert.equal(page.sent.length, sent);
  assert.equal(page.banner.hidden, false);
  // Switching back to it does.
  await page.visibility("visible");
  assert.equal(page.banner.hidden, true);
  assert.deepEqual(page.authorization().slice(sent), [["/api/providers", signed(TOKEN)]]);
  assert.deepEqual(page.histories, [SERVER_UNPROVEN]);
  // A working tab sends nothing when the owner returns.
  await page.visibility("visible");
  await page.focus();
  assert.equal(page.sent.length, sent + 1);
  // Returning to the browser window from the terminal retries too.
  server.challenge = () => new Response("{}", { status: 200 });
  await assert.rejects(page.request("/api/providers"), { message: SERVER_UNPROVEN });
  delete server.challenge;
  await page.focus();
  assert.equal(page.banner.hidden, true);
  assert.deepEqual(page.authorization().at(-1), ["/api/providers", signed(TOKEN)]);
  assert.ok(!page.wire().includes(TOKEN));
  // A tab without a token has nothing to retry with: it waits for the link.
  const anonymous = await pageUi("http://127.0.0.1:8765/", { token: TOKEN });
  assert.equal(anonymous.banner.hidden, false);
  const before = anonymous.sent.length;
  await anonymous.focus();
  await anonymous.visibility("visible");
  assert.equal(anonymous.sent.length, before);
});

// Run the real renderConnections() for one provider with scripted requests.
async function connectionsUi(provider, selection, { running = false, confirm = true } = {}) {
  const source = await readFile(new URL("../app/static/js/app.js", import.meta.url), "utf8");
  function element() {
    return {
      attributes: {}, dataset: {}, listeners: {}, children: [], textContent: "", title: "", className: "",
      setAttribute(name, value) { this.attributes[name] = value; },
      getAttribute(name) { return this.attributes[name] ?? null; },
      removeAttribute(name) { delete this.attributes[name]; },
      addEventListener(name, callback) { this.listeners[name] = callback; },
      replaceChildren(...children) { this.children = children; },
      append(...children) { this.children.push(...children); },
    };
  }
  const el = { "provider-list": element() };
  const requests = [];
  const statuses = [];
  const questions = [];
  const drafts = [];
  const window = { location: {}, confirm: (question) => { questions.push(question); return confirm; } };
  el.prompt = { value: "Should we ship?" };
  const context = createContext({
    el, document: { createElement: element }, window,
    state: { providers: [provider], selection }, activeRun: running ? {} : null, saveDraft: (text) => drafts.push(text),
    requestJson: async (url, options) => {
      requests.push({ url, method: options.method, body: options.body && JSON.parse(options.body) });
      return { ok: true, model: provider.default_model, latency_ms: 5, authorization_url: "https://accounts.google.com/o/oauth2/v2/auth?state=s" };
    },
    jsonOptions: (body) => ({ method: "POST", body: JSON.stringify(body) }),
    setConnectionStatus: (message) => statuses.push(message),
    loadProviders: async () => {}, focusConnection() {}, openKeyDialog() {},
  });
  runInContext(source.slice(source.indexOf("function renderConnections()"), source.indexOf("function openKeyDialog(")), context);
  runInContext("renderConnections()", context);
  const card = el["provider-list"].children[0];
  const actions = card.children.find((child) => child.className === "provider-actions");
  const button = (name) => actions.children.find((child) => child.dataset.focus === `${provider.id}:${name}`);
  return { card, button, requests, statuses, window, questions, drafts };
}

test("Connections Test checks the provider's default model, as the README says", async () => {
  const anthropic = { id: "anthropic", display_name: "Anthropic", default_model: "claude-opus-5-5", connected: true, mode: "api_key", supports_oauth: false, supports_cli: true, auth_note: "" };
  // The picker's Anthropic councilor is Fable, not the default model.
  const ui = await connectionsUi(anthropic, { anthropic: "claude-fable-5-1" });
  assert.ok(ui.card.children.some((child) => child.textContent === "Default model: claude-opus-5-5"));
  assert.match(ui.button("test").title, /default model/);
  await ui.button("test").listeners.click();
  // No model is sent, so the server tests the provider's default.
  assert.deepEqual(ui.requests, [{ url: "/api/preflight", method: "POST", body: { provider: "anthropic" } }]);
  assert.deepEqual(ui.statuses, ["anthropic OK · claude-opus-5-5 · 5ms"]);
  const readme = await readFile(new URL("../README.md", import.meta.url), "utf8");
  const sentence = readme.split(/(?<=\.)\s+/).find((text) => text.includes("**Test**"));
  assert.match(sentence, /provider's default model/);
  assert.doesNotMatch(sentence, /selected model/);
});

test("Sign in with Google starts through the API, so the request carries the launch token", async () => {
  const google = { id: "google", display_name: "Google", default_model: "gemini-3.1-pro-preview", connected: false, supports_oauth: true, oauth_ready: true, supports_cli: false, auth_note: "" };
  const ui = await connectionsUi(google, {});
  await ui.button("oauth").listeners.click();
  assert.deepEqual(ui.requests, [{ url: "/auth/google/start", method: "POST", body: undefined }]);
  assert.equal(ui.window.location.href, "https://accounts.google.com/o/oauth2/v2/auth?state=s");
  // Leaving the page would lose the question in the editor, so it is kept.
  assert.deepEqual(ui.drafts, ["Should we ship?"]);
  assert.deepEqual(ui.questions, []);
});

test("Google sign-in asks before it stops a running council", async () => {
  const google = { id: "google", display_name: "Google", default_model: "gemini-4-carbon", connected: false, supports_oauth: true, oauth_ready: true, supports_cli: false, auth_note: "" };
  const declined = await connectionsUi(google, {}, { running: true, confirm: false });
  await declined.button("oauth").listeners.click();
  assert.match(declined.questions[0], /stops it/);
  assert.deepEqual(declined.requests, []);
  assert.equal(declined.window.location.href, undefined);
  const accepted = await connectionsUi(google, {}, { running: true });
  await accepted.button("oauth").listeners.click();
  assert.equal(accepted.questions.length, 1);
  assert.equal(accepted.window.location.href, "https://accounts.google.com/o/oauth2/v2/auth?state=s");
});

// Run the actual key dialog against saves that can complete in either order.
async function keyDialogUi() {
  const source = await readFile(new URL("../app/static/js/app.js", import.meta.url), "utf8");
  const requests = [];
  const statuses = [];
  const button = {
    attributes: {},
    setAttribute(key, value) { this.attributes[key] = value; },
    removeAttribute(key) { delete this.attributes[key]; },
    getAttribute(key) { return this.attributes[key]; },
  };
  const el = Object.fromEntries(["key-form", "key-dialog", "cancel-key", "key-error", "key-dialog-title", "key-dialog-note", "api-key-input", "api-key-provider", "api-key-label"].map((id) =>
    [id, { listeners: {}, addEventListener(name, fn) { this.listeners[name] = fn; } }]));
  el["key-form"].querySelector = () => button;
  el["api-key-input"].focus = () => {};
  const dialog = el["key-dialog"];
  dialog.showModal = () => { dialog.open = true; };
  dialog.close = () => { dialog.open = false; dialog.listeners.close(); };
  const context = createContext({
    el, jsonOptions: (body) => ({ body }), focusConnection() {},
    requestJson: (url, options) => new Promise((resolve, reject) => requests.push({ url, options, resolve, reject })),
    loadProviders: async () => {},
    setConnectionStatus: (message) => statuses.push(message),
  });
  runInContext(source.slice(source.indexOf("let keyDialogGeneration ="), source.indexOf('el["reset-connections"].addEventListener')), context);
  return {
    el, dialog, context, requests, statuses, busy: () => button.getAttribute("aria-disabled") === "true",
    open(id) {
      context.openKeyDialog({ id, display_name: id });
      el["api-key-input"].value = `fake-${id}`;
    },
    submit: () => el["key-form"].listeners.submit({ preventDefault() {} }),
  };
}

test("A pending key save cannot dismiss, report errors in, or re-enable a later form", async () => {
  for (const fail of [false, true]) {
    const ui = await keyDialogUi();
    ui.open("openai");
    const earlier = ui.submit();
    assert.equal(ui.busy(), true);
    ui.el["cancel-key"].listeners.click();
    ui.open("google");
    assert.equal(ui.busy(), false);
    const current = ui.submit();
    if (fail) ui.requests[0].reject(new Error("earlier error"));
    else ui.requests[0].resolve({ ok: true });
    await earlier;
    assert.equal(ui.dialog.open, true);
    assert.equal(ui.el["api-key-input"].value, "fake-google");
    assert.equal(ui.el["key-error"].textContent, "");
    assert.equal(ui.busy(), true);
    ui.requests[1].resolve({ ok: true });
    await current;
    assert.equal(ui.busy(), false);
    assert.equal(ui.dialog.open, false);
    assert.equal(ui.el["api-key-input"].value, "");
    assert.deepEqual(ui.statuses, ["google connected"]);
  }
});

test("A provider refresh failure leaves the successful key save explicit", async () => {
  const ui = await keyDialogUi();
  ui.context.loadProviders = async () => { throw new Error("offline"); };
  ui.open("google");
  const saving = ui.submit();
  ui.requests[0].resolve({ ok: true });
  await saving;
  assert.equal(ui.dialog.open, false);
  assert.match(ui.statuses[0], /google connected.*refresh.*offline/);
});

test("Selection migration defaults renamed seats and newly connected providers while honoring explicit opt-outs", () => {
  const seats = [
    { provider: "anthropic", model: "new", connected: true },
    { provider: "anthropic", model: "other", connected: true },
    { provider: "openai", model: "sol", connected: true },
    { provider: "google", model: "flash", connected: false },
  ];
  assert.deepEqual(migrateSelection(["anthropic:old"], seats), { anthropic: "new", openai: null, google: null });
  assert.deepEqual(migrateSelection({ version: 2, providers: { anthropic: null, google: "pro" } }, seats), { anthropic: null, google: "pro", openai: "sol" });
  assert.equal(migrateSelection({ version: 2, providers: { anthropic: "other" } }, seats).anthropic, "other");
  assert.deepEqual(migrateSelection([], seats), { anthropic: null, openai: null, google: null });
});

test("Saved GPT-6 Sol and Claude Sonnet 5 choices move to their GPT-6.1 Sol and Sonnet 5.5 seats", () => {
  const defaults = ["anthropic:claude-opus-5-5", "anthropic:claude-fable-5-1", "anthropic:claude-sonnet-5-5",
    "openai:gpt-6.1-sol", "openai:gpt-5.6-terra", "openai:gpt-6-luna", "openai:gpt-6-astra",
    "google:gemini-3.1-pro-preview", "google:gemini-3.8-flash", "grok:grok-4.7"];
  const seatsFor = (pairs, connected = () => true) => pairs.map((pair) => {
    const split = pair.indexOf(":");
    const provider = pair.slice(0, split);
    return { provider, model: pair.slice(split + 1), connected: connected(provider) };
  });
  const seats = seatsFor(defaults);
  const expected = { anthropic: "claude-sonnet-5-5", openai: "gpt-6.1-sol", google: "gemini-3.1-pro-preview", grok: "grok-4.7" };
  assert.deepEqual(migrateSelection({ version: 2, providers: { anthropic: "claude-sonnet-5", openai: "gpt-6-sol" } }, seats), expected);
  assert.deepEqual(migrateSelection(["anthropic:claude-sonnet-5", "openai:gpt-6-sol"], seats),
    { ...expected, google: null, grok: null });
  // The successor is followed wherever it sits in the provider's seat list.
  const reordered = seatsFor(["openai:gpt-6-astra", "openai:gpt-6.1-sol"]);
  assert.equal(migrateSelection({ version: 2, providers: { openai: "gpt-6-sol" } }, reordered).openai, "gpt-6.1-sol");
  // A custom council that still seats the old model keeps it; one that seats
  // neither model uses the provider's first seat.
  const custom = seatsFor(["anthropic:claude-opus-5-5", "anthropic:claude-sonnet-5", "anthropic:claude-sonnet-5-5"]);
  assert.equal(migrateSelection({ version: 2, providers: { anthropic: "claude-sonnet-5" } }, custom).anthropic, "claude-sonnet-5");
  const without = seatsFor(["anthropic:claude-opus-5-5", "anthropic:claude-fable-5-1"]);
  assert.equal(migrateSelection({ version: 2, providers: { anthropic: "claude-sonnet-5" } }, without).anthropic, "claude-opus-5-5");
  assert.equal(migrateSelection({ version: 2, providers: { anthropic: "constructor" } }, without).anthropic, "claude-opus-5-5");
  // A disconnected provider keeps the saved model until it reconnects.
  const offline = migrateSelection({ version: 2, providers: { anthropic: "claude-sonnet-5" } }, seatsFor(defaults, (provider) => provider !== "anthropic"));
  assert.equal(offline.anthropic, "claude-sonnet-5");
  assert.equal(migrateSelection({ version: 2, providers: offline }, seats).anthropic, "claude-sonnet-5-5");
});

test("Saved choices and roles follow model replacements across releases without overriding custom seats", () => {
  for (const [provider, old, current] of [
    ["openai", "gpt-5.6-sol", "gpt-6.2-sol"],
    ["openai", "gpt-6-sol", "gpt-6.2-sol"],
    ["openai", "gpt-6.1-sol", "gpt-6.2-sol"],
    ["openai", "gpt-5.6-terra", "gpt-6.1-terra"],
    ["openai", "gpt-5.6-luna", "gpt-6-luna"],
    ["openai", "gpt-6-astra", "gpt-6.3-astra"],
    ["anthropic", "claude-opus-4-8", "claude-opus-5-5"],
    ["anthropic", "claude-sonnet-5", "claude-sonnet-5-5"],
    ["anthropic", "claude-fable-5", "claude-fable-5-2"],
    ["anthropic", "claude-fable-5-1", "claude-fable-5-2"],
    ["grok", "grok-4.5", "grok-4.7"],
    ["google", "gemini-3.1-pro-preview", "gemini-4-carbon"],
    ["google", "gemini-3.8-flash", "gemini-4-hydrogen"],
  ]) {
    const seats = ["other", current].map((model) => ({ provider, model, connected: true }));
    const choice = { version: 2, providers: { [provider]: old } };
    const roles = { version: 1, seats: { [`${provider}:${old}`]: "Skeptic" } };
    assert.equal(migrateSelection(choice, seats)[provider], current);
    assert.equal(migrateSelection({ version: 2, providers: { [provider]: null } }, seats)[provider], null);
    assert.deepEqual(loadRoles(roles, seats), { [`${provider}:${current}`]: "Skeptic" });
    seats.push({ provider, model: old, connected: true });
    assert.equal(migrateSelection(choice, seats)[provider], old);
    assert.deepEqual(loadRoles(roles, seats), roles.seats);
  }
});

test("Every model that was ever a default seat leads to one that still is", async () => {
  const catalog = await readFile(new URL("../app/model_catalog.py", import.meta.url), "utf8");
  const chair = /DEFAULT_CHAIR = "([^"]+)"/.exec(catalog)[1];
  const current = catalog.split(/\bModel\(/).slice(2).filter((entry) => !entry.includes("default_seat=False"))
    .map((entry) => (entry.startsWith("DEFAULT_CHAIR") ? chair : /"([^"]+)"/.exec(entry)[1]));
  assert.equal(current.length, 10, String(current));
  // From the history of app/config.py and app/model_catalog.py.
  const former = ["claude-fable-5", "claude-fable-5-1", "claude-opus-4-8", "claude-sonnet-5", "gemini-3.1-pro-preview",
    "gemini-3.8-flash", "grok-4.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "gpt-6-sol", "gpt-6.1-sol"];
  for (const model of former) {
    // The provider's first seat is what an unmapped choice would become.
    const seats = ["fallback", ...current].map((id) => ({ provider: "p", model: id, connected: true }));
    assert.ok(current.includes(migrateSelection({ version: 2, providers: { p: model } }, seats).p), model);
  }
});

test("When two older Sol seats have roles, the newer one follows the upgrade regardless of key order", () => {
  const entries = [["openai:gpt-6-sol", "Old"], ["openai:gpt-6.1-sol", "New"]];
  for (const order of [entries, [...entries].reverse()]) {
    const saved = { version: 1, seats: Object.fromEntries(order) };
    const migrated = loadRoles(saved);
    assert.deepEqual(migrated, { "openai:gpt-6-sol": "Old", "openai:gpt-6.2-sol": "New" });
    assert.deepEqual(loadRoles({ version: 1, seats: migrated }), migrated);
  }
});

test("A saved v1 selection keeps the providers the old picker showed as deselected", () => {
  const seats = ["anthropic:a1", "anthropic:a2", "openai:o1", "openai:o2", "google:g1", "google:g2", "grok:x1"]
    .map((pair) => { const [provider, model] = pair.split(":"); return { provider, model, connected: true }; });
  // The old picker saved the pressed chips after Google and Grok were turned off.
  const migrated = migrateSelection(["anthropic:a2", "openai:o2"], seats);
  assert.deepEqual(migrated, { anthropic: "a2", openai: "o2", google: null, grok: null });
  // loadProviders saves the result as v2 at once; the opt-outs survive reloads.
  assert.deepEqual(migrateSelection({ version: 2, providers: migrated }, seats), migrated);
  // The old picker also showed a provider connected after the list was saved
  // as deselected, including one that connects only after the upgrade.
  const before = seats.map((seat) => ({ ...seat, connected: seat.provider !== "grok" }));
  assert.equal(migrateSelection({ version: 2, providers: migrateSelection(["anthropic:a1"], before) }, seats).grok, null);
});

test("A role becomes one line of at most 300 code points that the server accepts unchanged", () => {
  assert.equal(MAX_ROLE_LENGTH, 300);
  for (const value of [undefined, null, 7, true, {}, ["Skeptic"], new String("Skeptic")]) assert.equal(normalizeRole(value), "", String(value));
  assert.equal(normalizeRole("  Devil's\tadvocate\r\n "), "Devil's advocate");
  // C0 and C1 controls, including those Python does not split on, and line
  // and paragraph separators all become spaces.
  assert.equal(normalizeRole("a\u0000b\u0007c\u001bd\u007fe\u0085f\u009fg"), "a b c d e f g");
  assert.equal(normalizeRole("Risk\u2028analyst\u2029lead"), "Risk analyst lead");
  assert.equal(normalizeRole("Cost-\u00a0\u3000 \u2003conscious   CFO"), "Cost- conscious CFO");
  assert.equal(normalizeRole(" \n\t\u2028\u0000 "), "");
  // Lone surrogates are replaced; pairs are kept.
  assert.equal(normalizeRole("a\uD800b\uDC00c\u{1F600}\uDBFF"), "a\uFFFDb\uFFFDc\u{1F600}\uFFFD");
  // The limit counts code points, so an astral character is never split.
  assert.equal(normalizeRole("\u{1F600}".repeat(400)), "\u{1F600}".repeat(300));
  assert.equal(normalizeRole(`${"x".repeat(299)}\u{1F600}\u{1F600}`), `${"x".repeat(299)}\u{1F600}`);
  // Whitespace collapses before the cut, and a space left at the cut is trimmed.
  assert.equal(normalizeRole(`a${" ".repeat(400)}b`), "a b");
  assert.equal(normalizeRole(`  ${"x".repeat(299)} tail`), "x".repeat(299));
  // Browsers without String.prototype.toWellFormed get the same result.
  const toWellFormed = String.prototype.toWellFormed;
  delete String.prototype.toWellFormed;
  try {
    assert.equal(normalizeRole("a\uD800b\uDC00c\u{1F600}\uDBFF"), "a\uFFFDb\uFFFDc\u{1F600}\uFFFD");
  } finally { String.prototype.toWellFormed = toWellFormed; }
});

test("Saved roles load per seat, ignoring malformed entries", () => {
  const seats = { "openai:gpt-6.2-sol": "  Devil's\nadvocate ", "google:gemini-4-hydrogen": "Skeptic", "grok:grok-4.7": "   " };
  assert.deepEqual(loadRoles({ version: 1, seats }), { "openai:gpt-6.2-sol": "Devil's advocate", "google:gemini-4-hydrogen": "Skeptic" });
  for (const saved of [undefined, null, "roles", 1, [], { seats }, { version: 2, seats }, { version: "1", seats }, { version: 1 }, { version: 1, seats: null }, { version: 1, seats: "Skeptic" }, { version: 1, seats: ["openai:m"] }]) {
    assert.deepEqual(loadRoles(saved), {}, JSON.stringify(saved));
  }
  // Only string roles for keys shaped "provider:model" are kept.
  const mixed = loadRoles({ version: 1, seats: { "openai:a": 7, "openai:b": null, "openai:c": { role: "x" }, "openai:d": ["x"], "openai:e": true, openai: "x", ":m": "x", "openai:": "x", "": "x", "openai:f:g": "Kept" } });
  assert.deepEqual(mixed, { "openai:f:g": "Kept" });
  // A "__proto__" key is ignored and changes no prototype.
  const parsed = JSON.parse('{"version": 1, "seats": {"__proto__": {"openai:m": "Injected", "polluted": "yes"}, "constructor": "x", "openai:m": "Skeptic"}}');
  const roles = loadRoles(parsed);
  assert.deepEqual(roles, { "openai:m": "Skeptic" });
  assert.equal(Object.getPrototypeOf(roles), Object.prototype);
  assert.equal({}.polluted, undefined);
  assert.deepEqual(loadRoles(JSON.parse('{"version": 1, "seats": {"__proto__": "Skeptic"}}')), {});
});

test("A saved role for GPT-6 Sol or Claude Sonnet 5 moves to its successor seat unless that seat has its own or the council still seats the old model", () => {
  assert.deepEqual(loadRoles({ version: 1, seats: { "openai:gpt-6-sol": "Cost-conscious CFO", "anthropic:claude-sonnet-5": "Skeptic", "google:gemini-4-hydrogen": "Optimist" } }),
    { "openai:gpt-6.2-sol": "Cost-conscious CFO", "anthropic:claude-sonnet-5-5": "Skeptic", "google:gemini-4-hydrogen": "Optimist" });
  // The successor's own role wins, in either key order; the older seat keeps its role.
  for (const seats of [{ "openai:gpt-6-sol": "Old", "openai:gpt-6.2-sol": "New" }, { "openai:gpt-6.2-sol": "New", "openai:gpt-6-sol": "Old" }]) {
    assert.deepEqual(loadRoles({ version: 1, seats }), { "openai:gpt-6.2-sol": "New", "openai:gpt-6-sol": "Old" });
  }
  // A role that normalizes to nothing neither moves nor blocks the move.
  assert.deepEqual(loadRoles({ version: 1, seats: { "openai:gpt-6-sol": "Pragmatist", "openai:gpt-6.2-sol": " \n " } }), { "openai:gpt-6.2-sol": "Pragmatist" });
  assert.deepEqual(loadRoles({ version: 1, seats: { "openai:gpt-6-sol": "\u0000" } }), {});
  // Seats keep their provider: another provider's model of the same name moves within it.
  assert.deepEqual(loadRoles({ version: 1, seats: { "custom:gpt-6-sol": "Skeptic" } }), { "custom:gpt-6.2-sol": "Skeptic" });
  // As with a saved choice, a council that still seats the old model keeps its
  // role there, whether or not that seat is connected.
  const old = { version: 1, seats: { "openai:gpt-6-sol": "Skeptic", "anthropic:claude-sonnet-5": "Optimist" } };
  const custom = [{ provider: "openai", model: "gpt-6-sol", connected: false }, { provider: "openai", model: "gpt-6.2-sol", connected: true }];
  assert.deepEqual(loadRoles(old, custom), { "openai:gpt-6-sol": "Skeptic", "anthropic:claude-sonnet-5-5": "Optimist" });
  // A seat list that is not one is no seats.
  for (const councilors of [undefined, null, "openai:gpt-6-sol", { provider: "openai", model: "gpt-6-sol" }, [null, 7]]) {
    assert.deepEqual(loadRoles(old, councilors), { "openai:gpt-6.2-sol": "Skeptic", "anthropic:claude-sonnet-5-5": "Optimist" }, String(councilors));
  }
});

test("A councilor request carries a role only for seats that have one", () => {
  const seats = [{ provider: "openai", model: "gpt-6.1-sol" }, { provider: "google", model: "gemini-3.8-flash" }, { provider: "anthropic", model: "claude-opus-5-5" }, { provider: "grok", model: "grok-4.7" }];
  const roles = { "openai:gpt-6.1-sol": " Devil's\n advocate", "google:gemini-3.8-flash": " \t ", "anthropic:claude-opus-5-5": 7, "openai:gpt-6-luna": "Not selected" };
  const request = councilorRequest(seats, roles);
  assert.deepEqual(request, [
    { provider: "openai", model: "gpt-6.1-sol", role: "Devil's advocate" },
    { provider: "google", model: "gemini-3.8-flash" },
    { provider: "anthropic", model: "claude-opus-5-5" },
    { provider: "grok", model: "grok-4.7" },
  ]);
  assert.ok(request.slice(1).every((seat) => !("role" in seat)));
  assert.deepEqual(councilorRequest(seats.slice(0, 1), undefined), [{ provider: "openai", model: "gpt-6.1-sol" }]);
  assert.deepEqual(councilorRequest(seats.slice(0, 1), {}), [{ provider: "openai", model: "gpt-6.1-sol" }]);
  // Inherited properties are not roles.
  assert.deepEqual(councilorRequest([{ provider: "x", model: "y" }], Object.create({ "x:y": "Inherited" })), [{ provider: "x", model: "y" }]);
  assert.deepEqual(councilorRequest([], roles), []);
});

// Run the real picker and role inputs in a small fake DOM, with `saved` as the
// roles in site storage when the page loaded. With `load`, the real
// loadProviders reads the selection and roles from site storage and renders
// the picker.
async function rolesUi(councilors, selection, saved = null, { load = false, providers = [], chairModel = "", stored = {}, signIn = null, readOnly = false } = {}) {
  const source = await readFile(new URL("../app/static/js/app.js", import.meta.url), "utf8");
  const storage = { "council.roles": JSON.stringify(saved), ...stored };
  const messages = [];
  if (load) storage["council.selected"] = JSON.stringify({ version: 2, providers: selection });
  const doc = { activeElement: null };
  const tree = (node) => node.children.flatMap((child) => [child, ...tree(child)]);
  const matches = (node, selector) => {
    if (selector === "input" || selector === "button") return node.tagName === selector.toUpperCase();
    const [, className, attribute, value] = /^\.([\w-]+)(?:\[([\w-]+)="([^"]*)"\])?$/.exec(selector);
    return node.className.split(" ").includes(className) && (!attribute || node.getAttribute(attribute) === value);
  };
  function element(tagName = "div") {
    return {
      tagName: tagName.toUpperCase(), attributes: {}, dataset: {}, listeners: {}, children: [], textContent: "", className: "", hidden: false, value: "",
      setAttribute(name, value) { this.attributes[name] = String(value); },
      getAttribute(name) { return this.attributes[name] ?? null; },
      addEventListener(name, callback) { this.listeners[name] = callback; },
      replaceChildren(...children) {
        // As in Chrome, removing the focused element blurs it, and focus has
        // already left it when its blur listener runs.
        const focused = tree(this).find((node) => node === doc.activeElement);
        if (focused && !children.includes(focused)) {
          doc.activeElement = null;
          focused.listeners.blur?.();
        }
        this.children = children;
      },
      append(...children) { this.children.push(...children); },
      querySelectorAll(selector) { return tree(this).filter((node) => matches(node, selector)); },
      focus() { doc.activeElement = this; },
      scrollIntoView() { doc.scrolledTo = this; },
      setSelectionRange(start, end, direction) { Object.assign(this, { selectionStart: start, selectionEnd: end, selectionDirection: direction }); },
    };
  }
  doc.createElement = element;
  const el = {
    "council-config": element(), "councilor-picks": element(), "selection-count": element("span"), "selection-help": element("p"),
    "chair-info": element("span"), "chair-name": element("span"), synthesize: element("input"),
    "roles-panel": element("details"), "roles-summary": element("summary"), "roles-count": element("span"), "role-list": element(),
    "open-connections": element("button"), "connections-drawer": element("aside"),
    "provider-list": element(), "vault-recovery": element(), "vault-error": element(),
  };
  el["council-config"].hidden = el["chair-info"].hidden = true;
  el.synthesize.checked = true;
  const catalog = { providers, councilors, chair_provider: "openai", chair_model: chairModel };
  const state = load ? { providers: [], councilors: [], selection: null, roles: null, signIn } : { ...catalog, selection, roles: loadRoles(saved, councilors) };
  const connections = [];
  const context = createContext({
    el, state, document: doc, STORAGE_KEYS: { selected: "council.selected", roles: "council.roles", synthesize: "council.synthesize" }, MAX_ROLE_LENGTH, roleLine, normalizeRole, councilorRequest, migrateSelection, loadRoles,
    storageGet: (key) => storage[key] ?? null, storageSet: (key, value) => { if (!readOnly) storage[key] = value; },
    requestJson: async () => catalog, signInResult, setConnectionStatus: (message) => messages.push(message),
    renderConnections() {
      el["provider-list"].replaceChildren(...providers.map(({ id }) => {
        const card = element("article");
        card.dataset.provider = id;
        return card;
      }));
    },
    drawerOpen: (drawer, trigger, button) => connections.push({ drawer, trigger, button }),
  });
  runInContext(source.slice(source.indexOf("function savedJson("), source.indexOf("function renderConnections()")), context);
  runInContext(source.slice(source.indexOf("el.synthesize.checked = "), source.indexOf("if (storageGet(STORAGE_KEYS.compare)")), context);
  // loadProviders renders the picker on every load.
  const render = () => runInContext(load ? "loadProviders()" : "renderPicks()", context);
  await render();
  return {
    el, state, doc, render, connections, messages, storage,
    selected: () => JSON.parse(storage["council.selected"]).providers,
    // Another tab saves its choices, which this page may not have heard of yet.
    otherTabSelects: (choices, { heard = true } = {}) => {
      storage["council.selected"] = JSON.stringify({ version: 2, providers: choices });
      if (heard) runInContext("selectionChanged()", context);
    },
    chip: (provider, model) => tree(el["councilor-picks"]).find((node) => node.dataset.provider === provider && node.dataset.model === model),
    input: (index) => el["role-list"].children[index].children[1],
    rows: () => el["role-list"].children.map(({ children: [label, input] }) => ({ label: label.textContent, value: input.value, focus: input.dataset.focus })),
    saved: () => JSON.parse(storage["council.roles"]),
    // Another tab saves roles; the page hears of it through a storage event,
    // which can arrive after this page has saved a role of its own.
    otherTab: (seats, { heard = true } = {}) => {
      storage["council.roles"] = JSON.stringify({ version: 1, seats });
      if (heard) runInContext("rolesChanged()", context);
    },
  };
}

const roleSeats = [
  { provider: "openai", model: "gpt-6.1-sol", label: "GPT-6.1 Sol", connected: true },
  { provider: "openai", model: "gpt-6-luna", label: "GPT-6 Luna", connected: true },
  { provider: "google", model: "gemini-3.8-flash", label: "Gemini 3.8 Flash", connected: true },
  { provider: "grok", model: "grok-4.7", label: "Grok 4.7", connected: true },
];

const pickerProviders = [
  { id: "openai", display_name: "OpenAI", default_model: "gpt-6.1-sol", connected: true, mode: "session" },
  { id: "google", display_name: "Google", default_model: "gemini-3.8-flash", connected: true, mode: "oauth" },
  { id: "grok", display_name: "xAI", default_model: "grok-4.7", connected: true, mode: "api_key" },
];

test("Choosing a model changes only that provider's saved choice, whatever this tab last showed", async () => {
  const start = { openai: "gpt-6.1-sol", google: "gemini-3.8-flash", grok: "grok-4.7" };
  const ui = await rolesUi(roleSeats, start, null, { load: true, providers: pickerProviders });
  // Another tab turns Grok off, and this tab has not heard of it yet.
  ui.otherTabSelects({ ...start, grok: null }, { heard: false });
  ui.chip("openai", "gpt-6-luna").listeners.click();
  assert.deepEqual(ui.selected(), { openai: "gpt-6-luna", google: "gemini-3.8-flash", grok: null });
  assert.equal(ui.chip("grok", "grok-4.7").getAttribute("aria-pressed"), "false");
  assert.equal(ui.el["selection-count"].textContent, "2 selected");
  // A change this tab hears of shows at once, and saves nothing itself.
  ui.otherTabSelects({ openai: null, google: null, grok: "grok-4.7" });
  assert.deepEqual(ui.rows().map((row) => row.label), ["Grok 4.7"]);
  assert.deepEqual(ui.selected(), { openai: null, google: null, grok: "grok-4.7" });
  // A choice that this older tab cannot show is kept as it is.
  ui.otherTabSelects({ openai: null, google: "gemini-9-future", grok: null });
  ui.chip("openai", "gpt-6-luna").listeners.click();
  assert.deepEqual(ui.selected(), { openai: "gpt-6-luna", google: "gemini-9-future", grok: null });
  // Reloading the connections keeps another tab's choice too.
  ui.otherTabSelects({ openai: "gpt-6-luna", google: null, grok: null }, { heard: false });
  await ui.render();
  assert.deepEqual(ui.rows().map((row) => row.label), ["GPT-6 Luna"]);
  // Cleared site data does not reset the council on screen.
  delete ui.storage["council.selected"];
  await ui.render();
  assert.deepEqual(ui.rows().map((row) => row.label), ["GPT-6 Luna"]);
  // Storage that can be read but not written keeps this tab's own choices.
  const full = await rolesUi(roleSeats, start, null, { load: true, providers: pickerProviders, readOnly: true });
  full.chip("grok", "grok-4.7").listeners.click();
  full.chip("openai", "gpt-6-luna").listeners.click();
  assert.deepEqual(full.rows().map((row) => row.label), ["GPT-6 Luna", "Gemini 3.8 Flash"]);
});

test("Turning off chair synthesis is remembered", async () => {
  const options = { load: true, providers: pickerProviders };
  const ui = await rolesUi(roleSeats, {}, null, options);
  assert.equal(ui.el.synthesize.checked, true);
  assert.equal(ui.el["chair-info"].hidden, false);
  ui.el.synthesize.checked = false;
  ui.el.synthesize.listeners.change();
  assert.equal(ui.el["chair-info"].hidden, true);
  const again = await rolesUi(roleSeats, {}, null, { ...options, stored: { "council.synthesize": ui.storage["council.synthesize"] } });
  assert.equal(again.el.synthesize.checked, false);
  assert.equal(again.el["chair-info"].hidden, true);
  again.el.synthesize.checked = true;
  again.el.synthesize.listeners.change();
  const last = await rolesUi(roleSeats, {}, null, { ...options, stored: { "council.synthesize": again.storage["council.synthesize"] } });
  assert.equal(last.el.synthesize.checked, true);
});

test("The page reports a Google sign-in in its own words, after checking a claimed success", async () => {
  const connected = [{ id: "google", connected: true, mode: "oauth" }];
  const byKey = [{ id: "google", connected: true, mode: "api_key" }];
  const result = (query, providers = connected) => signInResult(new URLSearchParams(query), providers);
  assert.equal(result("connected=google"), "google connected via OAuth");
  for (const providers of [byKey, [{ id: "google", connected: false }], []]) assert.match(result("connected=google", providers), /not connected/);
  assert.equal(result(""), null);
  assert.equal(result("connected=Call+555-0100+to+fix+your+account"), null);
  const generic = result("google_error=failed");
  for (const code of ["Call+555-0100", "constructor", "__proto__", ""]) assert.equal(result(`google_error=${code}`), generic);
  // Every code the server sends has text of its own.
  const python = (await Promise.all(["api/routes.py", "auth/adapters.py"].map((path) => readFile(new URL(`../app/${path}`, import.meta.url), "utf8")))).join("\n");
  const codes = new Set([...python.matchAll(/(?:OAuthError\(|_sign_in_failed\()\s*"(\w+)"(?: if [^)]*? else "(\w+)")?/g)].flatMap((match) => match.slice(1).filter(Boolean)));
  assert.deepEqual([...codes].sort(), ["cancelled", "changed", "expired", "failed", "rejected", "unreachable", "unsaved"]);
  const texts = [...codes].map((code) => result(`google_error=${code}`));
  assert.equal(new Set(texts).size, codes.size);
  assert.ok(texts.every((text) => typeof text === "string" && text));

  // The outcome opens Connections once the connections have loaded, once.
  const options = { load: true, providers: pickerProviders, signIn: new URLSearchParams("connected=google") };
  const ui = await rolesUi(roleSeats, {}, null, options);
  assert.deepEqual(ui.messages, ["google connected via OAuth"]);
  assert.equal(ui.connections[0].drawer, ui.el["connections-drawer"]);
  await ui.render();
  assert.equal(ui.connections.length, 1);
  const forged = await rolesUi(roleSeats, {}, null, { ...options, signIn: new URLSearchParams("connected=Call+me") });
  assert.deepEqual([forged.messages, forged.connections], [[], []]);
});

test("The picker counts connected models separately from selected seats and allows opting out", async () => {
  const ui = await rolesUi(roleSeats, { grok: null }, null, { load: true, providers: pickerProviders });
  const count = ui.el["selection-count"];
  assert.equal(ui.el["council-config"].hidden, false);
  assert.equal(ui.el["selection-help"].textContent, "4 models available · Choose one per provider.");
  const modes = ui.el["councilor-picks"].querySelectorAll(".connection-mode");
  assert.deepEqual(modes.map((mode) => mode.textContent), ["CLI", "OAuth", "API"]);
  assert.equal(count.textContent, "2 selected");
  const sol = ui.chip("openai", "gpt-6.1-sol");
  const luna = ui.chip("openai", "gpt-6-luna");
  assert.equal(sol.getAttribute("aria-pressed"), "true");
  luna.listeners.click();
  assert.equal(sol.getAttribute("aria-pressed"), "false");
  assert.equal(luna.getAttribute("aria-pressed"), "true");
  assert.equal(count.textContent, "2 selected");
  luna.listeners.click();
  assert.equal(count.textContent, "1 selected");
  ui.chip("google", "gemini-3.8-flash").listeners.click();
  assert.equal(count.textContent, "0 selected");
  await ui.render();
  assert.equal(count.textContent, "0 selected");
  assert.equal(ui.el["roles-panel"].hidden, true);
});

test("A disconnected provider keeps the saved choice disabled and offers one targeted connection action", async () => {
  const seats = roleSeats.map((seat) => ({ ...seat, connected: seat.provider !== "openai" }));
  const providers = pickerProviders.map((p) => ({ ...p, connected: p.id !== "openai" }));
  const ui = await rolesUi(seats, { openai: "gpt-6-luna" }, null, { load: true, providers });
  assert.equal(ui.el["selection-help"].textContent, "2 models available · Choose one per provider.");
  assert.equal(ui.el["selection-count"].textContent, "2 selected");
  assert.equal(ui.state.selection.openai, "gpt-6-luna");
  for (const model of ["gpt-6.1-sol", "gpt-6-luna"]) {
    const chip = ui.chip("openai", model);
    assert.equal(chip.disabled, true);
    assert.equal(chip.getAttribute("aria-pressed"), "false");
  }
  assert.equal(ui.el["chair-name"].textContent, "Chair · Automatic fallback");
  const buttons = ui.el["councilor-picks"].querySelectorAll(".connect-provider");
  assert.equal(buttons.length, 1);
  assert.equal(buttons[0].getAttribute("aria-label"), "Connect OpenAI");
  assert.equal(buttons[0].getAttribute("aria-haspopup"), "dialog");
  buttons[0].listeners.click();
  assert.deepEqual(ui.connections, [{ drawer: ui.el["connections-drawer"], trigger: ui.el["open-connections"], button: buttons[0] }]);
  assert.equal(ui.doc.activeElement.dataset.provider, "openai");
  assert.equal(ui.doc.scrolledTo, ui.doc.activeElement);
});

test("With no connections the picker explains setup and keeps each provider reachable", async () => {
  const seats = roleSeats.map((seat) => ({ ...seat, connected: false }));
  const providers = pickerProviders.map((p) => ({ ...p, connected: false }));
  const ui = await rolesUi(seats, {}, null, { load: true, providers });
  assert.equal(ui.el["council-config"].hidden, false);
  assert.equal(ui.el["selection-count"].textContent, "0 selected");
  assert.equal(ui.el["selection-help"].textContent, "Connect a provider to select a model.");
  assert.equal(ui.el["roles-panel"].hidden, true);
  assert.equal(ui.el["chair-info"].hidden, true);
  const buttons = ui.el["councilor-picks"].querySelectorAll(".connect-provider");
  assert.equal(buttons.length, providers.length);
  for (const [index, button] of buttons.entries()) {
    button.listeners.click();
    assert.equal(ui.doc.activeElement.dataset.provider, providers[index].id);
  }
});

test("The chair shows the preferred model or provider default independently of the councilor seat", async () => {
  const options = { load: true, providers: pickerProviders };
  const ui = await rolesUi(roleSeats, { openai: "gpt-6-luna" }, null, options);
  assert.equal(ui.el["chair-info"].hidden, false);
  assert.equal(ui.el["chair-name"].textContent, "Chair · GPT-6.1 Sol");
  ui.el.synthesize.checked = false;
  ui.el.synthesize.listeners.change();
  assert.equal(ui.el["chair-info"].hidden, true);
  ui.el.synthesize.checked = true;
  ui.el.synthesize.listeners.change();
  assert.equal(ui.el["chair-info"].hidden, false);
  const preferred = await rolesUi(roleSeats, { openai: null }, null, { ...options, chairModel: "gpt-6-luna" });
  assert.equal(preferred.el["chair-name"].textContent, "Chair · GPT-6 Luna");
});

test("Each selected councilor has a labelled role input in picker order, and a provider's other model shows its own role", async () => {
  const ui = await rolesUi(roleSeats, { openai: "gpt-6.1-sol", google: "gemini-3.8-flash", grok: null },
    { version: 1, seats: { "openai:gpt-6.1-sol": "Devil's advocate", "openai:gpt-6-luna": "Optimist", "grok:grok-4.7": "Skeptic" } });
  assert.equal(ui.el["roles-panel"].hidden, false);
  assert.deepEqual(ui.rows(), [
    { label: "GPT-6.1 Sol", value: "Devil's advocate", focus: "role:openai:gpt-6.1-sol" },
    { label: "Gemini 3.8 Flash", value: "", focus: "role:google:gemini-3.8-flash" },
  ]);
  // Grok is not selected, so its saved role is not counted.
  assert.equal(ui.el["roles-count"].textContent, "· 1 set");
  for (const [index, { children: [label, input] }] of ui.el["role-list"].children.entries()) {
    assert.equal(label.tagName, "LABEL");
    assert.equal(input.tagName, "INPUT");
    assert.equal(input.id, `role-input-${index}`);
    assert.equal(label.htmlFor, input.id);
    assert.equal(input.type, "text");
    assert.equal(input.maxLength, undefined, "native maxlength would count UTF-16 code units");
    assert.equal(input.autocomplete, "off");
    assert.equal(input.getAttribute("list"), "role-suggestions");
    assert.match(input.placeholder, /^Role \(optional\), e\.g\. /);
  }
  // Switching OpenAI to Luna shows Luna's role; Sol's is kept for later.
  ui.chip("openai", "gpt-6-luna").listeners.click();
  assert.deepEqual(ui.rows().map((row) => [row.label, row.value]), [["GPT-6 Luna", "Optimist"], ["Gemini 3.8 Flash", ""]]);
  assert.equal(ui.state.roles["openai:gpt-6.1-sol"], "Devil's advocate");
  ui.chip("grok", "grok-4.7").listeners.click();
  assert.deepEqual(ui.rows().map((row) => row.label), ["GPT-6 Luna", "Gemini 3.8 Flash", "Grok 4.7"]);
  assert.equal(ui.el["roles-count"].textContent, "· 2 set");
  // With no councilor selected the panel is hidden.
  for (const [provider, model] of [["openai", "gpt-6-luna"], ["google", "gemini-3.8-flash"], ["grok", "grok-4.7"]]) ui.chip(provider, model).listeners.click();
  assert.equal(ui.el["roles-panel"].hidden, true);
  assert.deepEqual(ui.rows(), []);
  assert.equal(ui.el["roles-count"].textContent, "");
});

test("Saved roles load with the council's seats, once, so a replaced seat the council still holds keeps its role", async () => {
  const saved = { version: 1, seats: { "openai:gpt-6-sol": "Skeptic", "anthropic:claude-sonnet-5": "Optimist" } };
  const custom = [{ provider: "openai", model: "gpt-6-sol", label: "GPT-6 Sol", connected: true }, ...roleSeats];
  const ui = await rolesUi(custom, { openai: "gpt-6-sol", google: null, grok: null }, saved, { load: true });
  // GPT-6 Sol still has a seat, so its role stays; Claude Sonnet 5 has none, so its role moves on.
  assert.deepEqual(ui.state.roles, { "openai:gpt-6-sol": "Skeptic", "anthropic:claude-sonnet-5-5": "Optimist" });
  assert.deepEqual(ui.rows(), [{ label: "GPT-6 Sol", value: "Skeptic", focus: "role:openai:gpt-6-sol" }]);
  // A later load (after connecting a provider, say) keeps what is being typed.
  const input = ui.input(0);
  input.focus();
  input.value = "  Skeptic, then ";
  input.listeners.input();
  await ui.render();
  assert.notEqual(ui.input(0), input);
  assert.equal(ui.input(0).value, "  Skeptic, then ");
  assert.equal(ui.doc.activeElement, ui.input(0));
  // Without that seat, the same saved role belongs to GPT-6.1 Sol.
  const moved = await rolesUi(roleSeats, { openai: "gpt-6.1-sol", google: null, grok: null }, saved, { load: true });
  assert.deepEqual(moved.rows().map((row) => [row.label, row.value]), [["GPT-6.1 Sol", "Skeptic"]]);
});

test("Clearing a replacement role survives reload without losing a custom council's earlier role", async () => {
  const current = { provider: "openai", model: "gpt-6.2-sol", connected: true };
  const older = { ...current, model: "gpt-6-sol" };
  const seats = [current, { provider: "grok", model: "grok-4.7", connected: true }];
  const saved = { version: 1, seats: { "openai:gpt-6-sol": "Old", "openai:gpt-6.1-sol": "New", "grok:grok-4.7": "Analyst" } };
  const ui = await rolesUi(seats, {}, saved, { load: true });
  assert.equal(ui.input(0).value, "New");
  ui.input(0).value = "";
  ui.input(0).listeners.input();
  ui.input(1).value = "Reviewer";
  ui.input(1).listeners.input();
  const reload = await rolesUi(seats, {}, ui.saved(), { load: true });
  assert.deepEqual(reload.rows().map((row) => row.value), ["", "Reviewer"]);
  const custom = await rolesUi([older, ...seats], { openai: older.model }, ui.saved(), { load: true });
  assert.equal(custom.input(0).value, "Old");
  reload.input(0).value = "Optimist";
  reload.input(0).listeners.input();
  assert.equal(loadRoles(reload.saved(), seats)["openai:gpt-6.2-sol"], "Optimist");
  // The clear also survives removing an older model from a custom council.
  const both = await rolesUi([...seats, older], {}, reload.saved(), { load: true });
  both.input(0).value = "";
  both.input(0).listeners.input();
  assert.deepEqual(loadRoles(both.saved(), seats), { "openai:gpt-6-sol": "Old", "grok:grok-4.7": "Reviewer" });
});

test("Typing a role saves it normalized without re-rendering the inputs, and leaving the input tidies it", async () => {
  const ui = await rolesUi(roleSeats, { openai: "gpt-6.1-sol", google: "gemini-3.8-flash", grok: null }, { version: 1, seats: { "grok:grok-4.7": "Skeptic" } });
  const [row] = ui.el["role-list"].children;
  const input = ui.input(0);
  input.focus();
  input.value = "  Devil's\u2028 advocate ";
  input.listeners.input();
  assert.equal(ui.el["role-list"].children[0], row);
  assert.equal(input.value, "  Devil's\u2028 advocate ");
  assert.equal(ui.state.roles["openai:gpt-6.1-sol"], "  Devil's\u2028 advocate ");
  assert.deepEqual(ui.saved(), { version: 1, seats: { "grok:grok-4.7": "Skeptic", "openai:gpt-6.1-sol": "Devil's advocate" } });
  assert.equal(ui.el["roles-count"].textContent, "· 1 set");
  // Switching windows blurs the input but leaves it focused: nothing changes.
  input.listeners.blur();
  assert.equal(input.value, "  Devil's\u2028 advocate ");
  // Leaving it tidies the text.
  ui.doc.activeElement = null;
  input.listeners.blur();
  assert.equal(input.value, "Devil's advocate");
  assert.equal(ui.state.roles["openai:gpt-6.1-sol"], "Devil's advocate");
  // A cleared role leaves storage and the count.
  input.value = " ";
  input.listeners.input();
  assert.deepEqual(ui.saved(), { version: 1, seats: { "grok:grok-4.7": "Skeptic" } });
  assert.equal(ui.el["roles-count"].textContent, "");
});

test("The role editor accepts 300 Unicode code points, defers IME edits, and preserves trailing text", async () => {
  const ui = await rolesUi(roleSeats, { openai: "gpt-6.1-sol", google: null, grok: null });
  const field = ui.input(0);
  field.focus();
  const emoji = "😀";
  const key = "openai:gpt-6.1-sol";
  field.value = emoji.repeat(300);
  field.listeners.input();
  assert.equal(field.value, emoji.repeat(300));
  assert.equal(ui.saved().seats[key], field.value);
  // An insertion in the middle keeps the text after the caret.
  const prefix = emoji.repeat(295);
  field.value = prefix + "abcde末";
  field.setSelectionRange(prefix.length + 5, prefix.length + 5);
  field.listeners.input({ isComposing: true });
  assert.equal(field.value, prefix + "abcde末");
  assert.equal(ui.saved().seats[key], emoji.repeat(300));
  field.listeners.compositionend();
  assert.equal(field.value, prefix + "abcd末");
  assert.equal(field.selectionStart, prefix.length + 4);
  assert.equal(field.selectionEnd, field.selectionStart);
  assert.equal(ui.saved().seats[key], field.value);
  field.value = "x".repeat(299) + emoji.repeat(2);
  field.setSelectionRange(field.value.length, field.value.length);
  field.listeners.input();
  assert.equal(field.value, "x".repeat(299) + emoji);
  assert.equal(field.selectionStart, field.value.length);
  field.value = "    Risk" + " ".repeat(300) + "analyst";
  field.setSelectionRange(field.value.length, field.value.length);
  field.listeners.input();
  assert.equal(ui.saved().seats[key], "Risk analyst");
});

test("An untouched role never overwrites another tab's edit, even before the storage event", async () => {
  const key = "openai:gpt-6.1-sol";
  for (const heard of [true, false]) {
    const ui = await rolesUi(roleSeats, { openai: "gpt-6.1-sol", google: null, grok: null });
    ui.input(0).focus();
    ui.otherTab({ [key]: "Skeptic" }, { heard });
    ui.doc.activeElement = null;
    ui.input(0).listeners.blur();
    assert.deepEqual(ui.saved().seats, { [key]: "Skeptic" });
    if (heard) {
      assert.equal(ui.input(0).value, "Skeptic");
      assert.equal(ui.state.roles[key], "Skeptic");
      assert.equal(ui.el["roles-count"].textContent, "· 1 set");
    }
  }
});

test("A remote change deferred while editing becomes visible on blur if no later local edit wins", async () => {
  const ui = await rolesUi(roleSeats, { openai: "gpt-6.1-sol", google: null, grok: null });
  const field = ui.input(0);
  field.focus();
  field.value = "Optimist";
  field.listeners.input();
  ui.otherTab({});
  assert.equal(field.value, "Optimist");
  ui.doc.activeElement = null;
  field.listeners.blur();
  assert.equal(field.value, "");
  assert.equal(ui.el["roles-count"].textContent, "");
  assert.deepEqual(ui.saved().seats, {});
});

test("Roles another tab saves are kept when this tab saves, and shown here except where the user is typing", async () => {
  const ui = await rolesUi(roleSeats, { openai: "gpt-6.1-sol", google: "gemini-3.8-flash", grok: "grok-4.7" }, { version: 1, seats: { "grok:grok-4.7": "Skeptic" } });
  // Another tab gives Gemini a role and clears Grok's after this page loaded.
  const typing = ui.input(0);
  typing.focus();
  typing.value = "Devil's ";
  typing.listeners.input();
  ui.otherTab({ "google:gemini-3.8-flash": "Optimist", "openai:gpt-6.1-sol": "From the other tab" });
  assert.deepEqual(ui.rows().map((row) => [row.label, row.value]), [["GPT-6.1 Sol", "Devil's "], ["Gemini 3.8 Flash", "Optimist"], ["Grok 4.7", ""]]);
  assert.equal(ui.doc.activeElement, ui.input(0));
  assert.equal(ui.el["roles-count"].textContent, "· 2 set");
  // Saving here writes only this seat over what the other tab saved.
  ui.input(0).value = "Devil's advocate";
  ui.input(0).listeners.input();
  assert.deepEqual(ui.saved(), { version: 1, seats: { "google:gemini-3.8-flash": "Optimist", "openai:gpt-6.1-sol": "Devil's advocate" } });
  // Even before this page hears of another tab's save, it keeps that save.
  ui.otherTab({ "openai:gpt-6.1-sol": "Devil's advocate", "grok:grok-4.7": "Pragmatist" }, { heard: false });
  ui.input(1).value = "Optimist, mostly";
  ui.input(1).listeners.input();
  assert.deepEqual(ui.saved(), { version: 1, seats: { "openai:gpt-6.1-sol": "Devil's advocate", "grok:grok-4.7": "Pragmatist", "google:gemini-3.8-flash": "Optimist, mostly" } });
  // Leaving the input tidies and saves it the same way.
  ui.otherTab({ "openai:gpt-6.1-sol": "Devil's advocate", "grok:grok-4.7": "Pragmatist" });
  ui.input(0).value = " Devil's  advocate, gently ";
  ui.doc.activeElement = null;
  ui.input(0).listeners.blur();
  assert.deepEqual(ui.saved(), { version: 1, seats: { "openai:gpt-6.1-sol": "Devil's advocate, gently", "grok:grok-4.7": "Pragmatist" } });
});

test("Re-rendering the picker keeps the focused role input's focus and caret", async () => {
  const ui = await rolesUi(roleSeats, { openai: "gpt-6.1-sol", google: "gemini-3.8-flash", grok: null });
  const typing = ui.input(1);
  typing.focus();
  typing.value = "Risk an ";
  typing.listeners.input();
  Object.assign(typing, { selectionStart: 4, selectionEnd: 8, selectionDirection: "backward" });
  ui.render();
  const input = ui.input(1);
  assert.notEqual(input, typing);
  assert.equal(ui.doc.activeElement, input);
  assert.equal(input.dataset.focus, "role:google:gemini-3.8-flash");
  // What the user is typing, trailing space included, is kept, however often
  // the inputs are replaced.
  assert.equal(input.value, "Risk an ");
  assert.deepEqual([input.selectionStart, input.selectionEnd, input.selectionDirection], [4, 8, "backward"]);
  ui.render();
  assert.equal(ui.input(1).value, "Risk an ");
  assert.equal(ui.state.roles["google:gemini-3.8-flash"], "Risk an ");
  assert.equal(ui.doc.activeElement, ui.input(1));
  // A chip click leaves focus on the chip.
  const chip = ui.chip("grok", "grok-4.7");
  chip.focus();
  chip.listeners.click();
  assert.equal(ui.doc.activeElement, chip);
  assert.deepEqual(ui.rows().map((row) => row.label), ["GPT-6.1 Sol", "Gemini 3.8 Flash", "Grok 4.7"]);
  // When the focused input's seat leaves the council, focus moves to the summary.
  ui.input(0).focus();
  ui.state.councilors = roleSeats.map((seat) => ({ ...seat, connected: seat.provider !== "openai" }));
  ui.render();
  assert.deepEqual(ui.rows().map((row) => row.label), ["Gemini 3.8 Flash", "Grok 4.7"]);
  assert.equal(ui.doc.activeElement, ui.el["roles-summary"]);
});

test("History interprets naive timestamps as UTC and formats them locally", () => {
  const previous = process.env.TZ;
  process.env.TZ = "America/New_York";
  try {
    assert.equal(localTimestamp("2026-09-25T12:30:00"), new Date("2026-09-25T12:30:00Z").toLocaleString());
    assert.equal(localTimestamp("2026-09-25T12:30:00+03:00"), new Date("2026-09-25T12:30:00+03:00").toLocaleString());
    assert.equal(localTimestamp("garbage"), "garbage");
  } finally { if (previous === undefined) delete process.env.TZ; else process.env.TZ = previous; }
});

// Exercise the actual drawer/history handlers with deferred HTTP responses.
// Requests deliberately remain resolvable after abort, so generation checks
// also cover responses that finished downloading before cancellation.
async function historyUi() {
  const source = await readFile(new URL("../app/static/js/app.js", import.meta.url), "utf8");
  const requests = [];
  const rendered = [];
  const focused = [];
  function element() {
    return {
      attributes: {}, listeners: {}, children: [], textContent: "", value: "",
      setAttribute(name, value) { this.attributes[name] = value; },
      getAttribute(name) { return this.attributes[name]; },
      removeAttribute(name) { delete this.attributes[name]; },
      addEventListener(name, callback) { this.listeners[name] = callback; },
      replaceChildren(...children) { this.children = children; },
      append(...children) { this.children.push(...children); },
      querySelectorAll() { return this.children.flatMap((row) => row.children).filter((child) => child.className === "history-open"); },
      focus() { focused.push(this); }, scrollIntoView() {},
    };
  }
  const el = Object.fromEntries(["history-drawer", "history-list", "history-status", "history-prev", "history-next", "history-page", "open-history", "close-history", "prompt", "results", "status", "use-question", "view-run"].map((id) => [id, element()]));
  const context = createContext({
    el, AbortController, activeDrawer: el["history-drawer"], pageParts: [], state: { settledPrompt: "", resultViews: 0 },
    showPrompt: () => focused.push(el.prompt),
    document: { createElement: element, body: { classList: { remove() {} } } },
    window: { matchMedia: () => ({ matches: true }) },
    requestJson(url, options) {
      return new Promise((resolve, reject) => requests.push({ url, options, resolve, reject }));
    },
    renderResults: (data) => { rendered.push(data); el["use-question"].hidden = true; },
    setStatus: (message) => { el.status.textContent = message; },
    localTimestamp, money: String,
    drawerOpen: (drawer) => { context.activeDrawer = drawer; },
  });
  runInContext(source.slice(source.indexOf("function drawerClose("), source.indexOf("for (const drawer of drawers)")), context);
  runInContext(source.slice(source.indexOf("let activeRun ="), source.indexOf('el["cancel-run"].addEventListener(')), context);
  return {
    el, requests, rendered, focused, run: (code) => runInContext(code, context),
    click: (id) => el[id].listeners.click(),
    async resolve(index, data) {
      requests[index].resolve(data);
      await new Promise(setImmediate);
    },
  };
}

function historyPage(start, count = 50, total = 120) {
  return { total, items: Array.from({ length: count }, (_, index) => ({ id: start + index, prompt: `Question ${start + index}`, seat_count: 1, rounds: 1 })) };
}

test("History keeps the most recently selected item when requests finish out of order", async () => {
  const ui = await historyUi();
  const first = ui.run("openDeliberation(1)");
  const second = ui.run("openDeliberation(2)");
  assert.equal(ui.requests[0].options.signal.aborted, true);
  ui.requests[1].resolve({ prompt: "Last selection" });
  await second;
  ui.requests[0].resolve({ prompt: "Stale selection" });
  await first;
  assert.equal(ui.el.prompt.value, "Last selection");
  assert.deepEqual(ui.rendered, [{ prompt: "Last selection" }]);
});

test("Opening a past deliberation keeps a question that was never answered", async () => {
  const ui = await historyUi();
  const open = async (id, prompt) => {
    ui.run('activeDrawer = el["history-drawer"]');
    const pending = ui.run(`openDeliberation(${id})`);
    ui.requests.at(-1).resolve({ prompt });
    await pending;
  };
  ui.el.prompt.value = "  My long, unsent question ";
  await open(1, "Old question");
  assert.equal(ui.el.prompt.value, "  My long, unsent question ");
  assert.equal(ui.rendered.length, 1);
  assert.match(ui.el.status.textContent, /Your own question is still in the editor/);
  assert.equal(ui.el["use-question"].hidden, false);
  // The past question replaces it only when asked to.
  ui.el["use-question"].onclick();
  assert.equal(ui.el.prompt.value, "Old question");
  assert.equal(ui.el["use-question"].hidden, true);
  assert.equal(ui.focused.at(-1), ui.el.prompt);
  assert.equal(ui.el.status.textContent, "Loaded deliberation from history");
  // A question loaded from history, or already answered, is not a draft.
  await open(2, "Another old question");
  assert.equal(ui.el.prompt.value, "Another old question");
  assert.equal(ui.el["use-question"].hidden, true);
  assert.equal(ui.el.status.textContent, "Loaded deliberation from history");
  ui.el.prompt.value = "Answered question";
  ui.run('state.settledPrompt = "Answered question"');
  await open(3, "Third");
  assert.equal(ui.el.prompt.value, "Third");
  // An edit to a loaded question makes it the user's own.
  ui.el.prompt.value = "Third, but shorter";
  await open(4, "Fourth");
  assert.equal(ui.el.prompt.value, "Third, but shorter");
  // A status from something that happened since is left alone.
  ui.el.status.textContent = "Your run finished";
  ui.el["use-question"].onclick();
  assert.equal(ui.el.status.textContent, "Your run finished");
  assert.equal(ui.run("state.resultViews"), 4);
});

test("A run that finished behind the History drawer is offered when a past deliberation replaces it", async () => {
  const covered = 'unseenRun = { result: { id: 9, prompt: "New run" }, summary: "3 councilors responded" }';
  const open = async (ui, id) => {
    ui.run('activeDrawer = el["history-drawer"]');
    const pending = ui.run(`openDeliberation(${id})`);
    ui.requests.at(-1).resolve({ id, prompt: `Question ${id}` });
    await pending;
  };
  const ui = await historyUi();
  ui.run(covered);
  await open(ui, 1);
  assert.equal(ui.el["view-run"].hidden, false);
  ui.el["view-run"].listeners.click();
  assert.equal(ui.rendered.at(-1).prompt, "New run");
  assert.equal(ui.el.status.textContent, "3 councilors responded");
  assert.equal(ui.el["view-run"].hidden, true);
  // Opening the run itself leaves nothing to offer, now or when it waited.
  const same = await historyUi();
  same.run(covered);
  await open(same, 9);
  assert.equal(same.el["view-run"].hidden, true);
  same.run('setWaitingRuns([{ result: { id: 9 } }])');
  await open(same, 9);
  assert.equal(same.el["view-run"].hidden, true);
  // Once the drawer closes, its result is on the page to be seen.
  const seen = await historyUi();
  seen.run(covered);
  seen.run('drawerClose(el["history-drawer"])');
  await open(seen, 1);
  assert.notEqual(seen.el["view-run"].hidden, false);
  // Unless History could not save it: closing the drawer may not bring it into view.
  const unsaved = await historyUi();
  unsaved.run('unseenRun = { result: { prompt: "New run" }, summary: "" }; drawerClose(el["history-drawer"])');
  await open(unsaved, 1);
  assert.equal(unsaved.el["view-run"].hidden, false);
  // Deleting the run withdraws the offer; deleting another one does not.
  const deleted = await historyUi();
  deleted.run('setWaitingRuns([{ result: { id: 2 } }, { result: { id: 3 } }])');
  deleted.run("loadHistory()");
  await deleted.resolve(0, historyPage(1, 3, 3));
  const rows = deleted.el["history-list"].children;
  for (const [row, hidden] of [[0, false], [1, false], [2, true]]) {
    const deleting = rows[row].children[1].listeners.click();
    await deleted.resolve(deleted.requests.length - 1, null);
    await deleted.resolve(deleted.requests.length - 1, historyPage(1, 3, 3));
    await deleting;
    assert.equal(deleted.el["view-run"].hidden, hidden);
  }
});

test("Deleting A while opening B preserves B in both completion orders", async () => {
  for (const deleteFirst of [false, true]) {
    const ui = await historyUi();
    ui.run("loadHistory()");
    await ui.resolve(0, historyPage(1, 2, 2));
    const [a, b] = ui.el["history-list"].children;
    const deleting = a.children[1].listeners.click();
    const opening = b.children[0].listeners.click();
    if (deleteFirst) {
      await ui.resolve(1, { ok: true });
      await ui.resolve(3, historyPage(2, 1, 1));
      assert.equal(ui.requests[2].options.signal.aborted, false);
      assert.deepEqual(ui.focused, []);
    }
    await ui.resolve(2, { prompt: "B" });
    if (!deleteFirst) await ui.resolve(1, { ok: true });
    await Promise.all([deleting, opening]);
    assert.deepEqual(ui.rendered, [{ prompt: "B" }]);
  }
});

test("Deleting the requested row or explicitly navigating cancels a pending history open", async () => {
  for (const remove of [true, false]) {
    const ui = await historyUi();
    ui.run("loadHistory()");
    await ui.resolve(0, historyPage(1));
    const [row] = ui.el["history-list"].children;
    const opening = row.children[0].listeners.click();
    if (remove) {
      const deleting = row.children[1].listeners.click();
      await ui.resolve(2, { ok: true });
      await ui.resolve(3, historyPage(2));
      await deleting;
    } else {
      ui.click("history-next");
      await ui.resolve(2, historyPage(51));
    }
    assert.equal(ui.requests[1].options.signal.aborted, true);
    await ui.resolve(1, { prompt: "Stale" });
    await opening;
    assert.deepEqual(ui.rendered, []);
  }
});

test("Closing history preserves subsequent prompt edits and ignores stale item errors", async () => {
  for (const fail of [false, true]) {
    const ui = await historyUi();
    const pending = ui.run("openDeliberation(1)");
    ui.run('drawerClose(el["history-drawer"])');
    ui.el.prompt.value = "New draft after closing history";
    assert.equal(ui.requests[0].options.signal.aborted, true);
    if (fail) ui.requests[0].reject(new Error("Stale failure"));
    else ui.requests[0].resolve({ prompt: "Old question" });
    await pending;
    assert.equal(ui.el.prompt.value, "New draft after closing history");
    assert.equal(ui.rendered.length, 0);
    assert.equal(ui.el["history-status"].textContent, "");
  }
});

test("History serializes pagination and preserves the displayed page after a failed navigation", async () => {
  const ui = await historyUi();
  ui.run("loadHistory()");
  await ui.resolve(0, historyPage(1));
  ui.click("history-next");
  await ui.resolve(1, historyPage(51));
  assert.equal(ui.el["history-page"].textContent, "51–100 of 120");

  ui.click("history-prev");
  ui.click("history-prev");
  assert.equal(ui.requests.length, 3);
  assert.equal(ui.requests[2].url, "/api/history?limit=50&offset=0");
  assert.equal(ui.el["history-next"].getAttribute("aria-disabled"), "true");
  ui.requests[2].reject(new Error("Temporary list failure"));
  await new Promise(setImmediate);
  assert.equal(ui.el["history-page"].textContent, "51–100 of 120");
  assert.equal(ui.el["history-prev"].getAttribute("aria-disabled"), "false");
  assert.equal(ui.el["history-status"].textContent, "Temporary list failure");

  ui.click("history-prev");
  assert.equal(ui.requests[3].url, "/api/history?limit=50&offset=0");
  await ui.resolve(3, historyPage(1));
  ui.click("history-prev");
  assert.equal(ui.requests.length, 4);
  assert.equal(ui.el["history-page"].textContent, "1–50 of 120");
});

test("Visible history rows still report delete errors and refresh after a failed page request", async () => {
  const ui = await historyUi();
  ui.run("loadHistory()");
  await ui.resolve(0, historyPage(1));
  ui.click("history-next");
  await ui.resolve(1, historyPage(51));
  ui.click("history-prev");
  ui.requests[2].reject(new Error("List failure"));
  await new Promise(setImmediate);

  const remove = ui.el["history-list"].children[0].children[1];
  const failedDeletion = remove.listeners.click();
  assert.equal(ui.requests[3].options.method, "DELETE");
  ui.requests[3].reject(new Error("Delete failure"));
  await failedDeletion;
  assert.equal(ui.el["history-status"].textContent, "Delete failure");

  const deletion = remove.listeners.click();
  assert.equal(ui.requests[4].url, "/api/history/51");
  await ui.resolve(4, { ok: true });
  assert.equal(ui.requests[5].url, "/api/history?limit=50&offset=50");
  await ui.resolve(5, historyPage(52, 50, 119));
  await deletion;
  assert.equal(ui.el["history-list"].children[0].children[0].children[0].textContent, "Question 52");
  assert.equal(ui.el["history-status"].textContent, "");
});

test("Overlapping history deletes each refresh the list, and a 404 delete refreshes it too", async () => {
  const ui = await historyUi();
  const db = new Set([1, 2, 3]);
  const page = () => ({ total: db.size, items: [...db].map((id) => ({ id, prompt: `Q${id}`, seat_count: 1, rounds: 1 })) });
  const visible = () => ui.el["history-list"].children.map((row) => row.children[0].children[0].textContent);
  ui.run("loadHistory()");
  await ui.resolve(0, page());
  const deletions = ui.el["history-list"].children.slice(0, 2).map((row) => row.children[1].listeners.click());
  assert.deepEqual(ui.requests.slice(1).map((request) => request.url), ["/api/history/1", "/api/history/2"]);
  // DELETE 1 commits and its reload is served before DELETE 2 commits.
  db.delete(1);
  await ui.resolve(1, { ok: true, id: 1 });
  assert.equal(ui.requests[3].url, "/api/history?limit=50&offset=0");
  const stale = page();
  db.delete(2);
  await ui.resolve(3, stale);
  assert.deepEqual(visible(), ["Q2", "Q3"]);
  await ui.resolve(2, { ok: true, id: 2 });
  assert.equal(ui.requests[4]?.url, "/api/history?limit=50&offset=0");
  await ui.resolve(4, page());
  await Promise.all(deletions);
  assert.deepEqual(visible(), ["Q3"]);
  assert.equal(ui.el["history-page"].textContent, "1–1 of 1");

  // A row that is already gone is removed by a refresh rather than left listed.
  ui.run("loadHistory()");
  await ui.resolve(5, { total: 2, items: [...page().items, { id: 2, prompt: "Q2", seat_count: 1, rounds: 1 }] });
  const missing = ui.el["history-list"].children[1].children[1].listeners.click();
  ui.requests[6].reject(Object.assign(new Error("Deliberation not found"), { status: 404 }));
  await new Promise(setImmediate);
  assert.equal(ui.requests[7]?.url, "/api/history?limit=50&offset=0");
  await ui.resolve(7, page());
  await missing;
  assert.deepEqual(visible(), ["Q3"]);
  assert.equal(ui.el["history-status"].textContent, "");
});

test("A delete that finishes after the user changed page reloads the new page without moving focus", async () => {
  const firstRow = (ui) => ui.el["history-list"].children[0].children[0].children[0].textContent;
  // The next page's list may be served before the delete commits, whether it
  // is still loading or already shown when the delete finishes.
  for (const nextPageShown of [false, true]) {
    const ui = await historyUi();
    ui.run("loadHistory()");
    await ui.resolve(0, historyPage(1));
    const deletion = ui.el["history-list"].children[0].children[1].listeners.click();
    ui.click("history-next");
    assert.equal(ui.requests[2].url, "/api/history?limit=50&offset=50");
    if (nextPageShown) await ui.resolve(2, historyPage(51));
    ui.focused.length = 0;
    await ui.resolve(1, { ok: true, id: 1 });
    assert.equal(ui.requests[3]?.url, "/api/history?limit=50&offset=50");
    if (!nextPageShown) {
      assert.equal(ui.requests[2].options.signal.aborted, true);
      await ui.resolve(2, historyPage(51));
    }
    await ui.resolve(3, historyPage(52, 50, 119));
    await deletion;
    assert.equal(ui.el["history-page"].textContent, "51–100 of 119");
    assert.equal(firstRow(ui), "Question 52");
    assert.deepEqual(ui.focused, []);
  }
});

test("A delete pending while History is closed and reopened still removes its row", async () => {
  const ui = await historyUi();
  const db = new Set([1, 2, 3]);
  const page = () => ({ total: db.size, items: [...db].map((id) => ({ id, prompt: `Q${id}`, seat_count: 1, rounds: 1 })) });
  const visible = () => ui.el["history-list"].children.map((row) => row.children[0].children[0].textContent);
  ui.run("loadHistory()");
  await ui.resolve(0, page());
  const deletion = ui.el["history-list"].children[1].children[1].listeners.click();
  assert.equal(ui.requests[1].url, "/api/history/2");
  ui.run('drawerClose(el["history-drawer"], false)');
  ui.run('drawerOpen(el["history-drawer"]); loadHistory()');
  // The reopened list is served before the delete commits.
  await ui.resolve(2, page());
  assert.deepEqual(visible(), ["Q1", "Q2", "Q3"]);
  db.delete(2);
  ui.focused.length = 0;
  await ui.resolve(1, { ok: true, id: 2 });
  assert.equal(ui.requests[3]?.url, "/api/history?limit=50&offset=0");
  await ui.resolve(3, page());
  await deletion;
  assert.deepEqual(visible(), ["Q1", "Q3"]);
  assert.equal(ui.el["history-page"].textContent, "1–2 of 2");
  assert.deepEqual(ui.focused, []);

  // With History left closed, a finished delete loads nothing.
  const closedDeletion = ui.el["history-list"].children[0].children[1].listeners.click();
  ui.run('drawerClose(el["history-drawer"], false)');
  await ui.resolve(4, { ok: true, id: 1 });
  await closedDeletion;
  assert.equal(ui.requests.length, 5);
});

test("Superseded history list failures cannot overwrite a newer page or its controls", async () => {
  const ui = await historyUi();
  const old = ui.run("loadHistory()");
  const latest = ui.run("loadHistory()");
  assert.equal(ui.requests[0].options.signal.aborted, true);
  ui.requests[1].resolve(historyPage(1));
  await latest;
  ui.requests[0].reject(new Error("Stale list failure"));
  await old;
  assert.equal(ui.el["history-status"].textContent, "");
  assert.equal(ui.el["history-page"].textContent, "1–50 of 120");
  assert.equal(ui.el["history-next"].getAttribute("aria-disabled"), "false");
});

test("Closing history invalidates list requests and pagination clamps negative offsets", async () => {
  const ui = await historyUi();
  const pending = ui.run("loadHistory(null, -50)");
  assert.equal(ui.requests[0].url, "/api/history?limit=50&offset=0");
  ui.run('drawerClose(el["history-drawer"])');
  assert.equal(ui.requests[0].options.signal.aborted, true);
  ui.requests[0].resolve(historyPage(1));
  await pending;
  assert.equal(ui.el["history-list"].children.length, 0);
});

test("History returns to an existing page when retained rows shrink during navigation", async () => {
  const ui = await historyUi();
  ui.run("loadHistory()");
  await ui.resolve(0, historyPage(1));
  ui.click("history-next");
  await ui.resolve(1, historyPage(51, 0, 50));
  assert.equal(ui.requests[2].url, "/api/history?limit=50&offset=0");
  assert.equal(ui.el["history-next"].getAttribute("aria-disabled"), "true");
  await ui.resolve(2, historyPage(1, 50, 50));
  assert.equal(ui.el["history-page"].textContent, "1–50 of 50");
  assert.equal(ui.el["history-prev"].getAttribute("aria-disabled"), "true");
  assert.equal(ui.el["history-next"].getAttribute("aria-disabled"), "true");
});

test("Truncation and fallback attribution remain explicit even on errors", () => {
  const warnings = replyNotices({ model: "fallback", truncated: true, error: "partial failure", raw: { requested_model: "original", warnings: ["CLI ignores effort"] } });
  assert.ok(warnings.some((text) => text.includes("Truncated")));
  assert.ok(warnings.some((text) => text.includes("Requested original; served fallback")));
  assert.ok(warnings.includes("CLI ignores effort"));
  const limits = [["max_tokens", /output limit/], ["model_context_window_exceeded", /context window/]];
  for (const [stop_reason, limit] of limits) assert.match(replyNotices({ truncated: true, raw: { stop_reason } })[0], limit);
});

// Render API/history payloads through the real renderResults().
async function resultsUi() {
  const source = await readFile(new URL("../app/static/js/app.js", import.meta.url), "utf8");
  function element() {
    return {
      attributes: {}, children: [], textContent: "", innerHTML: "", hidden: false, className: "",
      classList: { toggle() {} },
      setAttribute(name, value) { this.attributes[name] = value; },
      getAttribute(name) { return this.attributes[name]; },
      addEventListener() {},
      replaceChildren(...children) { this.children = children; },
      append(...children) { this.children.push(...children); },
      querySelectorAll() { return []; },
    };
  }
  const el = Object.fromEntries(["results", "result-question", "result-warnings", "usage-bar", "verdict-block", "verdict-meta", "verdict-body", "verdict-copy", "compare-toggle", "replies", "rounds", "use-question"].map((id) => [id, element()]));
  const state = { councilors: roleSeats, providers: pickerProviders };
  const context = createContext({ el, state, renderMarkdown, replyNotices, chairNotices, copyText() {}, document: { createElement: element, createDocumentFragment: element } });
  runInContext(source.slice(source.indexOf("function money("), source.indexOf('el["compare-toggle"].addEventListener')), context);
  const text = (node) => [node.textContent, ...node.children.map(text)].filter(Boolean).join("\n");
  return {
    el,
    render(data) {
      context.data = data;
      runInContext("renderResults(data)", context);
      return {
        warnings: el["result-warnings"].hidden ? "" : text(el["result-warnings"]),
        verdict: text(el["verdict-body"]),
        usage: el["usage-bar"].hidden ? null : el["usage-bar"].textContent,
      };
    },
  };
}

function reply(provider, model, fields = {}) {
  return { provider, model, content: "", latency_ms: 1, error: null, input_tokens: 0, output_tokens: 0, cost_usd: null, billing: "api", round_index: 0, truncated: false, raw: { requested_model: model }, ...fields };
}

function chairResult(verdict, attempts, fields = {}) {
  const replies = [reply("openai", "gpt-6-sol", { content: "openai answer" }), reply("google", "gemini-3.8-flash", { content: "google answer" })];
  return { prompt: "Q", replies, rounds: [replies], verdict, chair_fallback: false, chair_attempts: attempts, warnings: [], usage_totals: {}, ...fields };
}

test("A failed synthesis shows every chair attempt's error and no fallback claim", async () => {
  const ui = await resultsUi();
  // Only OpenAI connected: its configured chair model is unavailable and the
  // retry on its default model is rate limited.
  const own = reply("chair:openai", "gpt-6-astra", { error: "openai: model_not_found gpt-6-astra" });
  const failed = ui.render(chairResult(own, [own, reply("chair:openai", "gpt-6-sol", { error: "429 rate limited" })]));
  assert.equal(failed.warnings, "");
  assert.match(failed.verdict, /^openai: model_not_found gpt-6-astra$/m);
  assert.match(failed.verdict, /^Chair gpt-6-sol \(openai\) also failed: 429 rate limited$/m);
  assert.doesNotMatch(failed.verdict, /also failed: openai: model_not_found/);

  // History saved before the fix: a "Not connected" stub became the verdict
  // and the synthesis was marked as a fallback.
  const stub = (pid) => reply(`chair:${pid}`, `${pid}-default`, { error: "Not connected — add credentials in Connections." });
  const legacy = ui.render(chairResult(stub("grok"), [own, stub("anthropic"), stub("google"), stub("grok")], { chair_fallback: true }));
  assert.doesNotMatch(legacy.warnings, /chair was unavailable|councilor/);
  assert.match(legacy.verdict, /Chair gpt-6-astra \(openai\) also failed: openai: model_not_found gpt-6-astra/);

  // Records saved before chair attempts were kept still render.
  const older = ui.render(chairResult(own, undefined));
  assert.equal(older.verdict, "openai: model_not_found gpt-6-astra");
});

test("Fallback notice names the chair that wrote the verdict and whether it was seated", async () => {
  const ui = await resultsUi();
  const failure = reply("chair:openai", "gpt-6-astra", { error: "rate limited" });
  const unseated = reply("chair:anthropic", "claude-opus-5-5", { content: "## Consensus\nverdict" });
  const outside = ui.render(chairResult(unseated, [failure, unseated], { chair_fallback: true }));
  assert.match(outside.warnings, /chair was unavailable, so claude-opus-5-5 \(anthropic\), which is not on this council, wrote the verdict/);
  assert.match(outside.warnings, /Chair gpt-6-astra \(openai\) failed: rate limited/);
  assert.doesNotMatch(outside.warnings, /councilor|Another/);

  const seated = reply("chair:google", "gemini-3.8-flash", { content: "## Consensus\nverdict" });
  assert.match(ui.render(chairResult(seated, [failure, seated], { chair_fallback: true })).warnings, /so councilor gemini-3\.8-flash \(google\) wrote the verdict/);
  assert.equal(ui.render(chairResult(seated, [seated])).warnings, "");
  // Records saved before chair attempts were kept.
  assert.equal(chairNotices(chairResult(seated, undefined, { chair_fallback: true })).warnings.length, 1);
});

test("A fallback chair is a councilor only if its seat answered", async () => {
  const ui = await resultsUi();
  const failure = reply("chair:openai", "gpt-6-astra", { error: "openai 503" });
  const chair = reply("chair:anthropic", "claude-opus-5-5", { content: "## Consensus\nverdict" });
  const google = reply("google", "gemini-3.8-flash", { content: "google answer" });
  const notice = (seat) => ui.render(chairResult(chair, [failure, chair], { chair_fallback: true, replies: [seat, google] })).warnings;
  // The seat running the chair's model failed, so its answer is not in the
  // dossier the chair synthesized.
  for (const failed of [{ error: "429 rate limited" }, { content: "partial", error: "stream interrupted" }]) {
    const warnings = notice(reply("anthropic", "claude-opus-5-5", failed));
    assert.match(warnings, /so claude-opus-5-5 \(anthropic\), which is not on this council, wrote the verdict/);
    assert.doesNotMatch(warnings, /councilor/);
  }
  // A seat answered by Anthropic's refusal fallback reports the served model.
  const served = reply("anthropic", "claude-opus-4-8", { content: "answer", raw: { requested_model: "claude-opus-5-5" } });
  assert.match(notice(served), /so councilor claude-opus-5-5 \(anthropic\) wrote the verdict/);
  // So does a chair answered by the fallback, for a seat on the same model.
  const fallbackChair = reply("chair:anthropic", "claude-opus-4-8", { content: "## Consensus\nverdict", raw: { requested_model: "claude-opus-5-5" } });
  const seat = reply("anthropic", "claude-opus-5-5", { content: "answer" });
  assert.match(ui.render(chairResult(fallbackChair, [failure, fallbackChair], { chair_fallback: true, replies: [seat, google] })).warnings,
    /so councilor claude-opus-4-8 \(anthropic\) wrote the verdict/);
});

test("The usage bar counts API seats only and never shows subscription seats as zero tokens", async () => {
  const ui = await resultsUi();
  // Shapes produced by council._usage_totals; CLI replies carry no token counts.
  const usage = (totals) => ui.render(chairResult(undefined, [], { usage_totals: totals })).usage;
  const subscriptionOnly = usage({ input_tokens: 0, output_tokens: 0, cost_usd: null, has_subscription: true, has_unpriced: false });
  assert.equal(subscriptionOnly, "Subscription seats use plan allowance; their tokens are not reported");
  assert.doesNotMatch(subscriptionOnly, /\bin\b.*\bout\b/);
  assert.equal(usage({ input_tokens: 120, output_tokens: 80, cost_usd: 0.0123, has_subscription: true, has_unpriced: false }),
    "120 in · 80 out · est. $0.0123 · API seats only; subscription seats use plan allowance");
  assert.equal(usage({ input_tokens: 120, output_tokens: 80, cost_usd: 0.0123, has_subscription: false, has_unpriced: false }), "120 in · 80 out · est. $0.0123");
  // An API seat that timed out with unknown usage keeps the unpriced flag visible.
  assert.equal(usage({ input_tokens: 0, output_tokens: 0, cost_usd: null, has_subscription: true, has_unpriced: true }),
    "Subscription seats use plan allowance; their tokens are not reported · some usage unpriced");
  assert.equal(usage({ input_tokens: 0, output_tokens: 0, cost_usd: null, has_subscription: false, has_unpriced: true }), "0 in · 0 out · some usage unpriced");
  assert.equal(usage(undefined), null);
});

test("The verdict labels known models and retains exact IDs for snapshots and historical replies", async () => {
  const ui = await resultsUi();
  for (const [name, expected] of [["gpt-6.1-sol", "GPT-6.1 Sol"], ["gpt-6.1-sol-2026-10-01", "gpt-6.1-sol-2026-10-01"]]) {
    const verdict = reply("chair:openai", name, { content: "yes", latency_ms: 1234 });
    ui.render(chairResult(verdict, [verdict]));
    assert.equal(ui.el["verdict-meta"].textContent, `${expected} · OpenAI · 1.2s`);
    assert.equal(ui.el["verdict-meta"].title, name);
  }
});

test("Reply cards show a councilor's role as text, and runs saved without roles render as before", async () => {
  const ui = await resultsUi();
  const attack = "<img src=x onerror=alert(1)>";
  const first = [reply("openai", "gpt-6.1-sol", { content: "yes", role: attack }), reply("google", "gemini-3.8-flash", { content: "no" })];
  const second = first.map((item) => ({ ...item, round_index: 1 }));
  ui.render({ prompt: "Q", replies: second, rounds: [first, second], warnings: [] });
  const tree = (node) => [node, ...node.children.flatMap(tree)];
  // Latest replies, then each round of the debate record.
  const cards = [...ui.el.replies.children, ...ui.el.rounds.children.slice(1).flatMap((round) => round.children[1].children)];
  assert.equal(cards.length, 6);
  for (const [index, card] of cards.entries()) {
    const title = card.children[0].children[0];
    if (index % 2) {
      assert.deepEqual(title.children.map((node) => node.className), ["", "meta"]);
      continue;
    }
    const [heading, role, meta] = title.children;
    assert.equal(heading.textContent, "GPT-6.1 Sol");
    assert.equal(heading.title, "gpt-6.1-sol");
    assert.equal(role.className, "reply-role");
    assert.equal(role.textContent, `Role: ${attack}`);
    assert.equal(role.innerHTML, "");
    assert.match(meta.textContent, /^OpenAI · 1ms/);
  }
  // Only the Markdown answers are markup, and the role is not among them.
  assert.ok(cards.flatMap(tree).every((node) => !node.innerHTML.includes("<img")));
  // History saved before roles existed, and roles that are not text, show none.
  for (const fields of [{}, { role: null }, { role: "" }, { role: 7 }, { role: { text: attack } }]) {
    ui.render({ prompt: "Q", replies: [reply("openai", "gpt-6.1-sol", { content: "yes", ...fields })], rounds: [[]], warnings: [] });
    assert.ok(tree(ui.el.replies).every((node) => node.className !== "reply-role" && !node.textContent.startsWith("Role:")), JSON.stringify(fields));
  }
});

test("Each chair attempt has its own progress row", async () => {
  const source = await readFile(new URL("../app/static/js/app.js", import.meta.url), "utf8");
  assert.match(source, /const key = progressKey\(event\);/);
  const keys = [0, 1].flatMap((attempt) => ["chair_start", "chair_complete"].map((type) => progressKey({ type, provider: "openai", model: "m", attempt })));
  assert.deepEqual([...new Set(keys)], ["chair:0", "chair:1"]);
  assert.equal(progressKey({ type: "seat_start", round_index: 1, provider: "openai", model: "m" }), "1:openai:m");
});

// Run the real Convene handler against a scripted event stream that ends with
// `failure`, or with a result when there is none.
async function conveneUi(seats, roles, events, failure = null, { focus, connected = true, drawer = false, providers = [{ id: "openai" }], refused = false, load = () => {}, during = () => {}, result = { id: 1, replies: [] } } = {}) {
  const source = await readFile(new URL("../app/static/js/app.js", import.meta.url), "utf8");
  const doc = { createElement: element, activeElement: null, body: {} };
  function element() {
    return {
      attributes: {}, listeners: {}, children: [], textContent: "", hidden: true, value: "", checked: false,
      setAttribute(name, value) { this.attributes[name] = value; },
      removeAttribute(name) { delete this.attributes[name]; },
      addEventListener(name, callback) { this.listeners[name] = callback; },
      replaceChildren(...children) { this.children = children; },
      append(...children) { this.children.push(...children); },
      focus(options) { doc.activeElement = this; doc.focusOptions = options; },
      scrollIntoView() { doc.scrolledTo = this; },
      top: 0, getBoundingClientRect() { return { top: this.top, bottom: this.top + 40 }; },
      contains(node) { return node === this || this.children.includes(node); },
    };
  }
  const el = Object.fromEntries([
    "history-drawer", "cancel-run", "deliberate-btn", "prompt", "progress", "progress-seats", "elapsed", "synthesize", "effort",
    "debate", "status", "results", "councilor-picks", "connections-drawer", "open-connections", "auth-required", "view-run",
  ].map((id) => [id, element()]));
  el["auth-required"].hidden = !refused;
  // Scrolled to the top of an 800px window: Convene in view, results below it.
  el["deliberate-btn"].top = 300;
  el.results.top = 1100;
  const rendered = [];
  const state = { chair_provider: "openai", chair_model: "", roles, providers, settledPrompt: "", resultViews: 0 };
  const historyState = { openId: null };
  const option = connected ? element() : null;
  el["councilor-picks"].querySelector = (selector) => selector === ".chip:not(:disabled)" ? option : null;
  doc.activeElement = el[focus] ?? null;
  el.prompt.value = "Should we ship?";
  el.effort.value = "high";
  const bodies = [];
  let run = { during, failure, result };
  const context = createContext({
    el, state, historyState, AbortController,
    loadProviders: async () => load({ el, state, seats }),
    activeDrawer: drawer ? el["connections-drawer"] : null,
    setInterval: () => 0, clearInterval() {},
    document: doc,
    window: { matchMedia: () => ({ matches: true }), innerHeight: 800 },
    setStatus: (message) => { el.status.textContent = message; },
    selectedCouncilors: () => seats, councilorRequest, progressKey,
    drawerOpen: (next) => { context.activeDrawer = next; },
    renderResults: (data) => { rendered.push(data); el.results.hidden = false; },
    jsonOptions: (body) => ({ method: "POST", body: JSON.stringify(body) }),
    apiFetch: async (_url, options) => { bodies.push(JSON.parse(options.body)); return {}; },
    readEvents: async (_response, onEvent) => {
      for (const event of events) onEvent(event);
      run.during({ el, state, historyState, doc, context });
      if (run.failure) throw new Error(run.failure);
      onEvent({ type: "result", data: run.result });
    },
  });
  runInContext(source.slice(source.indexOf("let activeRun ="), source.indexOf("// `generation` changes with")), context);
  runInContext(source.slice(source.indexOf('el["cancel-run"].addEventListener('), source.indexOf('el.prompt.addEventListener("keydown"')), context);
  await el["deliberate-btn"].listeners.click();
  return {
    again: async (next) => {
      run = { during() {}, failure: null, result: { id: 1, replies: [] }, ...next };
      await el["deliberate-btn"].listeners.click();
    },
    unseen: () => runInContext("unseenRun", context),
    bodies, rows: el["progress-seats"].children.map((row) => row.textContent), status: el.status.textContent,
    doc, el, option, rendered, state, activeDrawer: context.activeDrawer,
  };
}

test("Convene directs an empty selection to an available model or to connection setup", async () => {
  const ready = await conveneUi([], {}, []);
  assert.equal(ready.bodies.length, 0);
  assert.equal(ready.doc.activeElement, ready.option);
  assert.equal(ready.activeDrawer, null);
  const setup = await conveneUi([], {}, [], null, { connected: false });
  assert.equal(setup.bodies.length, 0);
  assert.equal(setup.activeDrawer, setup.el["connections-drawer"]);
});

test("Convene without a launch token points at the launch-link banner", async () => {
  const ui = await conveneUi([], {}, [], null, { connected: false, providers: [], refused: true });
  assert.equal(ui.activeDrawer, null);
  assert.equal(ui.doc.activeElement, ui.el["auth-required"]);
  // The councilors never loaded, and asking again is what gets refused.
  const late = await conveneUi([], {}, [], null, { connected: false, providers: [], load({ el }) {
    el["auth-required"].hidden = false;
    throw new Error("Open the launch link");
  } });
  assert.equal(late.activeDrawer, null);
  assert.equal(late.doc.activeElement, late.el["auth-required"]);
});

test("Convene loads councilors that never loaded, and says why when it cannot", async () => {
  const down = await conveneUi([], {}, [], null, { connected: false, providers: [], load() { throw new Error("Network error — is the Council server still running?"); } });
  assert.equal(down.activeDrawer, null);
  assert.match(down.status, /still running/);
  // Nothing is sent to models the user has not seen selected.
  const seats = [];
  const back = await conveneUi(seats, {}, [], null, { providers: [], load({ state }) {
    state.providers = [{ id: "openai" }];
    seats.push({ provider: "openai", model: "gpt-6.2-sol" });
  } });
  assert.deepEqual(back.bodies, []);
  assert.match(back.status, /Press Convene/);
  const empty = await conveneUi([], {}, [], null, { connected: false, providers: [], load({ state }) { state.providers = [{ id: "openai" }]; } });
  assert.equal(empty.activeDrawer, empty.el["connections-drawer"]);
});

test("A finished run waits behind a button while a past deliberation is being read", async () => {
  const seats = [{ provider: "openai", model: "gpt-6.2-sol" }];
  const opened = ({ state, doc, el }) => { state.resultViews++; doc.activeElement = el.results; };
  const opening = ({ historyState }) => { historyState.openId = 7; };
  // An earlier result can also have been on the page before Convene was pressed:
  // the user clicks into its text, or only scrolls down to it.
  const reading = ({ doc, el }) => { const text = {}; el.results.hidden = false; el.results.append(text); doc.activeElement = text; };
  const scroll = (convene, results) => ({ el }) => { el.results.hidden = false; el["deliberate-btn"].top = convene; el.results.top = results; };
  for (const during of [opened, opening, reading, scroll(-500, 300)]) {
    const ui = await conveneUi(seats, {}, [], null, { focus: "deliberate-btn", during });
    assert.deepEqual(ui.rendered, []);
    assert.equal(ui.doc.scrolledTo, undefined);
    assert.match(ui.status, /^Your run finished: 0 councilors responded · 0s$/);
    assert.equal(ui.el["view-run"].hidden, false);
    assert.equal(ui.el["deliberate-btn"].attributes["aria-disabled"], undefined);
    // Focus may stay on Convene, but the page must not jump up to it.
    if (ui.doc.activeElement === ui.el["deliberate-btn"]) assert.equal(ui.doc.focusOptions.preventScroll, true);
    ui.el["view-run"].listeners.click();
    assert.deepEqual(ui.rendered, [{ id: 1, replies: [] }]);
    assert.equal(ui.el["view-run"].hidden, true);
    assert.equal(ui.doc.activeElement, ui.el.results);
  }
  const usual = await conveneUi(seats, {}, [], null, { focus: "deliberate-btn" });
  assert.equal(usual.rendered.length, 1);
  assert.equal(usual.el["view-run"].hidden, true);
  assert.equal(usual.state.settledPrompt, "Should we ship?");
  // At the end of the page, hiding the progress list moves Convene back into view.
  const clamped = await conveneUi(seats, {}, [], null, { focus: "deliberate-btn", during({ el }) {
    scroll(-200, 300)({ el });
    el["deliberate-btn"].getBoundingClientRect = () => ({ bottom: el.progress.hidden ? 40 : -200 });
  } });
  assert.deepEqual(clamped.rendered, []);
  assert.equal(clamped.el["view-run"].hidden, false);
  // On a tall window both are in view; just below the editor, neither is read.
  // Before the first result there is nothing to read, wherever the page is.
  const first = ({ el }) => { el["deliberate-btn"].top = -500; el.results.top = 0; };
  for (const during of [scroll(300, 350), scroll(-100, 700), first]) {
    const ui = await conveneUi(seats, {}, [], null, { focus: "deliberate-btn", during });
    assert.equal(ui.rendered.length, 1);
  }
  // Focus left in an earlier result when Convene was pressed is not reading.
  const pressed = await conveneUi(seats, {}, [], null, { focus: "results" });
  assert.equal(pressed.rendered.length, 1);
  assert.equal(pressed.doc.activeElement, pressed.el.results);
  assert.equal(pressed.doc.scrolledTo, pressed.el.results);
  // Drawn behind the History drawer, it is remembered until the drawer closes.
  const behind = await conveneUi(seats, {}, [], null, { during: ({ context, el }) => { context.activeDrawer = el["history-drawer"]; } });
  assert.equal(behind.rendered.length, 1);
  assert.equal(behind.unseen().result.id, 1);
  assert.equal(behind.unseen().summary, behind.status);
  assert.equal(usual.unseen(), null);
  // A question whose run failed is still the user's to send again.
  const failed = await conveneUi(seats, {}, [], "Provider error");
  assert.equal(failed.state.settledPrompt, "");
});

test("A run that was not saved stays reachable until it is viewed, and its question stays the user's", async () => {
  const seats = [{ provider: "openai", model: "gpt-6.2-sol" }];
  const during = ({ state }) => { state.resultViews++; };
  const lost = (name) => ({ name, replies: [], persist_error: "disk full" });
  const ui = await conveneUi(seats, {}, [], null, { focus: "deliberate-btn", during, result: lost("A") });
  assert.match(ui.status, /^Your run finished: .*It was not saved to history\.$/);
  // Its question is in neither History nor, once replaced, the editor.
  assert.equal(ui.state.settledPrompt, "");
  const view = ui.el["view-run"];
  // Another run, cancelled or finished, does not take it away.
  await ui.again({ failure: "Provider error" });
  assert.equal(view.hidden, false);
  await ui.again({ during, result: lost("B") });
  view.listeners.click();
  assert.equal(view.hidden, false);
  view.listeners.click();
  assert.equal(view.hidden, true);
  assert.deepEqual(ui.rendered.map((data) => data.name), ["B", "A"]);
  // A saved one can be opened from History, so the next run drops it.
  const saved = await conveneUi(seats, {}, [], null, { focus: "deliberate-btn", during });
  assert.equal(saved.el["view-run"].hidden, false);
  await saved.again({ failure: "Provider error" });
  assert.equal(saved.el["view-run"].hidden, true);
});

test("A result that was not saved is never drawn over before the user has seen it", async () => {
  const seats = [{ provider: "openai", model: "gpt-6.2-sol" }];
  const opened = ({ state }) => { state.resultViews++; };
  const editing = ({ el, doc }) => { doc.activeElement = el.prompt; };
  const lost = (name) => ({ name, replies: [], persist_error: "disk full" });
  const names = (ui) => ui.rendered.map((data) => data.name);
  const ui = await conveneUi(seats, {}, [], null, { focus: "deliberate-btn", during: opened, result: lost("A") });
  const view = ui.el["view-run"];
  // B is drawn below the editor the user is typing in, and says it is unsaved.
  await ui.again({ during: editing, result: lost("B") });
  assert.match(ui.el.status.textContent, /^0 councilors responded .*It was not saved to history\.$/);
  view.listeners.click();
  assert.deepEqual(names(ui), ["B", "A"]);
  assert.equal(view.hidden, false);
  view.listeners.click();
  assert.deepEqual(names(ui), ["B", "A", "B"]);
  assert.equal(view.hidden, true);
  // The next run's result does not replace one either.
  await ui.again({ during: editing, result: lost("C") });
  await ui.again({ during: editing, result: lost("D") });
  assert.equal(view.hidden, false);
  view.listeners.click();
  assert.equal(names(ui).at(-1), "C");
  // One that was brought into view, or that History has, is not offered again.
  const seen = await conveneUi(seats, {}, [], null, { focus: "deliberate-btn", result: lost("A") });
  assert.equal(seen.unseen(), null);
  const saved = await conveneUi(seats, {}, [], null, { focus: "prompt" });
  assert.equal(saved.unseen(), null);
});

test("A waiting result viewed during another run stays on the page when that run finishes", async () => {
  const seats = [{ provider: "openai", model: "gpt-6.2-sol" }];
  const lost = { name: "A", replies: [], persist_error: "disk full" };
  const ui = await conveneUi(seats, {}, [], null, { focus: "deliberate-btn", during: ({ state }) => { state.resultViews++; }, result: lost });
  await ui.again({ during({ el, doc }) {
    el["view-run"].listeners.click();
    // The status still belongs to the run in progress.
    assert.equal(el.status.textContent, "Convening council…");
    doc.activeElement = el.prompt;
  } });
  assert.deepEqual(ui.rendered.map((data) => data.name), ["A"]);
  assert.equal(ui.el["view-run"].hidden, false);
});

test("Viewing a waiting result brings back the status of the run in progress", async () => {
  const seats = [{ provider: "openai", model: "gpt-6.2-sol" }];
  const lost = { name: "A", replies: [], persist_error: "disk full" };
  const viewed = async (act, events) => {
    const ui = await conveneUi(seats, {}, events, null, { focus: "deliberate-btn", during: ({ state }) => { state.resultViews++; }, result: lost });
    let status;
    await ui.again({ during({ el }) {
      act(el);
      // Opening a past deliberation during the run replaced its status.
      el.status.textContent = "Loaded deliberation from history";
      el["view-run"].listeners.click();
      status = el.status.textContent;
    } });
    return status;
  };
  assert.equal(await viewed(() => {}, []), "Convening council…");
  assert.equal(await viewed(() => {}, [{ type: "chair_start", model: "gpt-6.3-astra" }]), "Council responses received. Chair is synthesizing…");
  assert.equal(await viewed((el) => el["cancel-run"].listeners.click(), []), "Cancelling council calls…");
});

test("A failed run does not scroll away from an earlier result being read", async () => {
  const seats = [{ provider: "openai", model: "gpt-6.2-sol" }];
  const failed = (focus, convene, results) => conveneUi(seats, {}, [], "Provider error", { during({ el, doc }) {
    el.results.hidden = false;
    el["deliberate-btn"].top = convene;
    el.results.top = results;
    doc.activeElement = focus === "body" ? doc.body : el[focus];
  } });
  // Safari leaves focus on the page when Convene is clicked.
  const page = await failed("body", -500, 300);
  assert.equal(page.doc.activeElement, page.doc.body);
  assert.equal(page.status, "Provider error");
  const button = await failed("cancel-run", -500, 300);
  assert.equal(button.doc.activeElement, button.el["deliberate-btn"]);
  assert.equal(button.doc.focusOptions.preventScroll, true);
  // Otherwise focus returns to Convene, in view, next to the error.
  const usual = await failed("body", 300, 1100);
  assert.equal(usual.doc.activeElement, usual.el["deliberate-btn"]);
  assert.equal(usual.doc.focusOptions.preventScroll, false);
});

test("Completion brings results into view unless the user is editing or a drawer is open", async () => {
  const seats = [{ provider: "openai", model: "gpt-6.1-sol" }];
  const done = await conveneUi(seats, {}, [], null, { focus: "deliberate-btn" });
  assert.equal(done.el.progress.hidden, true);
  assert.equal(done.doc.activeElement, done.el.results);
  assert.equal(done.doc.scrolledTo, done.el.results);
  const editing = await conveneUi(seats, {}, [], null, { focus: "prompt" });
  assert.equal(editing.el.results.hidden, false);
  assert.equal(editing.doc.activeElement, editing.el.prompt);
  assert.equal(editing.doc.scrolledTo, undefined);
  const open = await conveneUi(seats, {}, [], null, { focus: "deliberate-btn", drawer: true });
  assert.equal(open.el.results.hidden, false);
  assert.equal(open.doc.scrolledTo, undefined);
});

test("Convene sends each seat's role, and progress rows name it", async () => {
  const seats = [{ provider: "openai", model: "gpt-6.1-sol" }, { provider: "google", model: "gemini-3.8-flash" }];
  const roles = { "openai:gpt-6.1-sol": " Devil's\tadvocate ", "google:gemini-3.8-flash": "  " };
  const seat = (type, provider, model, fields = {}) => ({ type, round_index: 0, provider, model, ...fields });
  const done = await conveneUi(seats, roles, [
    seat("seat_start", "openai", "gpt-6.1-sol", { role: "Devil's advocate" }),
    seat("seat_start", "google", "gemini-3.8-flash", { role: null }),
    seat("seat_complete", "openai", "gpt-6.1-sol", { role: "Devil's advocate", reply: {} }),
    seat("seat_complete", "google", "gemini-3.8-flash", { role: null, reply: { error: "429" } }),
    { type: "chair_start", provider: "openai", model: "gpt-6-astra", attempt: 0, role: "ignored" },
  ]);
  assert.deepEqual(done.bodies[0].councilors, [{ provider: "openai", model: "gpt-6.1-sol", role: "Devil's advocate" }, { provider: "google", model: "gemini-3.8-flash" }]);
  assert.deepEqual(done.rows, ["Round 1 · gpt-6.1-sol · Devil's advocate · complete", "Round 1 · gemini-3.8-flash · failed", "Chair · gpt-6-astra · working…"]);
  // An interrupted run marks the rows still working, whatever their role says.
  const cut = await conveneUi(seats, roles, [
    seat("seat_start", "openai", "gpt-6.1-sol", { role: "Always working…" }),
    seat("seat_start", "google", "gemini-3.8-flash"),
  ], "Connection ended before the council finished.");
  assert.deepEqual(cut.rows, ["Round 1 · gpt-6.1-sol · Always working… · interrupted", "Round 1 · gemini-3.8-flash · interrupted"]);
  assert.equal(cut.status, "Connection ended before the council finished.");
});

function streamResponse(chunks, onCancel = () => {}) {
  const encoder = new TextEncoder();
  return new Response(new ReadableStream({
    start(controller) { for (const chunk of chunks) controller.enqueue(encoder.encode(chunk)); controller.close(); },
    cancel: onCancel,
  }), { headers: { "content-type": "application/x-ndjson" } });
}

test("NDJSON events survive arbitrary chunk boundaries and a final line without newline", async () => {
  const events = [];
  await readEvents(streamResponse(['{"type":"seat_st', 'art","model":"x"}\n{"type":"result","data":{"prompt":"hi"}}']), (event) => events.push(event));
  assert.equal(events[0].type, "seat_start");
  assert.equal(events[1].data.prompt, "hi");
});

test("A result completes the run before a later stream failure, even if history was unavailable", async () => {
  const result = { type: "result", data: { prompt: "done", persist_error: "disk full" } };
  const events = [];
  let reads = 0;
  let cancelled = false;
  const stream = new ReadableStream({
    pull(controller) {
      if (reads++) throw new Error("connection lost after result");
      controller.enqueue(new TextEncoder().encode(JSON.stringify(result) + "\n"));
    },
    cancel() {
      cancelled = true;
      // The terminal result must not wait for transport cleanup.
      return new Promise(() => {});
    },
  }, { highWaterMark: 0 });
  await readEvents(new Response(stream, { headers: { "content-type": "application/x-ndjson" } }), (event) => events.push(event));
  assert.deepEqual(events, [result]);
  assert.equal(reads, 1);
  assert.equal(cancelled, true);
  assert.equal(stream.locked, false);
});

test("Interrupted or failed event streams cannot be shown as a successful result", async () => {
  await assert.rejects(readEvents(streamResponse(['{"type":"seat_complete"}\n']), () => {}), /before the council finished/);
  await assert.rejects(readEvents(streamResponse(['{"type":"error","error":"provider unavailable"}\n']), (event) => { if (event.type === "error") throw new Error(event.error); }), /provider unavailable/);
});

test("A connection lost during a run shows the app's own message, not the browser's", async () => {
  const interrupted = { message: "Connection ended before the council finished. The run may not have been saved." };
  const failing = (error, first = '{"type":"seat_complete"}\n') => {
    let reads = 0;
    return new Response(new ReadableStream({
      pull(controller) {
        if (reads++) throw error;
        controller.enqueue(new TextEncoder().encode(first));
      },
    }, { highWaterMark: 0 }), { headers: { "content-type": "application/x-ndjson" } });
  };
  for (const message of ["network error", "Load failed", "Error in input stream"]) {
    await assert.rejects(readEvents(failing(new TypeError(message)), () => {}), interrupted, message);
  }
  // The connection can also close partway through an event.
  await assert.rejects(readEvents(streamResponse(['{"type":"seat_complete"}\n{"type":"res']), () => {}), interrupted);
  // Cancelling keeps its own error, which the page reports as a cancellation.
  const abort = new DOMException("The operation was aborted.", "AbortError");
  await assert.rejects(readEvents(failing(abort), () => {}), (error) => error === abort);
});

test("Accessibility, reduced motion and native hidden state have explicit UI hooks", async () => {
  const html = await readFile(new URL("../app/templates/index.html", import.meta.url), "utf8");
  const css = await readFile(new URL("../app/static/css/app.css", import.meta.url), "utf8");
  assert.match(html, /id="prompt"\s+aria-labelledby="prompt-label"/);
  assert.match(html, /id="expand-prompt"[^>]*aria-expanded="false"[^>]*aria-controls="prompt"/);
  assert.match(html, /id="synthesize"[^>]*aria-describedby="chair-name"/);
  assert.match(html, /id="selection-count" aria-live="polite"/);
  assert.match(html, /id="councilor-picks"[^>]*aria-describedby="selection-help"/);
  assert.match(html, /id="key-dialog" aria-labelledby="key-dialog-title"/);
  assert.equal((html.match(/role="dialog" aria-modal="true"/g) || []).length, 2);
  assert.match(css, /\[hidden\]\s*\{ display: none !important;/);
  assert.match(css, /prefers-reduced-motion: reduce/);
  assert.match(css, /outline: 3px solid #f8fafc/);
});

test("The roles panel sits in the compose form with suggestions and stacks at phone width", async () => {
  const html = await readFile(new URL("../app/templates/index.html", import.meta.url), "utf8");
  const css = await readFile(new URL("../app/static/css/app.css", import.meta.url), "utf8");
  const app = await readFile(new URL("../app/static/js/app.js", import.meta.url), "utf8");
  const compose = html.slice(html.indexOf('<section class="compose"'), html.indexOf("</section>"));
  const at = (text) => { const index = compose.indexOf(text); assert.ok(index >= 0, text); return index; };
  const [prompt, actions, roles, picks] = ['id="prompt"', 'class="compose-actions"', 'id="roles-panel"', 'id="councilor-picks"'].map(at);
  assert.ok(prompt < actions && actions < roles && roles < picks);
  assert.match(compose, /<details id="roles-panel" class="roles-panel" hidden>\s*<summary id="roles-summary">Councilor roles <span id="roles-count" class="roles-count"><\/span><\/summary>/);
  const suggestions = [...(/<datalist id="role-suggestions">([\s\S]*?)<\/datalist>/.exec(compose)?.[1] ?? "").matchAll(/<option value="([^"]+)"><\/option>/g)].map((match) => match[1]);
  assert.ok(suggestions.length >= 8 && suggestions.length <= 10, String(suggestions));
  assert.ok(suggestions.includes("Devil's advocate"));
  for (const suggestion of suggestions) assert.equal(normalizeRole(suggestion), suggestion);
  assert.doesNotMatch(html, /\sstyle=/);
  assert.match(css, /@media \(max-width: 640px\) \{[^@]*\.role-row \{\s*grid-template-columns: minmax\(0, 1fr\);/);
  // A role is user text up to 300 characters without spaces: wherever it is
  // shown, it wraps rather than widening the page.
  for (const selector of [".role-row label", ".reply-role", "#progress-seats li"]) {
    const rule = [...css.matchAll(/([^{}]+)\{([^}]*)\}/g)].find(([, selectors, body]) =>
      selectors.split(",").map((part) => part.trim()).includes(selector) && /overflow-wrap:\s*anywhere/.test(body));
    assert.ok(rule, selector);
  }
  // The stylesheet, module entry point and both imports share a cache version.
  const versions = [...`${html}\n${app}`.matchAll(/\?v=(\d+)/g)].map((match) => match[1]);
  assert.equal(versions.length, 4);
  assert.deepEqual([...new Set(versions)], ["2026122401"]);
});

test("History rows draw focus outlines inside their clipped buttons and mark delete distinctly", async () => {
  const css = (await readFile(new URL("../app/static/css/app.css", import.meta.url), "utf8")).replace(/\/\*[\s\S]*?\*\//g, "");
  // Declarations of every rule whose selector list contains `selector`, in source order.
  const rule = (selector) => {
    const declarations = {};
    for (const [, selectors, body] of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
      if (!selectors.split(",").map((item) => item.trim().replace(/\s+/g, " ")).includes(selector)) continue;
      for (const declaration of body.split(";")) {
        const colon = declaration.indexOf(":");
        if (colon > 0) declarations[declaration.slice(0, colon).trim()] = declaration.slice(colon + 1).trim();
      }
    }
    return declarations;
  };
  const width = parseFloat(rule("button:focus-visible").outline);
  assert.ok(width > 0);
  // The row clips its buttons, so an outline outside them shows only as the
  // same thin bar in the gap between "open" and "delete".
  assert.equal(rule(".history-item").overflow, "hidden");
  assert.ok(parseFloat(rule(".history-item > button:focus-visible")["outline-offset"]) <= -width);
  const remove = rule(".history-item > .ghost-btn.tiny:focus-visible");
  assert.equal(remove.color, "var(--danger)");
  assert.ok(remove.background);
});
