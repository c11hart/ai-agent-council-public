// Shared pure helpers make storage, server failures, and streamed responses
// testable without a live provider or browser account.
export function storageGet(key) {
  try { return globalThis.localStorage.getItem(key); } catch { return null; }
}

export function storageSet(key, value) {
  try { globalThis.localStorage.setItem(key, value); } catch { /* Storage is optional. */ }
}

// An unsent question, kept in this tab only while it is away at Google.
const DRAFT_KEY = "council.draft";
export function saveDraft(text) {
  try { globalThis.sessionStorage.setItem(DRAFT_KEY, text); } catch { /* Storage is optional. */ }
}

export function takeDraft() {
  try {
    const text = globalThis.sessionStorage.getItem(DRAFT_KEY);
    globalThis.sessionStorage.removeItem(DRAFT_KEY);
    return text;
  } catch { return null; }
}

// The sign-in callback redirects here with one of these codes. Anyone can
// write that address, so the page shows only its own text.
const GOOGLE_ERRORS = {
  cancelled: "Google sign-in was cancelled. Nothing was changed.",
  expired: "That Google sign-in expired or was already used. Start Google sign-in again.",
  changed: "The Google connection changed during sign-in. Start Google sign-in again.",
  rejected: "Google refused the sign-in. Check GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET and GOOGLE_REDIRECT_URI in .env. The terminal where the council is running shows the reason.",
  unreachable: "The council could not reach Google. Check your internet connection, then start Google sign-in again.",
  unsaved: "Google sign-in worked, but the connection could not be saved. The terminal where the council is running shows the reason.",
  failed: "Google sign-in did not finish. Start it again.",
};
// What to tell the user after Google sends the browser back, or null if it
// did not. A claimed success is checked against the loaded connections.
export function signInResult(params, providers) {
  if (params.has("google_error")) {
    const code = params.get("google_error");
    return Object.hasOwn(GOOGLE_ERRORS, code) ? GOOGLE_ERRORS[code] : GOOGLE_ERRORS.failed;
  }
  if (params.get("connected") !== "google") return null;
  const google = providers.find((provider) => provider.id === "google");
  return google?.connected && google.mode === "oauth" ? "google connected via OAuth"
    : "Google is not connected through sign-in. To connect it, start Google sign-in again.";
}

export function errorMessage(data, fallback = "Request failed") {
  const detail = data?.detail ?? data?.error ?? data;
  if (typeof detail === "string" && detail.trim()) return detail;
  if (Array.isArray(detail)) {
    return detail.map((item) => {
      if (typeof item === "string") return item;
      const location = Array.isArray(item?.loc) ? item.loc.filter((x) => x !== "body").join(".") : "";
      return typeof item?.msg === "string" ? `${location ? `${location}: ` : ""}${item.msg}` : fallback;
    }).join("; ") || fallback;
  }
  if (typeof detail?.message === "string") return detail.message;
  return fallback;
}

export async function responseJson(response) {
  const text = await response.text();
  let data;
  try { data = JSON.parse(text); } catch {
    throw new Error(`Server returned an unreadable response (HTTP ${response.status}).`);
  }
  if (!response.ok) {
    throw Object.assign(new Error(errorMessage(data, `Request failed (HTTP ${response.status}).`)), { status: response.status });
  }
  return data;
}

// The launch link carries its token in the URL fragment, which browsers never
// send to the server: returns the token and drops it from the address bar.
export function takeLaunchToken(win = globalThis) {
  const token = new URLSearchParams(win.location.hash.slice(1)).get("token");
  if (token === null) return null;
  win.history.replaceState(win.history.state, "", win.location.pathname + win.location.search);
  return token || null;
}

// The token never leaves the page. While the council is stopped, another
// account can listen on its port, and an open tab's next request would reach
// it. So each request first asks for a single-use challenge, which only a
// server that knows the token can answer; the page then signs that one request
// with an HMAC of the token. Without a valid answer nothing more is sent.
const LAUNCH_REQUIRED = "Open the launch link printed in the terminal where the council is running.";
export const SERVER_UNPROVEN = `The server at this address does not hold this browser's launch token, so nothing was sent to it. ${LAUNCH_REQUIRED}`;
// `localhost` reaches two addresses, and only `python -m app.main` holds both.
// Under another launcher the council refuses it, and prints no link either.
const LOCALHOST_HINT = " If you started the council with uvicorn, open it at 127.0.0.1 instead of localhost.";
function launchRefusal(reason, location) {
  const detail = reason + (location.hostname === "localhost" ? LOCALHOST_HINT : "");
  return new Response(JSON.stringify({ detail, auth_required: true }), { status: 401, headers: { "content-type": "application/json" } });
}
const encoder = new TextEncoder();
const base64url = (bytes) => btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
async function tokenMac(token, parts, subtle) {
  const key = await subtle.importKey("raw", encoder.encode(token), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  return base64url(new Uint8Array(await subtle.sign("HMAC", key, encoder.encode(parts.join("\n")))));
}
function sameText(a, b) {
  if (typeof a !== "string" || a.length !== b.length) return false;
  let difference = 0;
  for (let index = 0; index < a.length; index += 1) difference |= a.charCodeAt(index) ^ b.charCodeAt(index);
  return difference === 0;
}

// The server's nonce for one request, or null when the server cannot prove
// that it knows the token: another account's listener, or a rotated token.
// A request cancelled, or a connection lost, while the answer is read fails
// as such, like one cancelled or lost before it.
async function challengeNonce(token, { send, host, crypto, signal }) {
  const clientNonce = base64url(crypto.getRandomValues(new Uint8Array(32)));
  const response = await send(`/auth/challenge?client=${clientNonce}`, { cache: "no-store", signal });
  let data;
  try { data = await response.json(); } catch (error) {
    if (error?.name === "SyntaxError") return null;
    throw error;
  }
  if (!response.ok || typeof data?.nonce !== "string" || !/^[A-Za-z0-9_-]{1,128}$/.test(data.nonce)) return null;
  const expected = await tokenMac(token, ["council-server", clientNonce, data.nonce, host], crypto.subtle);
  return sameText(data.proof, expected) ? data.nonce : null;
}

async function challengeStale(response) {
  if (response.status !== 401) return false;
  try { return (await response.clone().json())?.challenge_stale === true; } catch { return false; }
}

// fetch() for the council's API, signed with the launch token. A server that
// cannot answer the challenge gets no request and the caller sees the
// launch-link refusal; a challenge that went stale (the server restarted, for
// example) is asked for once more.
export async function sessionFetch(url, options = {}, token = null, { fetch: send = globalThis.fetch, location = globalThis.location, crypto = globalThis.crypto } = {}) {
  // Storage may have disappeared while the key dialog or composer was open.
  // Without a token there is no way to verify the recipient of the request.
  if (!token) return launchRefusal(LAUNCH_REQUIRED, location);
  if (!crypto?.subtle) {
    throw Object.assign(new Error("This browser cannot sign the council's requests (Web Crypto is unavailable). Open the council at the printed link's address."), { name: "SigningUnavailable" });
  }
  const target = new URL(url, location.href);
  const method = (options.method || "GET").toUpperCase();
  for (let attempt = 0; ; attempt += 1) {
    const nonce = await challengeNonce(token, { send, host: location.host, crypto, signal: options.signal });
    if (!nonce) return launchRefusal(SERVER_UNPROVEN, location);
    const proof = await tokenMac(token, ["council-request", nonce, method, target.pathname + target.search, location.host], crypto.subtle);
    const response = await send(url, { ...options, headers: { ...options.headers, Authorization: `Council ${nonce}.${proof}` } });
    if (attempt || !(await challengeStale(response))) return response;
  }
}

// A 401 marked auth_required means this browser has no launch-link session:
// returns the server's instructions, or null for any other response.
export async function authRequiredMessage(response) {
  if (response.status !== 401) return null;
  try {
    const data = await response.clone().json();
    if (data?.auth_required) return errorMessage(data, LAUNCH_REQUIRED);
  } catch { /* Not the launch-link response. */ }
  return null;
}

// Default seats that a newer model replaced. A saved choice of the old model
// moves to its successor rather than to the provider's first seat.
const SEAT_SUCCESSORS = new Map([
  ["gpt-5.6-sol", "gpt-6-sol"],
  ["gpt-6-sol", "gpt-6.1-sol"],
  ["gpt-6.1-sol", "gpt-6.2-sol"],
  ["gpt-5.6-terra", "gpt-6.1-terra"],
  ["gpt-5.6-luna", "gpt-6-luna"],
  ["gpt-6-astra", "gpt-6.3-astra"],
  ["claude-opus-4-8", "claude-opus-5-5"],
  ["claude-sonnet-5", "claude-sonnet-5-5"],
  ["claude-fable-5", "claude-fable-5-1"],
  ["claude-fable-5-1", "claude-fable-5-2"],
  ["gemini-3.1-pro-preview", "gemini-4-carbon"],
  ["gemini-3.8-flash", "gemini-4-hydrogen"],
  ["grok-4.5", "grok-4.7"],
]);

// A browser can skip releases. Stop at the first model a custom council keeps.
function migrateModel(model, keep) {
  while (SEAT_SUCCESSORS.has(model) && !keep(model)) model = SEAT_SUCCESSORS.get(model);
  return model;
}

// Save provider choices (including explicit exclusions) separately from model
// names. A renamed model or a newly connected provider receives a valid default.
export function migrateSelection(saved, seats) {
  const byProvider = {};
  if (saved?.version === 2 && saved.providers && typeof saved.providers === "object") {
    for (const [provider, value] of Object.entries(saved.providers)) {
      if (value === null || typeof value === "string") byProvider[provider] = value;
    }
  } else if (Array.isArray(saved)) {
    // An old list named only the pressed chips, and the old picker showed every
    // provider missing from it as deselected, so those providers stay off.
    for (const seat of seats) byProvider[seat.provider] = null;
    for (const key of saved) {
      if (typeof key !== "string") continue;
      const split = key.indexOf(":");
      if (split > 0) byProvider[key.slice(0, split)] = key.slice(split + 1);
    }
  }
  const result = {};
  for (const seat of seats) {
    if (!seat.connected || Object.hasOwn(result, seat.provider)) continue;
    const savedModel = byProvider[seat.provider];
    const offered = (model) => seats.some((candidate) => candidate.provider === seat.provider &&
      candidate.connected && candidate.model === model);
    if (savedModel === null) result[seat.provider] = null;
    else {
      const model = migrateModel(savedModel, offered);
      result[seat.provider] = offered(model) ? model : seat.model;
    }
  }
  // Keep choices for temporarily disconnected providers.
  return { ...byProvider, ...result };
}

// A councilor's role is one line of at most 300 code points, which the server
// accepts unchanged: no controls, line or paragraph separators, lone
// surrogates or runs of whitespace.
export const MAX_ROLE_LENGTH = 300;
// Leave outer spaces here so the editor can translate a caret in the middle
// of a draft to its position after whitespace is collapsed.
export function roleLine(value) {
  if (typeof value !== "string") return "";
  const formed = typeof value.toWellFormed === "function" ? value.toWellFormed()
    : value.replace(/[\uD800-\uDBFF][\uDC00-\uDFFF]|[\uD800-\uDFFF]/g, (unit) => (unit.length === 2 ? unit : "\uFFFD"));
  return formed.replace(/[\u0000-\u001f\u007f-\u009f\u2028\u2029]/g, " ").replace(/\s+/g, " ");
}

export function normalizeRole(value) {
  return [...roleLine(value).trim()].slice(0, MAX_ROLE_LENGTH).join("").trimEnd();
}

const seatKey = (key) => {
  const split = key.indexOf(":");
  return split > 0 && split < key.length - 1 ? [key.slice(0, split), key.slice(split + 1)] : null;
};

// Saved roles are keyed by seat ("provider:model"). Like a saved choice, a
// replaced default seat's role moves to its successor, unless the council
// (`councilors`, the configured seats) still seats the old model or the
// successor already has a role of its own.
export function loadRoles(saved, councilors = []) {
  const seats = saved?.version === 1 ? saved.seats : null;
  if (!seats || typeof seats !== "object" || Array.isArray(seats)) return {};
  const seated = new Set(Array.isArray(councilors) ? councilors.map((seat) => `${seat?.provider}:${seat?.model}`) : []);
  const roles = {};
  for (const [key, value] of Object.entries(seats)) {
    const role = normalizeRole(value);
    // Every kept key contains ":", so none can be "__proto__".
    if (role && seatKey(key)) roles[key] = role;
  }
  // A newer role or an explicit clear takes priority over an older role.
  // Check the original keys so the order of saved roles makes no difference.
  const keys = Object.keys(roles);
  const original = new Set([...keys, ...(Array.isArray(saved.cleared) ? saved.cleared : [])]);
  for (const key of keys) {
    const [provider, model] = seatKey(key);
    const target = migrateModel(model, (candidate) => {
      const seat = `${provider}:${candidate}`;
      return seated.has(seat) || (seat !== key && original.has(seat));
    });
    const successor = `${provider}:${target}`;
    if (original.has(successor)) continue;
    roles[successor] = roles[key];
    delete roles[key];
  }
  return roles;
}

// The councilors a run asks for, each with its role when it has one.
export function councilorRequest(seats, roles) {
  return seats.map(({ provider, model }) => {
    const key = `${provider}:${model}`;
    const role = roles && Object.hasOwn(roles, key) ? normalizeRole(roles[key]) : "";
    return role ? { provider, model, role } : { provider, model };
  });
}

export function localTimestamp(value) {
  if (!value) return "Unknown time";
  // SQLite stores naive UTC ISO timestamps; an explicit offset is left intact.
  const normalized = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(value) ? value : `${value.replace(" ", "T")}Z`;
  const date = new Date(normalized);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

export function replyNotices(reply) {
  const raw = reply.raw || {};
  const notices = [];
  if (reply.truncated || raw.truncated) {
    const limit = raw.stop_reason === "model_context_window_exceeded" ? "filled its context window" : "reached an output limit";
    notices.push(`Truncated: the model ${limit}. This answer is incomplete.`);
  }
  if (raw.requested_model && raw.requested_model !== reply.model) notices.push(`Requested ${raw.requested_model}; served ${reply.model || "an unspecified model"}.`);
  if (raw.served_model && raw.served_model !== reply.model) notices.push(`Served model: ${raw.served_model}.`);
  for (const warning of [reply.warning, raw.warning, ...(Array.isArray(raw.warnings) ? raw.warnings : [])]) {
    if (typeof warning === "string" && warning) notices.push(warning);
  }
  return [...new Set(notices)];
}

// Chair replies are attributed as "chair:<provider>".
function chairName(reply) {
  const provider = String(reply.provider || "").replace(/^chair:/, "") || "unknown provider";
  return reply.model ? `${reply.model} (${provider})` : provider;
}

// `warnings` explain a verdict written by a fallback chair, naming that chair
// and calling it a councilor only when that seat also answered. `failures`
// list the other chair attempts' errors when no chair produced a verdict.
// History saved before September 30 may mark a failed synthesis as a fallback.
export function chairNotices(data) {
  const verdict = data?.verdict;
  const notices = { warnings: [], failures: [] };
  if (!verdict || typeof verdict !== "object") return notices;
  const failed = (Array.isArray(data.chair_attempts) ? data.chair_attempts : [])
    .filter((attempt) => attempt && typeof attempt === "object" && typeof attempt.error === "string" && attempt.error);
  if (verdict.content && !verdict.error) {
    if (!data.chair_fallback) return notices;
    const provider = String(verdict.provider || "").replace(/^chair:/, "");
    // The chair's dossier holds only seats that answered. A refusal fallback
    // reports the served model, so seats and chairs match on either model.
    const models = (reply) => [reply.model, reply.raw?.requested_model].filter(Boolean);
    const seated = (Array.isArray(data.replies) ? data.replies : [])
      .some((reply) => reply?.provider === provider && reply.content && !reply.error
        && models(reply).some((model) => models(verdict).includes(model)));
    notices.warnings.push(seated
      ? `The configured chair was unavailable, so councilor ${chairName(verdict)} wrote the verdict.`
      : `The configured chair was unavailable, so ${chairName(verdict)}, which is not on this council, wrote the verdict.`);
    for (const attempt of failed) notices.warnings.push(`Chair ${chairName(attempt)} failed: ${attempt.error}`);
    return notices;
  }
  for (const attempt of failed) {
    if (attempt.provider === verdict.provider && attempt.model === verdict.model && attempt.error === verdict.error) continue;
    notices.failures.push(`Chair ${chairName(attempt)} also failed: ${attempt.error}`);
  }
  return notices;
}

// Every chair attempt, like every seat in every round, has its own progress row.
export function progressKey(event) {
  return event.type.startsWith("chair_") ? `chair:${event.attempt ?? 0}` : `${event.round_index}:${event.provider}:${event.model}`;
}

const INTERRUPTED = "Connection ended before the council finished. The run may not have been saved.";

export async function readEvents(response, onEvent) {
  if (!response.ok || !response.headers.get("content-type")?.includes("application/x-ndjson")) {
    const data = await responseJson(response);
    onEvent({ type: "result", data });
    return;
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffered = "";
  const consume = (line, last = false) => {
    if (!line.trim()) return false;
    let event;
    try { event = JSON.parse(line); } catch (error) {
      // A connection lost partway through an event leaves half a line.
      throw last ? new Error(INTERRUPTED, { cause: error }) : error;
    }
    onEvent(event);
    return event.type === "result";
  };
  // Browsers report a lost connection as "network error" or "Load failed".
  const read = async () => {
    try { return await reader.read(); } catch (error) {
      throw error?.name === "AbortError" ? error : new Error(INTERRUPTED, { cause: error });
    }
  };
  try {
    while (true) {
      const { value, done } = await read();
      buffered += decoder.decode(value, { stream: !done });
      let newline;
      while ((newline = buffered.indexOf("\n")) !== -1) {
        // A complete result is terminal, even if the transport then fails.
        if (consume(buffered.slice(0, newline))) return;
        buffered = buffered.slice(newline + 1);
      }
      if (done) break;
    }
    if (!consume(buffered, true)) throw new Error(INTERRUPTED);
  } finally {
    // The source may wait on its own cleanup. Don't hold the final answer
    // until it responds to cancellation.
    void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
