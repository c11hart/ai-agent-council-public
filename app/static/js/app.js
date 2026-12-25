import { renderMarkdown } from "./markdown.js?v=2026122401";
import { storageGet, storageSet, responseJson, takeLaunchToken, sessionFetch, authRequiredMessage, migrateSelection, MAX_ROLE_LENGTH, roleLine, normalizeRole, loadRoles, councilorRequest, localTimestamp, replyNotices, chairNotices, progressKey, readEvents, saveDraft, takeDraft, signInResult } from "./ui-utils.js?v=2026122401";

const state = { providers: [], councilors: [], chair_provider: "openai", chair_model: "", selection: null, roles: null, settledPrompt: "", resultViews: 0, signIn: null };
const STORAGE_KEYS = { selected: "council.selected", roles: "council.roles", rolesOpen: "council.rolesOpen", effort: "council.effort", debate: "council.debate", synthesize: "council.synthesize", compare: "council.compare", session: "council.session" };
const ids = ["auth-required", "councilor-picks", "roles-panel", "roles-summary", "roles-count", "role-list", "prompt", "synthesize", "effort", "debate", "deliberate-btn", "cancel-run", "status", "progress", "progress-seats", "elapsed", "results", "result-question", "result-warnings", "usage-bar", "verdict-block", "verdict-meta", "verdict-body", "verdict-copy", "compare-toggle", "replies", "rounds", "connections-drawer", "provider-list", "open-connections", "close-connections", "connection-status", "vault-recovery", "vault-error", "reset-connections", "history-drawer", "history-list", "open-history", "close-history", "history-status", "history-prev", "history-next", "history-page", "key-dialog", "key-form", "api-key-provider", "api-key-input", "api-key-label", "key-dialog-title", "key-dialog-note", "key-error", "cancel-key"];
ids.push("theme-switch", "expand-prompt", "back-to-prompt", "modifier-key", "council-config",
  "selection-count", "selection-help", "chair-info", "chair-name", "use-question", "view-run");
const el = Object.fromEntries(ids.map((id) => [id, document.getElementById(id)]));
const setStatus = (message) => { el.status.textContent = message || ""; };
const setConnectionStatus = (message) => { el["connection-status"].textContent = message || ""; };

function setTheme(theme) {
  const light = theme === "light";
  document.documentElement.dataset.theme = light ? "light" : "dark";
  const label = light ? "Switch to dark theme" : "Switch to light theme";
  el["theme-switch"].setAttribute("aria-label", label);
  el["theme-switch"].title = label;
}
setTheme(storageGet("council.theme"));
el["theme-switch"].addEventListener("click", () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  setTheme(theme);
  storageSet("council.theme", theme);
});
if (/Mac|iPhone|iPad/.test(navigator.platform)) el["modifier-key"].textContent = "⌘";
el["expand-prompt"].addEventListener("click", () => {
  const button = el["expand-prompt"];
  const expanded = button.getAttribute("aria-expanded") !== "true";
  button.setAttribute("aria-expanded", String(expanded));
  button.title = expanded ? "Collapse editor" : "Expand editor";
  button.setAttribute("aria-label", button.title);
  el.prompt.focus();
});
function showPrompt() {
  el.prompt.focus({ preventScroll: true });
  el.prompt.scrollIntoView({ block: "center" });
}
el["back-to-prompt"].addEventListener("click", showPrompt);

// The launch token lives in this origin's storage and signs each request; it
// is never sent (see sessionFetch). A cookie would also reach any other port on
// this host, such as another account's listener. Storage is read for every
// request, so a token that another tab saved, after a rotation for example,
// applies here too; only when storage cannot keep the token does it stay in
// this tab's memory.
let launchSession = null;
const sessionToken = () => launchSession || storageGet(STORAGE_KEYS.session);
const signedFetch = (url, options, token) => sessionFetch(url, options, token, { fetch: (...args) => fetch(...args), location });

// Without the launch link's session every call fails the same way, so the
// banner stays up and nothing retries until a request succeeds again.
async function apiFetch(url, options) {
  let response;
  try { response = await signedFetch(url, options, sessionToken()); } catch (error) {
    if (error.name === "AbortError" || error.name === "SigningUnavailable") throw error;
    throw new Error("Network error — is the Council server still running?");
  }
  const authMessage = await authRequiredMessage(response);
  if (authMessage) {
    el["auth-required"].textContent = authMessage;
    el["auth-required"].hidden = false;
    throw new Error(authMessage);
  }
  if (response.ok) sessionAccepted(url);
  return response;
}
const requestJson = async (url, options) => responseJson(await apiFetch(url, options));
// A tab that showed the banner works again once a request succeeds: the banner
// and its status message go, and the councilors and an open History list that
// the refused requests could not load are loaded.
function sessionAccepted(url) {
  const banner = el["auth-required"];
  if (banner.hidden) return;
  banner.hidden = true;
  if (el.status.textContent === banner.textContent) setStatus("");
  if (url !== "/api/providers") loadProviders().catch((error) => setStatus(error.message));
  // History's own requests update its list and status themselves.
  if (!url.startsWith("/api/history") && el["history-status"].textContent === banner.textContent) loadHistory();
}
// A launch link's token replaces the saved one only if the server accepts it,
// so a mistyped or forged link cannot sign this browser out.
async function adoptLaunchToken(token) {
  if (!token || token === sessionToken()) return;
  const response = await signedFetch("/api/health", {}, token).catch(() => null);
  if (!response?.ok) return;
  storageSet(STORAGE_KEYS.session, token);
  launchSession = storageGet(STORAGE_KEYS.session) === token ? null : token;
}
const jsonOptions = (body) => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
window.addEventListener("unhandledrejection", (event) => setStatus(event.reason?.message || "Something went wrong"));

// Native dialog handles the inner API-key modal. Drawers trap focus and make
// the page inert; Escape is handled only by the topmost open surface.
const drawers = [el["connections-drawer"], el["history-drawer"]];
const pageParts = [document.querySelector(".topbar"), document.querySelector("main")];
const focusable = (root) => [...root.querySelectorAll('button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex="0"]')]
  .filter((node) => !node.hidden && node.getClientRects().length);
let activeDrawer = null;
function drawerOpen(drawer, trigger, returnTo = trigger) {
  if (activeDrawer && activeDrawer !== drawer) drawerClose(activeDrawer, false);
  activeDrawer = drawer;
  drawer._trigger = trigger;
  drawer._returnTo = returnTo;
  drawer.setAttribute("aria-hidden", "false");
  drawer.inert = false;
  trigger.setAttribute("aria-expanded", "true");
  pageParts.forEach((part) => { part.inert = true; });
  document.body.classList.add("modal-open");
  focusable(drawer)[0]?.focus();
}
function drawerClose(drawer, restoreFocus = true) {
  if (activeDrawer !== drawer) return;
  if (drawer === el["history-drawer"]) {
    cancelHistoryRequests();
    if (unseenRun?.result.id != null) unseenRun = null; // now on the open page
  }
  activeDrawer = null;
  pageParts.forEach((part) => { part.inert = false; });
  document.body.classList.remove("modal-open");
  if (restoreFocus) {
    // A successful connection replaces the provider-specific opener.
    const target = drawer._returnTo?.isConnected ? drawer._returnTo : drawer._trigger;
    target?.focus();
  }
  drawer._returnTo = null;
  drawer.setAttribute("aria-hidden", "true");
  drawer.inert = true;
  drawer._trigger?.setAttribute("aria-expanded", "false");
}
for (const drawer of drawers) {
  drawer.inert = true;
  drawer.addEventListener("click", (event) => { if (event.target === drawer) drawerClose(drawer); });
}
document.addEventListener("keydown", (event) => {
  if (el["key-dialog"].open || !activeDrawer) return;
  if (event.key === "Escape") {
    event.preventDefault();
    drawerClose(activeDrawer);
  } else if (event.key === "Tab") {
    const controls = focusable(activeDrawer);
    const first = controls[0];
    const last = controls.at(-1);
    if (!first) { event.preventDefault(); return; }
    if (event.shiftKey && (document.activeElement === first || !activeDrawer.contains(document.activeElement))) {
      event.preventDefault(); last.focus();
    } else if (!event.shiftKey && (document.activeElement === last || !activeDrawer.contains(document.activeElement))) {
      event.preventDefault(); first.focus();
    }
  }
});
el["key-dialog"].addEventListener("keydown", (event) => { if (event.key === "Escape") event.stopPropagation(); });
el["open-connections"].addEventListener("click", () => drawerOpen(el["connections-drawer"], el["open-connections"]));
el["close-connections"].addEventListener("click", () => drawerClose(el["connections-drawer"]));
el["close-history"].addEventListener("click", () => drawerClose(el["history-drawer"]));

const copyTimers = new WeakMap();
async function copyText(text, button) {
  try {
    await navigator.clipboard.writeText(text || "");
    clearTimeout(copyTimers.get(button));
    button.textContent = "Copied";
    copyTimers.set(button, setTimeout(() => { button.textContent = "Copy"; copyTimers.delete(button); }, 1200));
  } catch { setStatus("Copy failed — clipboard unavailable"); }
}

function savedJson(key) {
  try { return JSON.parse(storageGet(key)); } catch { return null; }
}
// Site storage holds the latest choice of any tab. This tab's own copy serves
// only while storage is unavailable or could not keep it.
let selectionSaved = true;
function persistSelection(providers) {
  state.selection = providers;
  const value = JSON.stringify({ version: 2, providers });
  storageSet(STORAGE_KEYS.selected, value);
  selectionSaved = storageGet(STORAGE_KEYS.selected) === value;
}
function readSelection() {
  const saved = selectionSaved ? savedJson(STORAGE_KEYS.selected) : null;
  return migrateSelection(saved ?? (state.selection && { version: 2, providers: state.selection }), state.councilors);
}
// Changes one provider's choice and leaves the others exactly as stored, even a
// model that this tab, opened before the council's seats changed, cannot show.
function chooseModel(provider, model) {
  const saved = selectionSaved ? savedJson(STORAGE_KEYS.selected) : null;
  const stored = saved?.version === 2 && typeof saved.providers === "object" ? saved.providers : null;
  persistSelection({ ...(stored ?? readSelection()), [provider]: model });
  state.selection = readSelection();
  showSelection();
}
function showSelection() {
  for (const chip of el["councilor-picks"].querySelectorAll(".chip")) {
    chip.setAttribute("aria-pressed", String(!chip.disabled && state.selection[chip.dataset.provider] === chip.dataset.model));
  }
  renderRoles();
}
// Another tab changed a choice.
function selectionChanged() {
  if (!state.selection) return;
  state.selection = readSelection();
  showSelection();
}
function focusConnection(provider, action = "key") {
  [...el["provider-list"].querySelectorAll("button")].find((button) => button.dataset.focus === `${provider}:${action}`)?.focus();
}
function openProviderConnection(provider, button) {
  drawerOpen(el["connections-drawer"], el["open-connections"], button);
  const card = [...el["provider-list"].children].find((node) => node.dataset.provider === provider);
  if (card) {
    card.focus({ preventScroll: true });
    card.scrollIntoView({ block: "start" });
  }
}
async function loadProviders() {
  const focused = document.activeElement?.dataset.focus;
  const data = await requestJson("/api/providers");
  state.providers = data.providers || [];
  state.councilors = data.councilors || [];
  state.chair_provider = data.chair_provider;
  state.chair_model = data.chair_model;
  persistSelection(readSelection());
  // Saved roles load once the council's seats are known, so a replaced seat the
  // council still holds keeps its role; a later load keeps what is being typed.
  state.roles ??= loadRoles(savedJson(STORAGE_KEYS.roles), state.councilors);
  renderPicks();
  renderConnections();
  el["vault-recovery"].hidden = !data.vault_error;
  el["vault-error"].textContent = data.vault_error || "";
  if (focused) [...el["provider-list"].querySelectorAll("button")].find((button) => button.dataset.focus === focused)?.focus();
  showSignInResult();
}
// Google sent the browser back here. Its outcome waits for the connections,
// which confirm a claimed success.
function showSignInResult() {
  const message = state.signIn && signInResult(state.signIn, state.providers);
  state.signIn = null;
  if (!message) return;
  setConnectionStatus(message);
  drawerOpen(el["connections-drawer"], el["open-connections"]);
}
function updateCouncilInfo() {
  const count = selectedCouncilors().length;
  const available = state.councilors.filter((seat) => seat.connected).length;
  el["selection-count"].textContent = `${count} selected`;
  el["selection-help"].textContent = available
    ? `${available} model${available === 1 ? "" : "s"} available · Choose one per provider.`
    : "Connect a provider to select a model.";
  const chair = state.providers.find((p) => p.id === state.chair_provider);
  const model = state.chair_model || chair?.default_model;
  const seat = state.councilors.find((s) => s.provider === state.chair_provider && s.model === model);
  const name = chair?.connected ? seat?.label || model || chair.display_name : "Automatic fallback";
  el["chair-name"].textContent = `Chair · ${name}`;
  el["chair-info"].hidden = !el.synthesize.checked || !available;
}
function renderPicks() {
  el["council-config"].hidden = false;
  el["councilor-picks"].replaceChildren();
  const groups = new Map();
  for (const seat of state.councilors) {
    if (!groups.has(seat.provider)) groups.set(seat.provider, []);
    groups.get(seat.provider).push(seat);
  }
  for (const [provider, seats] of groups) {
    const connection = state.providers.find((p) => p.id === provider);
    const name = ({ google: "Google", grok: "xAI" })[provider] || connection?.display_name || provider;
    const connected = seats.some((seat) => seat.connected);
    const group = document.createElement("div");
    group.className = "pick-group";
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", `${name} councilor`);
    group.dataset.provider = provider;
    const header = document.createElement("div");
    header.className = "pick-heading";
    const title = document.createElement("h3");
    title.textContent = name;
    header.append(title);
    if (connected) {
      const mode = document.createElement("span");
      mode.className = "connection-mode";
      mode.textContent = ({ session: "CLI", api_key: "API", oauth: "OAuth" })[connection?.mode] || "Connected";
      mode.title = "Saved connection. Model access depends on your account.";
      header.append(mode);
    } else {
      const connect = document.createElement("button");
      connect.className = "connect-provider";
      connect.type = "button";
      connect.textContent = "Connect";
      connect.setAttribute("aria-label", `Connect ${name}`);
      connect.setAttribute("aria-haspopup", "dialog");
      connect.addEventListener("click", () => openProviderConnection(provider, connect));
      header.append(connect);
    }
    group.append(header);
    for (const seat of seats) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "chip";
      button.textContent = seat.label || seat.model;
      button.dataset.provider = provider;
      button.dataset.model = seat.model;
      button.disabled = !seat.connected;
      button.setAttribute("aria-pressed", String(seat.connected && state.selection[provider] === seat.model));
      button.title = seat.connected ? seat.model : `${seat.model} · Connect ${name} first`;
      button.addEventListener("click", () => chooseModel(provider, button.getAttribute("aria-pressed") === "true" ? null : seat.model));
      group.append(button);
    }
    el["councilor-picks"].append(group);
  }
  renderRoles();
}
function selectedCouncilors() {
  return [...el["councilor-picks"].querySelectorAll('.chip[aria-pressed="true"]')].map((button) => ({ provider: button.dataset.provider, model: button.dataset.model }));
}

// Each selected seat has its own role input, in picker order. An input keeps
// what the user types; roles are normalized when saved and when sent.
// Saving writes only this seat's role over what site storage holds now, so a
// role that another tab saved since this page loaded is kept.
function persistRole(key) {
  const saved = savedJson(STORAGE_KEYS.roles);
  const seats = loadRoles(saved, state.councilors);
  const cleared = new Set(saved?.version === 1 && Array.isArray(saved.cleared) ? saved.cleared : []);
  const role = normalizeRole(state.roles[key]);
  const next = { version: 1, seats };
  if (role) {
    seats[key] = role;
    cleared.delete(key);
  } else {
    delete seats[key];
    // Check even predecessors seated in a custom council today. If they
    // leave later, their own roles must not refill this cleared seat.
    const target = state.councilors.filter((seat) => `${seat.provider}:${seat.model}` === key);
    if (Object.hasOwn(loadRoles(next, target), key)) cleared.add(key);
  }
  if (cleared.size) next.cleared = [...cleared];
  storageSet(STORAGE_KEYS.roles, JSON.stringify(next));
}
// Focus alone is not an edit. During an edit defer a concurrent change to this
// seat until blur, unless a later local keystroke supersedes it.
let roleEdit = null;
function rolesChanged() {
  if (!state.roles) return;
  const roles = loadRoles(savedJson(STORAGE_KEYS.roles), state.councilors);
  for (const input of el["role-list"].querySelectorAll("input")) {
    const key = input.dataset.focus.slice(5);
    const value = roles[key] ?? "";
    if (input === document.activeElement && roleEdit?.key === key) {
      roleEdit.pending = value;
      roles[key] = state.roles[key] ?? "";
    } else if (input.value !== value) input.value = value;
  }
  state.roles = roles;
  updateRolesCount();
}
function updateRolesCount() {
  const count = councilorRequest(selectedCouncilors(), state.roles).filter((seat) => seat.role).length;
  el["roles-count"].textContent = count ? `· ${count} set` : "";
}
// The native maxlength counts UTF-16 units. Limit by code point instead, and
// trim an oversized insertion at the caret so any existing suffix survives.
function limitRoleInput(input) {
  const value = input.value;
  if (value.length <= MAX_ROLE_LENGTH) return;
  const line = roleLine(value).trim();
  const points = [...line];
  if (points.length <= MAX_ROLE_LENGTH) return;
  const caret = roleLine(value.slice(0, input.selectionStart ?? value.length)).trimStart().length;
  const tail = [...line.slice(caret)];
  const head = points.slice(0, Math.max(0, MAX_ROLE_LENGTH - tail.length)).join("");
  input.value = head + tail.slice(0, MAX_ROLE_LENGTH).join("");
  input.setSelectionRange(head.length, head.length);
}
function roleRow({ provider, model }, index) {
  const key = `${provider}:${model}`;
  const row = document.createElement("div");
  row.className = "role-row";
  const label = document.createElement("label");
  const input = document.createElement("input");
  input.id = `role-input-${index}`;
  label.htmlFor = input.id;
  label.textContent = state.councilors.find((seat) => seat.provider === provider && seat.model === model)?.label || model;
  input.type = "text";
  input.autocomplete = "off";
  input.placeholder = "Role (optional), e.g. Skeptic";
  input.setAttribute("list", "role-suggestions");
  input.dataset.focus = `role:${key}`;
  input.value = Object.hasOwn(state.roles, key) ? state.roles[key] : "";
  function edit(event) {
    roleEdit = { key };
    if (event?.isComposing) return;
    limitRoleInput(input);
    state.roles[key] = input.value;
    persistRole(key);
    updateRolesCount();
  }
  input.addEventListener("input", edit);
  input.addEventListener("compositionend", edit);
  // Switching windows blurs the input but leaves it focused, and a re-render
  // blurs it as it is replaced; only leaving it tidies the text.
  input.addEventListener("blur", () => {
    if (renderingRoles || document.activeElement === input) return;
    // Inputs already persist their edits. A focus change must never write a
    // stale value back over a more recent save from another tab.
    if (input.value !== (state.roles[key] ?? "")) edit();
    const pending = roleEdit?.key === key ? roleEdit.pending : undefined;
    roleEdit = null;
    input.value = pending ?? normalizeRole(input.value);
    state.roles[key] = input.value;
    updateRolesCount();
  });
  row.append(label, input);
  return row;
}
// A re-render (a chip click, loadProviders) keeps a focused role input's
// focus and caret; if its seat left the council, focus moves to the summary.
let renderingRoles = false;
function renderRoles() {
  updateCouncilInfo();
  const active = document.activeElement;
  const focused = active?.dataset?.focus?.startsWith("role:")
    ? { key: active.dataset.focus, start: active.selectionStart, end: active.selectionEnd, direction: active.selectionDirection }
    : null;
  const seats = selectedCouncilors();
  el["roles-panel"].hidden = !seats.length;
  renderingRoles = true;
  try { el["role-list"].replaceChildren(...seats.map(roleRow)); } finally { renderingRoles = false; }
  updateRolesCount();
  if (!focused) { roleEdit = null; return; }
  const input = [...el["role-list"].querySelectorAll("input")].find((node) => node.dataset.focus === focused.key);
  if (input) {
    input.focus();
    input.setSelectionRange(focused.start, focused.end, focused.direction);
  } else {
    roleEdit = null;
    if (seats.length) el["roles-summary"].focus();
  }
}

function renderConnections() {
  el["provider-list"].replaceChildren();
  for (const provider of state.providers) {
    const card = document.createElement("article");
    card.className = "provider";
    card.dataset.provider = provider.id;
    card.tabIndex = -1;
    const heading = document.createElement("h3");
    heading.textContent = provider.display_name;
    const model = document.createElement("p");
    model.className = "provider-model";
    model.textContent = `Default model: ${provider.default_model}`;
    const badge = document.createElement("div");
    badge.className = `badge ${provider.connected ? "ok" : "off"}`;
    const mode = provider.mode === "session" ? "subscription (CLI)" : provider.mode;
    const modeName = ({ api_key: "API key", oauth: "OAuth" })[mode] || mode || "credential";
    badge.textContent = provider.connected ? `Connected · ${modeName}${provider.label && provider.mode !== "session" ? ` · ${provider.label}` : ""}` : "Not connected";
    const note = document.createElement("p");
    note.className = "note";
    note.textContent = provider.auth_note;
    const actions = document.createElement("div");
    actions.className = "provider-actions";
    function action(label, name, callback, primary = false) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = primary ? "primary-btn" : "ghost-btn";
      button.textContent = label;
      button.dataset.focus = `${provider.id}:${name}`;
      button.addEventListener("click", async () => {
        if (button.getAttribute("aria-disabled") === "true") return;
        button.setAttribute("aria-disabled", "true");
        try { await callback(button); } catch (error) { setConnectionStatus(error.message); }
        finally { button.removeAttribute("aria-disabled"); }
      });
      actions.append(button);
      return button;
    }
    if (provider.supports_oauth) {
      const button = action(provider.oauth_ready ? "Sign in with Google" : "OAuth (configure .env)", "oauth", async () => {
        // Leaving the page cancels a run and clears the editor.
        if (activeRun && !window.confirm("A council is running. Signing in with Google leaves this page and stops it; usage already incurred may still be billed. Continue?")) return;
        const data = await requestJson("/auth/google/start", { method: "POST" });
        saveDraft(el.prompt.value);
        window.location.href = data.authorization_url;
      }, true);
      button.disabled = !provider.oauth_ready;
    }
    if (provider.supports_cli) {
      action("Use subscription (CLI)", "cli", async () => {
        await requestJson("/api/connections/cli", jsonOptions({ provider: provider.id }));
        await loadProviders();
        setConnectionStatus(`${provider.id} connected via subscription CLI`);
        focusConnection(provider.id, "cli");
      }, true).title = provider.cli_note || "";
    }
    action(provider.connected ? "Replace API key" : "Use API key", "key", () => openKeyDialog(provider));
    if (provider.connected) {
      action("Test", "test", async (button) => {
        button.textContent = "Testing…";
        try {
          const data = await requestJson("/api/preflight", jsonOptions({ provider: provider.id }));
          setConnectionStatus(data.ok ? `${provider.id} OK · ${data.model} · ${data.latency_ms}ms` : `${provider.id} failed: ${data.error || "unknown error"}`);
        } finally { button.textContent = "Test"; }
      }).title = "Send a tiny request to confirm the default model is served";
      action("Disconnect", "disconnect", async () => {
        await requestJson(`/api/connections/${provider.id}`, { method: "DELETE" });
        await loadProviders();
        setConnectionStatus(`${provider.id} disconnected`);
        focusConnection(provider.id);
      });
    }
    card.append(heading, model, badge, note, actions);
    el["provider-list"].append(card);
  }
}
// A save can outlive its dialog, even when the same provider is reopened.
let keyDialogGeneration = 0;
function openKeyDialog(provider) {
  keyDialogGeneration++;
  el["key-form"].querySelector('[type="submit"]').removeAttribute("aria-disabled");
  el["api-key-provider"].value = provider.id;
  el["key-dialog-title"].textContent = `Connect ${provider.display_name}`;
  el["key-dialog-note"].textContent = provider.auth_note;
  el["api-key-input"].value = "";
  el["api-key-label"].value = "";
  el["key-error"].textContent = "";
  el["key-dialog"].showModal();
  el["api-key-input"].focus();
}
el["key-dialog"].addEventListener("close", () => {
  if (el["key-dialog"].open) return;
  el["api-key-input"].value = "";
  focusConnection(el["api-key-provider"].value);
});
el["cancel-key"].addEventListener("click", () => el["key-dialog"].close());
el["key-form"].addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = el["key-form"].querySelector('[type="submit"]');
  if (button.getAttribute("aria-disabled") === "true") return;
  const provider = el["api-key-provider"].value;
  const api_key = el["api-key-input"].value.trim();
  if (!api_key) return;
  const generation = keyDialogGeneration;
  button.setAttribute("aria-disabled", "true");
  el["key-error"].textContent = "";
  try {
    await requestJson("/api/connections/api-key", jsonOptions({ provider, api_key, label: el["api-key-label"].value.trim() }));
    // The save has succeeded even if refreshing the cards now fails.
    let status = `${provider} connected`;
    try { await loadProviders(); }
    catch (error) { status += ` · Could not refresh connections. ${error.message}`; }
    if (generation !== keyDialogGeneration) return;
    if (el["key-dialog"].open) el["key-dialog"].close();
    setConnectionStatus(status);
  } catch (error) {
    if (generation !== keyDialogGeneration) return;
    if (el["key-dialog"].open) el["key-error"].textContent = error.message;
    else setConnectionStatus(`${provider} connection failed. ${error.message}`);
  } finally {
    if (generation === keyDialogGeneration) button.removeAttribute("aria-disabled");
  }
});
el["reset-connections"].addEventListener("click", async () => {
  const button = el["reset-connections"];
  if (button.getAttribute("aria-disabled") === "true") return;
  if (!window.confirm("Reset all saved connections? Existing vault files will be backed up. You will need to reconnect each provider. History will be kept.")) return;
  button.setAttribute("aria-disabled", "true");
  try {
    await requestJson("/api/connections/reset", jsonOptions({ confirm: true }));
    await loadProviders();
    setConnectionStatus("Connections reset. Reconnect your providers below.");
    el["close-connections"].focus();
  } catch (error) { setConnectionStatus(error.message); }
  finally { button.removeAttribute("aria-disabled"); }
});

function money(value) { return !value ? "$0.00" : `$${value < 0.01 ? value.toFixed(5) : value.toFixed(4)}`; }
// Subscription (CLI) seats report no tokens: the totals count API seats only,
// so a run with subscription seats says so instead of claiming "0 in · 0 out".
function renderUsage(totals) {
  el["usage-bar"].hidden = !totals;
  if (!totals) return;
  const parts = [];
  if (totals.input_tokens || totals.output_tokens || !totals.has_subscription) {
    parts.push(`${(totals.input_tokens || 0).toLocaleString()} in`, `${(totals.output_tokens || 0).toLocaleString()} out`);
  }
  if (totals.cost_usd != null) parts.push(`est. ${money(totals.cost_usd)}`);
  if (totals.has_subscription) {
    parts.push(parts.length ? "API seats only; subscription seats use plan allowance" : "Subscription seats use plan allowance; their tokens are not reported");
  }
  if (totals.has_unpriced) parts.push("some usage unpriced");
  el["usage-bar"].textContent = parts.join(" · ");
}
function replyMeta(reply) {
  const provider = (reply.provider || "").replace(/^chair:/, "");
  const name = state.providers.find((item) => item.id === provider)?.display_name || provider;
  const ms = reply.latency_ms || 0;
  const parts = [name, ms < 1000 ? `${ms}ms` : `${(ms / 1000).toFixed(1)}s`];
  if (reply.error) parts.push("error");
  const tokens = (reply.input_tokens || 0) + (reply.output_tokens || 0);
  if (tokens) parts.push(`${tokens.toLocaleString()} tok`);
  if (reply.cost_usd != null) parts.push(`est. ${money(reply.cost_usd)}`);
  if (reply.billing === "subscription") parts.push("plan");
  return parts.join(" · ");
}
function responseModel(reply) {
  const provider = (reply.provider || "").replace(/^chair:/, "");
  // An exact match keeps distinct snapshots distinct, including in old runs.
  return state.councilors.find((seat) => seat.provider === provider && seat.model === reply.model)?.label
    || reply.model || provider;
}
function noticeList(messages) {
  const list = document.createElement("ul");
  list.className = "notices";
  for (const message of messages) {
    const item = document.createElement("li");
    item.textContent = message;
    list.append(item);
  }
  return list;
}
function replyBody(reply) {
  const fragment = document.createDocumentFragment();
  const notices = replyNotices(reply);
  if (notices.length) fragment.append(noticeList(notices));
  if (reply.error) {
    const error = document.createElement("p");
    error.className = "error";
    error.textContent = reply.error;
    fragment.append(error);
  }
  if (reply.content) {
    const prose = document.createElement("div");
    prose.className = "prose";
    prose.innerHTML = renderMarkdown(reply.content);
    fragment.append(prose);
  }
  return fragment;
}
function replyCard(reply, showRound = false) {
  const article = document.createElement("article");
  article.className = "reply";
  const header = document.createElement("header");
  const title = document.createElement("div");
  const heading = document.createElement("h3");
  title.setAttribute("data-provider", reply.provider);
  heading.textContent = responseModel(reply);
  heading.title = reply.model || "";
  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent = replyMeta(reply) + (showRound ? ` · round ${(reply.round_index || 0) + 1}` : "");
  title.append(heading);
  // Runs saved before roles existed have none.
  if (typeof reply.role === "string" && reply.role) {
    const role = document.createElement("p");
    role.className = "reply-role";
    role.textContent = `Role: ${reply.role}`;
    title.append(role);
  }
  title.append(meta);
  header.append(title);
  if (reply.content) {
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "ghost-btn tiny copy-btn";
    copy.textContent = "Copy";
    copy.setAttribute("aria-label", `Copy ${heading.textContent} answer`);
    copy.addEventListener("click", () => copyText(reply.content, copy));
    header.append(copy);
  }
  article.append(header, replyBody(reply));
  return article;
}
function renderResults(data) {
  el.results.hidden = false;
  el["use-question"].hidden = true;
  el["result-question"].textContent = data.prompt || "Question not recorded";
  const warnings = (Array.isArray(data.warnings) ? data.warnings : []).filter((item) => typeof item === "string");
  if (data.persist_error || data.persistence_error) warnings.push(`Not saved to history: ${data.persist_error || data.persistence_error}`);
  const chair = chairNotices(data);
  warnings.push(...chair.warnings);
  el["result-warnings"].replaceChildren();
  el["result-warnings"].hidden = !warnings.length;
  if (warnings.length) el["result-warnings"].append(noticeList([...new Set(warnings)]));
  renderUsage(data.usage_totals);
  el["verdict-block"].hidden = !data.verdict;
  if (data.verdict) {
    const verdict = data.verdict;
    el["verdict-meta"].textContent = `${responseModel(verdict)} · ${replyMeta(verdict)}`;
    el["verdict-meta"].title = verdict.model || "";
    el["verdict-body"].replaceChildren(replyBody(verdict));
    if (chair.failures.length) el["verdict-body"].append(noticeList(chair.failures));
    el["verdict-copy"].hidden = !verdict.content;
    el["verdict-copy"].onclick = () => copyText(verdict.content, el["verdict-copy"]);
  }
  const hasDebate = data.rounds?.length > 1;
  el.replies.replaceChildren(...(data.replies || []).map((reply) => replyCard(reply, hasDebate)));
  el.rounds.replaceChildren();
  el.rounds.hidden = !hasDebate;
  if (hasDebate) {
    const heading = document.createElement("h2");
    heading.textContent = "Debate record";
    el.rounds.append(heading);
    data.rounds.forEach((replies, index) => {
      const details = document.createElement("details");
      details.className = "round";
      details.open = index === data.rounds.length - 1;
      const summary = document.createElement("summary");
      summary.textContent = `Round ${index + 1}${index ? " · debate" : " · initial answers"} (${replies.length} responses)`;
      const body = document.createElement("div");
      body.className = "replies";
      body.append(...replies.map((reply) => replyCard(reply)));
      details.append(summary, body);
      el.rounds.append(details);
    });
  }
  applyCompare();
}
function applyCompare() {
  const on = el["compare-toggle"].getAttribute("aria-pressed") === "true";
  for (const replies of el.results.querySelectorAll(".replies")) replies.classList.toggle("compare", on);
}
el["compare-toggle"].addEventListener("click", () => {
  const on = el["compare-toggle"].getAttribute("aria-pressed") === "true";
  el["compare-toggle"].setAttribute("aria-pressed", String(!on));
  storageSet(STORAGE_KEYS.compare, on ? "0" : "1");
  applyCompare();
});

let activeRun = null;
// What the run in progress last reported. Opening a past deliberation replaces
// it in the status line.
let runStatus = "";
function setRunStatus(message) {
  runStatus = message;
  setStatus(message);
}
// Finished runs whose results are not on the page wait behind a button, newest
// first. `unseenRun` is one that was drawn where the user may not have seen it:
// behind the History drawer, or, if History could not save it, off screen. It
// joins them when something else is drawn over it.
let waitingRuns = [];
let unseenRun = null;
function setWaitingRuns(runs) {
  waitingRuns = runs;
  el["view-run"].hidden = !runs.length;
}
function forgetRun(id) {
  setWaitingRuns(waitingRuns.filter((run) => run.result.id !== id));
  if (unseenRun?.result.id === id) unseenRun = null;
}
function drawOver(result) {
  if (unseenRun) setWaitingRuns([unseenRun, ...waitingRuns]);
  unseenRun = null;
  renderResults(result);
}
// Whether the user is on the result already drawn: focus is inside it, or they
// scrolled until it fills half of the window and Convene is out of view.
function readingResults() {
  if (el.results.hidden) return false;
  return el.results.contains(document.activeElement)
    || (el["deliberate-btn"].getBoundingClientRect().bottom < 0 && el.results.getBoundingClientRect().top < window.innerHeight / 2);
}
el["view-run"].addEventListener("click", () => {
  const [run, ...others] = waitingRuns;
  setWaitingRuns(others);
  drawOver(run.result);
  state.resultViews++;
  setStatus(activeRun ? runStatus : run.summary);
  el.results.focus({ preventScroll: true });
  el.results.scrollIntoView({ block: "start" });
});

// `generation` changes with every list load; `navigation` only when the user
// changes page or closes the drawer. `loadingOffset` is the page being loaded.
const historyState = { offset: 0, limit: 50, total: 0, generation: 0, navigation: 0, openGeneration: 0, openId: null, loading: false, loadingOffset: 0 };
let historyListController = null;
let historyOpenController = null;
function cancelHistoryOpen() {
  historyState.openGeneration++;
  historyState.openId = null;
  historyOpenController?.abort();
  historyOpenController = null;
}
function cancelHistoryRequests() {
  cancelHistoryOpen();
  historyState.generation++;
  historyState.navigation++;
  historyListController?.abort();
  historyListController = null;
  historyState.loading = false;
}
function updateHistoryPagination() {
  el["history-prev"].setAttribute("aria-disabled", String(historyState.loading || historyState.offset <= 0));
  el["history-next"].setAttribute("aria-disabled", String(historyState.loading || historyState.offset + historyState.limit >= historyState.total));
}
async function loadHistory(focusIndex = null, requestedOffset = historyState.offset) {
  if (activeDrawer !== el["history-drawer"]) return;
  const generation = ++historyState.generation;
  historyListController?.abort();
  const controller = historyListController = new AbortController();
  const offset = Math.max(0, requestedOffset);
  // Keep offset tied to the displayed page until this request succeeds.
  // Disable navigation before awaiting so repeated clicks cannot skip bounds.
  historyState.loading = true;
  historyState.loadingOffset = offset;
  updateHistoryPagination();
  el["history-status"].textContent = "Loading…";
  try {
    const data = await requestJson(`/api/history?limit=${historyState.limit}&offset=${offset}`, { signal: controller.signal });
    if (generation !== historyState.generation) return;
    const items = data.items || [];
    const total = data.total ?? items.length;
    if (!items.length && offset > 0) {
      const lastPage = Math.floor(Math.max(0, total - 1) / historyState.limit) * historyState.limit;
      return loadHistory(focusIndex, Math.min(offset - historyState.limit, lastPage));
    }
    historyState.offset = offset;
    historyState.total = total;
    el["history-list"].replaceChildren();
    el["history-status"].textContent = items.length ? "" : "No deliberations yet.";
    items.forEach((item, index) => {
      const row = document.createElement("article");
      row.className = "history-item";
      const main = document.createElement("button");
      main.type = "button";
      main.className = "history-open";
      const prompt = document.createElement("p");
      prompt.className = "history-prompt";
      prompt.textContent = item.prompt;
      const meta = document.createElement("p");
      meta.className = "history-meta";
      meta.textContent = `${localTimestamp(item.created_at)} · ${item.seat_count} seats${item.rounds > 1 ? ` · ${item.rounds} rounds` : ""}${item.cost_usd != null ? ` · est. ${money(item.cost_usd)}` : ""}`;
      main.append(prompt, meta);
      main.addEventListener("click", () => openDeliberation(item.id));
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "ghost-btn tiny";
      remove.textContent = "×";
      remove.title = "Delete deliberation";
      remove.setAttribute("aria-label", `Delete deliberation: ${item.prompt}`);
      remove.addEventListener("click", async () => {
        if (remove.getAttribute("aria-disabled") === "true") return;
        // Every delete reloads whichever page is shown or loading: any list
        // served before this delete committed may still show the row, whether
        // it was an overlapping delete's reload, a page change or a reopened
        // drawer. A 404 means the row is already gone, so it reloads too.
        // Focus moves only if the user is still on the page they deleted from.
        const navigation = historyState.navigation;
        remove.setAttribute("aria-disabled", "true");
        try {
          await requestJson(`/api/history/${item.id}`, { method: "DELETE" })
            .catch((error) => { if (error.status !== 404) throw error; });
          forgetRun(item.id);
          // Reloading the list must leave a different row's open request alone.
          if (historyState.openId === item.id) cancelHistoryOpen();
          const stayed = navigation === historyState.navigation;
          await loadHistory(stayed ? index : null, historyState.loading ? historyState.loadingOffset : historyState.offset);
        } catch (error) {
          if (navigation === historyState.navigation) el["history-status"].textContent = error.message;
        }
        finally { remove.removeAttribute("aria-disabled"); }
      });
      row.append(main, remove);
      el["history-list"].append(row);
    });
    el["history-page"].textContent = historyState.total ? `${historyState.offset + 1}–${historyState.offset + items.length} of ${historyState.total}` : "0 results";
    if (focusIndex !== null && historyState.openId === null) {
      const next = el["history-list"].querySelectorAll(".history-open");
      (next[Math.min(focusIndex, next.length - 1)] || el["close-history"]).focus();
    }
  } catch (error) {
    if (generation === historyState.generation && !controller.signal.aborted) el["history-status"].textContent = error.message;
  } finally {
    if (generation === historyState.generation) {
      historyState.loading = false;
      updateHistoryPagination();
    }
  }
}
async function openDeliberation(id) {
  if (activeDrawer !== el["history-drawer"]) return;
  cancelHistoryOpen();
  historyState.openId = id;
  const generation = historyState.openGeneration;
  const controller = historyOpenController = new AbortController();
  try {
    const data = await requestJson(`/api/history/${id}`, { signal: controller.signal });
    if (generation !== historyState.openGeneration) return;
    const useQuestion = () => {
      el.prompt.value = data.prompt || "";
      state.settledPrompt = el.prompt.value.trim();
      el["use-question"].hidden = true;
    };
    // Keep a question that was neither answered nor loaded from History.
    const draft = el.prompt.value.trim();
    const keepDraft = draft && draft !== state.settledPrompt && draft !== (data.prompt || "").trim();
    forgetRun(id);
    drawOver(data);
    state.resultViews++;
    const loaded = "Loaded deliberation from history";
    const kept = `${loaded}. Your own question is still in the editor.`;
    if (keepDraft) {
      el["use-question"].hidden = false;
      el["use-question"].onclick = () => {
        useQuestion();
        if (el.status.textContent === kept) setStatus(loaded);
        showPrompt();
      };
    } else useQuestion();
    drawerClose(el["history-drawer"]);
    setStatus(keepDraft ? kept : loaded);
    el.results.focus();
    el.results.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  } catch (error) {
    if (generation === historyState.openGeneration && !controller.signal.aborted) el["history-status"].textContent = error.message;
  } finally {
    if (generation === historyState.openGeneration) {
      historyState.openId = null;
      historyOpenController = null;
    }
  }
}
el["open-history"].addEventListener("click", () => {
  drawerOpen(el["history-drawer"], el["open-history"]);
  loadHistory();
});
for (const [id, direction] of [["history-prev", -1], ["history-next", 1]]) {
  el[id].addEventListener("click", () => {
    if (el[id].getAttribute("aria-disabled") === "true") return;
    historyState.navigation++;
    cancelHistoryOpen();
    loadHistory(null, historyState.offset + direction * historyState.limit);
  });
}

el["cancel-run"].addEventListener("click", () => {
  activeRun?.abort();
  el["cancel-run"].setAttribute("aria-disabled", "true");
  setRunStatus("Cancelling council calls…");
});
el["deliberate-btn"].addEventListener("click", async () => {
  if (activeRun) return;
  const prompt = el.prompt.value.trim();
  if (!prompt) { setStatus("Enter a question for the council."); el.prompt.focus(); return; }
  const councilors = selectedCouncilors();
  if (!councilors.length) {
    const refused = () => !el["auth-required"].hidden;
    // The councilors never loaded: the council was not running, for example.
    if (!state.providers.length && !refused()) {
      setStatus("Loading councilors…");
      try { await loadProviders(); } catch (error) { setStatus(error.message); }
      if (!state.providers.length && !refused()) return;
      if (selectedCouncilors().length) { setStatus("Councilors loaded. Press Convene to ask your question."); return; }
    }
    // Without the launch link there are no connections to show.
    if (refused()) { el["auth-required"].focus(); return; }
    const option = el["councilor-picks"].querySelector(".chip:not(:disabled)");
    if (option) {
      setStatus("Select at least one councilor below.");
      option.focus();
      return;
    }
    setStatus("Select at least one connected councilor.");
    drawerOpen(el["connections-drawer"], el["open-connections"]);
    return;
  }
  activeRun = new AbortController();
  // Assistive tools can press Convene without moving focus out of an earlier
  // result; focus found there when the run ends means it is being read.
  if (el.results.contains(document.activeElement)) el["deliberate-btn"].focus();
  const resultViews = state.resultViews;
  let reading = false;
  let drawnRun = null;
  // Runs saved to History can be opened there; the others exist only here.
  setWaitingRuns(waitingRuns.filter((run) => run.result.id == null));
  el["deliberate-btn"].setAttribute("aria-disabled", "true");
  el["deliberate-btn"].setAttribute("aria-busy", "true");
  el["cancel-run"].hidden = false;
  el["cancel-run"].removeAttribute("aria-disabled");
  el.progress.hidden = false;
  el["progress-seats"].replaceChildren();
  const started = Date.now();
  const updateElapsed = () => { el.elapsed.textContent = `${Math.floor((Date.now() - started) / 1000)}s elapsed`; };
  updateElapsed();
  const timer = setInterval(updateElapsed, 1000);
  const seats = new Map();
  let finalData;
  setRunStatus("Convening council…");
  const progressEvent = (event) => {
    if (event.type === "error") throw new Error(event.error || "Deliberation failed");
    if (event.type === "result") { finalData = event.data; return; }
    const chair = event.type.startsWith("chair_");
    if (!chair && !event.type.startsWith("seat_")) return;
    const key = progressKey(event);
    let row = seats.get(key);
    if (!row) { row = document.createElement("li"); seats.set(key, row); el["progress-seats"].append(row); }
    const complete = event.type.endsWith("_complete");
    row.className = complete ? (event.error || event.reply?.error ? "failed" : "done") : "working";
    const role = !chair && typeof event.role === "string" && event.role ? ` · ${event.role}` : "";
    row.textContent = `${chair ? "Chair" : `Round ${(event.round_index || 0) + 1}`} · ${event.model || event.provider}${role} · ${complete ? (event.error || event.reply?.error ? "failed" : "complete") : "working…"}`;
    if (chair && !complete) setRunStatus("Council responses received. Chair is synthesizing…");
  };
  try {
    const response = await apiFetch("/api/deliberate/stream", {
      ...jsonOptions({ prompt, councilors: councilorRequest(councilors, state.roles), synthesize: el.synthesize.checked, chair_provider: state.chair_provider, chair_model: state.chair_model || null, effort: el.effort.value, rounds: el.debate.checked ? 2 : 1 }),
      signal: activeRun.signal,
      headers: { "Content-Type": "application/json", Accept: "application/x-ndjson" },
    });
    await readEvents(response, progressEvent);
    const saved = finalData.id != null;
    // An answered question can be replaced in the editor if History has it.
    if (saved) state.settledPrompt = prompt;
    // An earlier result that was opened during the run, or is being read, stays
    // on screen; swapping it for this one could pass the new verdict off as the
    // old question's. Hiding the progress list can scroll a tall window, so the
    // position is read first.
    reading = state.resultViews !== resultViews || historyState.openId !== null || readingResults();
    el.progress.hidden = true;
    const count = (finalData.replies || []).filter((reply) => !reply.error && reply.content).length;
    const summary = `${count} councilor${count === 1 ? "" : "s"} responded · ${Math.floor((Date.now() - started) / 1000)}s${saved ? "" : ". It was not saved to history."}`;
    const run = { result: finalData, summary };
    if (reading) setWaitingRuns([run, ...waitingRuns]);
    else {
      drawOver(finalData);
      drawnRun = run;
    }
    setStatus(reading ? `Your run finished: ${summary}` : summary);
  } catch (error) {
    finalData = null;
    reading = readingResults();
    const cancelled = activeRun.signal.aborted;
    setStatus(cancelled ? "Cancelled. Provider calls were stopped; usage already incurred may still be billed." : error.message || "Something went wrong");
    for (const row of seats.values()) {
      if (row.className !== "working") continue;
      row.className = "failed";
      row.textContent = row.textContent.replace(/working…$/, cancelled ? "cancelled" : "interrupted");
    }
  } finally {
    clearInterval(timer);
    const restoreFocus = document.activeElement === el["cancel-run"] || document.activeElement === el["deliberate-btn"]
      || (document.activeElement === document.body && !reading);
    activeRun = null;
    el["deliberate-btn"].removeAttribute("aria-disabled");
    el["deliberate-btn"].removeAttribute("aria-busy");
    el["cancel-run"].hidden = true;
    if (finalData && !reading && restoreFocus && !activeDrawer) {
      el.results.focus({ preventScroll: true });
      el.results.scrollIntoView({ block: "start" });
    } else {
      if (drawnRun && (drawnRun.result.id == null || activeDrawer === el["history-drawer"])) unseenRun = drawnRun;
      if (restoreFocus && !activeDrawer) el["deliberate-btn"].focus({ preventScroll: reading });
    }
  }
});
el.prompt.addEventListener("keydown", (event) => {
  if (!event.isComposing && (event.metaKey || event.ctrlKey) && event.key === "Enter") {
    event.preventDefault();
    el["deliberate-btn"].focus();
    el["deliberate-btn"].click();
  }
});

const savedEffort = storageGet(STORAGE_KEYS.effort);
if (savedEffort && [...el.effort.options].some((option) => option.value === savedEffort)) el.effort.value = savedEffort;
el.effort.addEventListener("change", () => storageSet(STORAGE_KEYS.effort, el.effort.value));
el.debate.checked = storageGet(STORAGE_KEYS.debate) === "1";
el.debate.addEventListener("change", () => storageSet(STORAGE_KEYS.debate, el.debate.checked ? "1" : "0"));
// On unless turned off here before: each verdict is one more paid call.
el.synthesize.checked = storageGet(STORAGE_KEYS.synthesize) !== "0";
el.synthesize.addEventListener("change", () => {
  storageSet(STORAGE_KEYS.synthesize, el.synthesize.checked ? "1" : "0");
  updateCouncilInfo();
});
if (storageGet(STORAGE_KEYS.compare) === "1") el["compare-toggle"].setAttribute("aria-pressed", "true");
el["roles-panel"].open = storageGet(STORAGE_KEYS.rolesOpen) === "1";
el["roles-panel"].addEventListener("toggle", () => storageSet(STORAGE_KEYS.rolesOpen, el["roles-panel"].open ? "1" : "0"));
const draft = takeDraft();
if (draft && !el.prompt.value) el.prompt.value = draft;
// Going Back from Google can restore this page as it was, question included,
// without running the lines above. The saved copy is then no longer needed.
window.addEventListener("pageshow", (event) => { if (event.persisted) takeDraft(); });
const launchToken = takeLaunchToken(window);
const params = new URLSearchParams(window.location.search);
if (params.has("connected") || params.has("google_error")) {
  state.signIn = params;
  window.history.replaceState({}, "", "/");
}
const openLaunchLink = (token) => adoptLaunchToken(token).then(() => loadProviders()).catch((error) => setStatus(error.message));
openLaunchLink(launchToken);
// Opening the launch link in this open tab changes only the fragment, which
// does not reload the page, so the token is taken from it here too.
window.addEventListener("hashchange", () => {
  const token = takeLaunchToken(window);
  if (token) openLaunchLink(token);
});
// A refused tab retries when another tab that opened the launch link saves a
// new token, and whenever the owner comes back to it: the council may be
// running again with the token this tab already holds, and opening that
// token's link in another tab changes nothing in storage.
const retryRefused = () => {
  if (!el["auth-required"].hidden && sessionToken()) loadProviders().catch((error) => setStatus(error.message));
};
window.addEventListener("storage", (event) => {
  if (event.key === STORAGE_KEYS.session && event.newValue) retryRefused();
  if (event.key === STORAGE_KEYS.selected) selectionChanged();
  if (event.key === STORAGE_KEYS.roles) rolesChanged();
});
window.addEventListener("focus", retryRefused);
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") retryRefused(); });
