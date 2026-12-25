# AI Agent Council

Compare answers from OpenAI, Anthropic, Google Gemini and Grok side by side. Give each model a role, let them challenge one another, then ask a chair to summarize the agreement, dissent and recommendation.

Council runs on your computer. The providers you use receive your prompts and may charge for requests. Debate and synthesis can share answers across providers. Read [Security and data handling](SECURITY.md) before using confidential material.

## Quick start

Requires **Python 3.11 or newer**. Subscription integrations additionally need the corresponding vendor CLI installed and signed in locally. The CLI runner targets macOS and Linux.

```bash
git clone https://github.com/c11hart/ai-agent-council-public.git
cd ai-agent-council-public
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
cp .env.example .env
python -m app.main
```

Once the server holds its port, it prints a launch link:

```text
AI Agent Council: listening on http://127.0.0.1:8765 and http://[::1]:8765
AI Agent Council: open http://127.0.0.1:8765/#token=...
```

Open that link, connect providers in **Connections**, choose councilors and click **Convene**. The page saves the link's token in this browser's storage for that address and drops it from the address bar, so later visits to [http://127.0.0.1:8765](http://127.0.0.1:8765) work directly. Without a saved token the page shows a banner asking for the link; opening the link in that tab, or in another tab of the same browser, signs it in. This is a single-user local application: use a loopback host. See [Launch link](#launch-link) for how the token is stored and rotated.

`requirements.lock` pins the tested runtime dependencies. `requirements.txt` records supported version ranges; dependency upgrades should regenerate the lock and pass the full verification suite. The tested SDK major lines are OpenAI 2.x, Anthropic 0.x and Google GenAI 2.x.

## Deliberation

- **Councilors** groups models by provider. Select up to one per provider and click a selected model again to leave that provider out. The available count includes models with a saved connection. Your account determines access to each model. Use **Connect** on a provider to open its setup options.
- **Convene** runs the question with the selected councilors. You can also press Command+Enter on Mac or Ctrl+Enter on other keyboards in the question editor. Expand the editor for long prompts. With **Chair synthesis** enabled, the preferred chair appears beneath the editor. This browser remembers your model choices, effort, debate, chair synthesis and light or dark theme. Open tabs share the model choices.
- The built-in picker offers fourteen models. Ten are default API seats. An API request that **omits `councilors` runs every configured seat**, including several models from one provider. An explicit list follows the one-model-per-provider rule. If `COUNCILORS` is blank, the UI and API use one default seat per provider.
- Debate lets councilors review peers' answers and revise their own. The API supports one to three rounds. Results preserve every round, the original question, truncation warnings and persistence errors. The chair sees the latest successful answer from each seat, including an earlier answer if the final call failed.
- Each councilor seat can have an optional role, such as *Devil's advocate* or *Security reviewer*. Enter one line of up to 300 Unicode code points after whitespace is collapsed. Peers see each other's roles in debate rounds, and the chair sees each role when weighing the answers. The chair has no role. Results and history show each reply's role. This browser remembers roles per seat (provider and model) across tabs. `COUNCILORS` has no role syntax, so an API request that omits `councilors` runs without roles. Roles travel with the question. Claude and Codex subscription calls keep roles off their command lines. Antigravity receives its whole prompt, roles included, through process arguments.
- The verdict uses Consensus, Disagreements, Dissents, Recommendation and Confidence sections. The default chair is GPT-6.3 Astra. If the preferred chair is not connected or its call fails, the chair falls back through the connected providers in `CHAIR_FALLBACK_ORDER`, then the councilors that answered, each using its provider's own default model. A configured chair model the account cannot use (not found or no access) is first retried on its provider's default model. A fallback verdict names the model that wrote it and says whether that model sits on the council. If every connected chair fails, the verdict shows the error of the first chair tried (the configured chair, when connected) and lists the other attempts' errors.
- API token counts and estimated costs include available usage for failed calls. Estimates use the served model: a dated snapshot ID such as `gpt-6-sol-2026-08-06` is priced as its alias, and a served model with no known price uses the requested model's rate. The current catalog applies long-context rates to the full request above 100,000 input tokens for Haiku 5.5, above 272,000 for GPT-6 models and from 200,000 for Grok 4.7. When an Anthropic model declines and another one answers, each model's billed tokens are priced at its own rate, and a refusal whose billing is unclear flags the estimate. Estimates exclude cache discounts. Council turns off cache writes on GPT-5.6 and later and on Gemini 4, where they cost 1.25 times the input rate (Gemini from January 12, 2027). Most council prompts are sent once, so the extra charge would rarely pay off. A debate over a very long question can cost more this way, because each round resends the question at the full rate. Older models use standard rates. A flat rate in `data/pricing.json` overrides both tiers. Unknown usage is unpriced; interrupted calls keep any observed counts and flag estimates that may omit further usage. CLI usage draws on the vendor's own billing arrangement and is marked as subscription rather than an API charge. CLIs report no token counts, so a run's token totals cover its API seats only, and the results say so when subscription seats took part.
- Replies support Markdown tables, nested lists, blockquotes and fenced code; raw HTML and remote images are disabled, and only explicit http(s) addresses become links. A reply over 200,000 characters, or nested deeper than the renderer allows (about 20 list levels), is shown in full as plain text. Compare shows answers side by side. Assets are bundled locally, without font/CDN requests.
- History keeps the newest `HISTORY_MAX_ROWS` runs (500 by default), with pagination for older retained runs. A failed save leaves the result visible so it can still be copied. Opening a past run keeps a question you have not sent yet in the editor, with **Use this question** to replace it. If your run finishes while you read an earlier result, **View result** opens it. The same button brings back a result that could not be saved, if another one replaced it before you saw it. The live view shows elapsed time and per-seat progress; Cancel stops pending provider work.
- The app retries confirmed connection setup failures, HTTP 429 and selected server errors within a bounded timeout. It stops after a timeout, an interrupted request or a corrupt response to avoid repeating paid inference. `REQUEST_TIMEOUT_SECONDS` bounds each provider call including retries; `DELIBERATION_TIMEOUT_SECONDS` caps the whole run (900 seconds by default). A retry wait that would run past either limit is not started; the provider's own error, such as its rate limit, is reported instead. If the whole-run limit is reached before synthesis, no chair is called and the verdict says the time ran out. At most `CLI_MAX_CONCURRENCY` subscription CLI calls (4 by default) run at once; a call's request timeout starts when its CLI process starts, so time spent waiting for a free slot counts only against the whole-run limit. **Test** in Connections sends a short real preflight request to the provider's default model shown on its card (Antigravity uses `GOOGLE_CLI_MODEL` or its own default), not to the councilor chosen in the picker, and can incur usage; a successful test names the model that answered.

## Connections and local security

**API keys:** connect OpenAI, Anthropic, Google or xAI in the UI. Google also supports OAuth using Cloud-project API quota and billing; this does not use a Gemini consumer subscription.

Council sends API keys and prompts only to each vendor's own address. It ignores vendor settings exported for other tools, such as `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL` or `GOOGLE_GENAI_USE_VERTEXAI`. Keys with spaces, line breaks or characters that no key uses are refused when you save them, and errors shown or saved to history have the connection's credentials removed.

**Subscription CLIs** require a local installation and a signed-in account. Choosing **Use subscription (CLI)** checks the executable and required options locally before replacing an existing connection. A failed check leaves that connection intact. Use **Test** for a real provider request.

- Anthropic: `claude`, signed into Claude Code. Calls disable tools, project settings, MCP configuration, slash commands, instruction-file loading, file attachments and session persistence. An `@path` in the question or in another model's answer stays plain text. Safe mode is enabled when the installed version supports it. The council's instructions are passed with `--system-prompt`, replacing Claude Code's default coding-assistant prompt.
- OpenAI: `codex login`, then `codex exec`. Calls use a read-only sandbox, turn off web search and project instruction files (`AGENTS.md`), ignore user configuration and rules, and reject unrecognized configuration. Each call turns off the shell tool and, when the installed Codex lists them in `codex features list`, the feature switches for sub-agents, goals, apps/connectors, plugins, hooks, browser and computer use, image generation, memories and permission requests. Each call gets an empty home folder that holds only a link to your Codex login, so your personal `AGENTS.md`, skills and configuration stay out of the council, and refreshed tokens are still saved to `~/.codex/auth.json`. A login that Codex keeps in the system keychain is not available there: set `cli_auth_credentials_store = "file"` in `~/.codex/config.toml` and run `codex login` again. A Codex installed through Volta, asdf, mise or proto still finds its own program folder. Codex versions that cannot disable the shell tool are rejected with an upgrade/API-mode hint. Newer CLIs can also disable image viewing. Codex 0.144.4 lacks that switch. GPT-6.1 Terra requires [Codex CLI 0.159.0 or newer](https://developers.openai.com/codex/models). The council's instructions are passed as Codex developer instructions (`-c developer_instructions=...`), so they rank above the conversation; Codex's own base prompt still applies.
- Google: sign into Antigravity (`agy`). Set `GOOGLE_CLI_MODEL` to an ID reported by `agy models`, or leave blank for the CLI default. Its catalog differs from the Gemini API. Antigravity's plan/sandbox flags do **not** make its workspace read-only; each call receives a private disposable folder, and slash commands are disabled. The installed CLI must list `--disable-slash-commands` in `agy --help`; older versions are rejected with an upgrade/API-mode hint. The CLI currently receives its prompt through process arguments, so another local user may be able to inspect it; oversized prompts are rejected with an actionable error. Antigravity has no system-prompt option, so the council's instructions travel inside that prompt as labelled system records.
- Grok: API key only.

CLI subprocesses receive an environment allowlist, excluding provider API keys, access-token overrides, proxy overrides and injection settings. Every invocation gets its own mode-0700 working folder, removed afterward, inside a private per-user cache folder: `~/Library/Caches/ai-agent-council/cli-work` on macOS, or `$XDG_CACHE_HOME/ai-agent-council/cli-work` (default `~/.cache/...`) on Linux. This keeps CLI working folders out of the project, the data directory, the inherited `TMPDIR` and shared folders such as `/tmp`, where another local user could plant project files. Council requires a private workspace outside the project and data directories. It rejects symlinks and group or world write access on the workspace directories. It checks each ancestor for world write access and requires that you or root own it. Some ancestors may allow writes by a group, so use a home and cache directory whose groups you trust. Vendor login files remain available for subscription authentication. A compromised account or CLI installation remains outside this local isolation boundary. Vendor eligibility, billing and usage limits are determined by the vendor.

Credentials are encrypted in `data/credentials.vault`, with a separate Fernet key in `data/vault.key`; both are private files and git-ignored. Back up the vault and key together. If an existing vault's key is lost, the app refuses to replace it silently; restore the matching key, or choose **Reset saved connections** in Connections and reconnect providers. An empty or damaged `vault.key` with no saved vault protects nothing, so the next connection moves it to a `vault.key.backup-*` file and creates a new key. Reset requires confirmation, keeps backups of the vault files, and preserves history. History and the data directory also use private permissions.

### Launch link

Any account on this machine can connect to a loopback port, and the Host and Origin checks stop only web pages on other sites. Every `/api/*` and `/auth/*` route therefore also requires the launch token: the page proves that it holds the token without sending it, and scripts send it as an `Authorization: Bearer` header. Only the page shell and `/static/` assets, which hold no data, and the challenge the page asks for before each request (`GET /auth/challenge`), which is useless without the token, load without it, and so does the Google OAuth callback, which instead needs the single-use sign-in state that only a token-bearing **Sign in with Google** creates. Another local account that cannot see your terminal or your data folder gets `401` and cannot read history, change or reset connections, start a Google sign-in, or spend your API or subscription credits.

The token is kept in `data/launch.token`, a private (0600) git-ignored file, and reused on every start, so the printed link and the browser's saved token keep working across restarts. A missing, empty or damaged token file is replaced at startup. The link carries the token after `#`, which browsers never send to the server, so it stays out of request lines and the access log. The page keeps it in the browser's local storage for the link's origin, which includes the port, and the app sets no cookies. Browsers send cookies to every port on a host, so a cookie would also reach a listener another account runs on `127.0.0.1`, which any website can redirect your browser to; the saved token does not. A link whose token the server rejects does not replace a working one.

If an open tab loses access to its launch token, it asks for the launch link and blocks requests locally. The page never sends the token itself. While the council is stopped, by Ctrl-C, a crash or a closed terminal, another account can listen on its port, and an open council tab would send that listener its next request. So before each request the page sends a random value to `GET /auth/challenge`. The council answers with a single-use challenge and an HMAC of the token over both values and the page's address, which only a server that holds the token can produce. If the answer does not check out, the page sends nothing more and shows a banner instead: a listener receives only that random value, never the token, a request body such as an API key you type, or anything it could use later. Otherwise the page signs that one request (the challenge, method, path, query and address) with an HMAC of the token. The council accepts each challenge once, within a minute and only in the process that issued it, and only on a request that reached the address and port the page names, so a listener that relays a tab's requests to a council on another port or loopback address gains nothing either. The page works at `localhost` only when the council holds both addresses that name reaches, which `python -m app.main` ensures. Once the council runs on its port again, an open tab works again without the link; one that shows the banner tries again when you return to it. Run one server process: each process issues its own challenges.

`python -m app.main` binds its port before it prints the link, so the link never names a port that another process holds: if the port is taken, the council exits with an error, prints no link and creates no token. An address that already answers counts as taken, because macOS would otherwise let the council bind over your own process listening on all interfaces. When `COUNCIL_HOST` is `127.0.0.1`, `::1` or `localhost`, the council listens on both `127.0.0.1` and `::1`, because browsers and curl try `::1` first for `localhost` and would otherwise reach another account's listener there; if either address is taken, the council does not start. A machine without IPv6 loopback has no `::1` for anyone to take, so there it listens on `127.0.0.1` alone. `localhost` and `127.0.0.1` are still separate origins, each with its own saved token, so keep using the address of the printed link. Other launchers, such as `uvicorn app.main:create_app --factory`, build the app before they bind a port of their own choosing and listen on one address family only, so the app prints no link under them: open the address they serve, such as `http://127.0.0.1:8000` and not `localhost`, followed by `/#token=` and the contents of `data/launch.token`.

To rotate the token, for example after sharing the link by mistake, stop the server, delete `data/launch.token`, start it again and open the new link, in a new tab or in one that is already open. The old token stops working; a tab still using it shows a banner until the new link is opened there or in another tab of the same browser, and then works again without a reload. A process running as your own account can still read the token file, as it can the vault. While the council is stopped, another account could serve its own page at the council's address, and that page could read the saved token if you open, reload or follow a link to that address, including an old launch link. An open tab is safe as long as it is not reloaded: while the council is stopped it shows a banner and sends nothing. If the council ever fails to start because its port is taken, assume a page there may have read the token, and that the browser may keep that page: the listener can have it cached for as long as it likes, or install a service worker, and the browser then shows it in place of the council's page whenever that address is opened, even once the council runs there again, so it would also read the token of the next link opened there. Rotating the token alone therefore does not help. Rotate it and start the council on another `COUNCIL_PORT`, a new origin with no cached pages, saved data or service workers (a Google OAuth client then needs that port's redirect URI). To keep the port instead, clear the browser's cached files and that address's site data before opening the new link.

## Google OAuth setup

1. Create a Google Cloud project and enable the Generative Language API.
2. Configure its OAuth consent screen and create an OAuth client of type **Web application**.
3. Register the redirect URI matching the app's host and port, normally `http://127.0.0.1:8765/auth/google/callback`.
4. Set `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` and `GOOGLE_CLOUD_PROJECT` in `.env`.
5. Restart and choose **Sign in with Google** in Connections.

The redirect URI derives from `COUNCIL_HOST` and `COUNCIL_PORT` unless `GOOGLE_REDIRECT_URI` is explicitly set. An explicit URI should use the launch link's host: with `localhost` while the link uses `127.0.0.1`, the sign-in still completes, but it returns to a `localhost` page, which has no saved token and asks for the launch link. Legacy `HOST` and `PORT` also work, but are used only when the matching `COUNCIL_*` name is set in neither the environment nor `.env`, so an exported `HOST` or `PORT` cannot override `.env`. After a restart, OAuth requests use the current `GOOGLE_CLOUD_PROJECT` for `x-goog-user-project`. The project saved at sign-in is a fallback when that setting is empty. Concurrent seats share a token refresh, and the app saves rotated tokens before requesting answers.

If a sign-in is cancelled or fails, you return to Connections with the reason, and the terminal shows any detail Google gave. A question you had typed is still in the editor. Signing in leaves the page, so the app asks first if a council is running. If Google later rejects the saved sign-in, the seat's error asks you to reconnect.

Replacing or disconnecting Google, or resetting saved connections, invalidates pending Google sign-ins so a delayed callback cannot restore an older connection.

## Models and effort

Leave `COUNCILORS` unset to follow the built-in catalog. The first model in each row is the provider default. You can select any listed model in the picker or pass it explicitly to the API.

| Provider | Seats used when the API omits `councilors` | Additional choices |
| --- | --- | --- |
| [Anthropic](https://platform.claude.com/docs/en/models/overview) | `claude-opus-5-5`, `claude-fable-5-2`, `claude-sonnet-5-5` | `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5` |
| [OpenAI](https://developers.openai.com/api/docs/models) | `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna`, `gpt-6.3-astra` | |
| [Google](https://aistudio.google.com/docs/models) | `gemini-4-carbon`, `gemini-4-hydrogen` | `gemini-4-neon` |
| [Grok](https://docs.grok.com/developers/models) | `grok-4.7` | |

**Upgrading an existing installation** — If you copied an older `.env.example`, comment out `COUNCILORS` and any old `*_MODEL` pins you want to update, then restart the server. A custom `COUNCILORS` list of comma-separated `provider:model` pairs replaces the picker and the default API seats. The picker moves saved selections and roles to each replacement model unless the old model is still configured. Older labels and prices remain available for custom lists and history.

`OPENAI_MODEL`, `ANTHROPIC_MODEL`, `GOOGLE_MODEL` and `GROK_MODEL` set the defaults for omitted model IDs and fallback chairs. A blank value keeps the built-in default. With `CHAIR_PROVIDER=openai`, leaving `CHAIR_MODEL` unset selects GPT-6.3 Astra. A blank `CHAIR_MODEL=` follows the provider default, initially GPT-6.2 Sol. Other providers use their own defaults unless you specify a chair model.

Model access depends on your account. [Gemini 4 Carbon and Neon require a paid API tier](https://aistudio.google.com/docs/pricing). Choose Hydrogen for free-tier use where available. Claude Opus 5.6 requires 30-day data retention on your Anthropic organization, so it is an additional choice rather than the default. Anthropic API requests to Opus 5.x, Fable, Mythos, Sonnet 5.5 and Sonnet 5.6 opt into Anthropic's server-side refusal fallback. The app attributes each fallback answer to the model that served it.

The UI selects `high` effort by default. Explicit API effort applies to councilors and chair; omitting it uses each provider's configured default:

| Effort | Anthropic | OpenAI | Gemini API | Grok |
| --- | --- | --- | --- | --- |
| Low | `low` | `low` | `low` | `low` |
| Medium | `medium` | `medium` | `medium` | `medium` |
| High | `high` | `high` | `high` | `high` |
| Max | `max` on capable models | `max` on GPT-5.6 and GPT-6.x, `xhigh` on older supported reasoning models | `xhigh` on Neon and Hydrogen, `high` on Carbon and Gemini 3 | `xhigh` on 4.6+, `high` on older models |

Capabilities are model-specific: models without adaptive thinking do not receive unsupported Anthropic controls. Claude and Codex subscription calls pass supported effort explicitly; Antigravity cannot apply the API thinking-level setting and reports that limitation. No temperature overrides are sent. Anthropic API requests stream internally to support longer reasoning responses.

`OPENAI_REASONING_EFFORT` is the fallback for direct OpenAI provider calls without an effort argument. The UI sends its selected effort and takes precedence over that setting; API clients can omit `effort` to use it.

## API sketch

Every route except the page shell, static assets, the page's challenge and the Google callback needs the launch token. A script running as your account can send it from the token file as a bearer header. A bearer header goes to whatever listens on the port, so send it only while the council is running. Keep the token itself off command lines: other accounts can read every process's arguments with `ps`. curl can read the header from a file instead; `printf` is a shell builtin, so here the token appears in no process's arguments (bash or zsh):

```bash
curl -H @<(printf 'Authorization: Bearer %s\n' "$(cat data/launch.token)") http://127.0.0.1:8765/api/history
```

- `GET /api/providers` — connection status, auth capabilities and picker choices. Each entry in `councilors` includes `default_seat`, which indicates whether the API runs it when you omit `councilors`.
- `POST /api/connections/api-key` — `{ provider, api_key, label? }`.
- `POST /api/connections/cli` — `{ provider }`.
- `DELETE /api/connections/{provider}` — disconnect.
- `POST /api/connections/reset` — `{ confirm: true }`; back up an unrecoverable vault and clear saved connections.
- `POST /auth/google/start` — begin Google OAuth; returns `{ authorization_url }` for the browser to open.
- `POST /api/preflight` — `{ provider, model? }`; sends a real short request to `model`, or to the provider's default model when it is omitted.
- `POST /api/deliberate` — `{ prompt, councilors?: [{provider, model?, role?}], synthesize?, chair_provider?, chair_model?, effort?: low|medium|high|max, rounds?: 1..3 }`. Omitting `councilors` runs all configured seats. A `role` has each whitespace run collapsed to one space; a blank role is none, and a role over 300 Unicode code points or with control characters is rejected. Each reply in the result carries its seat's `role` (or `null`).
- `POST /api/deliberate/stream` — the same request body, with NDJSON per-seat and per-chair-attempt progress and a final result; disconnecting cancels pending calls and lets their cleanup finish.
- `GET /api/history?limit=50&offset=0`, `GET /api/history/{id}`, `DELETE /api/history/{id}` — paginated retained history.
- `GET /auth/challenge?client=<32 random bytes, base64url>` — the page's per-request challenge, `{ nonce, proof }`; the page then sends `Authorization: Council <nonce>.<proof>`, an HMAC-SHA256 of the token over the request (see [Launch link](#launch-link)).

## Development and verification

```bash
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m ruff check app tests
python -m compileall -q app tests
python -m unittest discover -s tests -v
python -m pip check
node --test tests/*.mjs
```

Node.js 22.7 or newer (or 20.19 or newer on the 20.x line) is required only for frontend tests; CI uses Node 22. The tests import the app's `.js` ES modules, which earlier releases, including every 21.x release, load as CommonJS. GitHub Actions runs lint, Python regression tests and browser-independent frontend tests. Tests use fake credentials, explicit mock HTTP transports, isolated temporary configuration/data/home directories and a real-network guard. Fake CLI subprocesses, driven by the `codex features list` and `agy --help` output recorded in `tests/fixtures/`, verify exact security arguments, environment filtering, private workspace cleanup, and termination of parent and descendant processes on timeout or cancellation. No live provider credentials or paid calls are needed.

Runtime code is under `app/`: `auth/` contains vault and OAuth adapters, `providers/` contains API/CLI integrations, `council/` coordinates debate and synthesis, `api/` exposes routes, and `static/` plus `templates/` contain the local interface.

## License

AI Agent Council is available under the [MIT License](LICENSE). The bundled Markdown renderer and its dependencies retain their [third-party license notices](app/static/js/vendor/README.md). Provider names identify supported integrations. Each provider sets its own access terms and charges.
