# Security and privacy

## Report a problem privately

Use [GitHub private vulnerability reporting](https://github.com/c11hart/ai-agent-council-public/security/advisories/new) to contact the maintainers. Include the commit or version, operating system, Python and CLI versions, connection mode, expected behavior and a minimal example using fictional data.

Keep sensitive reports out of public issues. Remove credentials, launch links, authorization headers, chat transcripts and account identifiers from logs and screenshots. Never attach `.env` or the `data/` directory.

Security fixes target the latest code on `main`. Check for updates before reporting a problem with an older checkout.

## Use Council on a trusted computer

- Council is a single-user app that listens on loopback. Keep the server private. Avoid exposing it through a reverse proxy, tunnel, shared browser profile or port forward.
- Treat the launch link like a password. The browser remembers it for that address. Follow the [launch link instructions](README.md#launch-link) to rotate it after exposure.
- SQLite history stores prompts, roles and answers in plaintext. Council keeps 500 runs by default. Protect the data directory and its backups with your operating system's account and disk protections.
- The vault stores encrypted credentials. Its key is in the same directory. Anyone with both files can read those credentials. Reset keeps backups and history. Disconnecting a provider removes the local connection. To revoke access, use the provider's own account controls.

## Choose where your data goes

The providers you select receive the question and any role you assign them. Debate rounds share previous answers and roles with peers. The chair can send this material to a connected fallback provider outside the selected council. To limit recipients, select providers explicitly, choose one round and turn off chair synthesis. API clients should supply `councilors` explicitly. Omitting the list runs every configured default seat.

Treat output from a model as untrusted. Check any links or commands before using them.

## Subscription and OAuth connections

Subscription mode launches local vendor programs that can read their own login files. Council turns off their file attachments, personal instructions and skills where the vendor allows it, so an `@path` in a question or in another model's answer does not add that file to the prompt. Use trusted executables and private home and cache directories. Avoid groups that grant other users write access to those paths. The workspace checks permit group-writable ancestors.

Google's Antigravity CLI uses a writable temporary workspace and receives the transcript through process arguments. Other local users may be able to see it. Use the Gemini API for sensitive prompts. Google OAuth requests offline access and the Google Cloud platform scope. Review the requested permissions before connecting.
