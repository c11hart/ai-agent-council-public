// Locally bundled CommonMark parser; no CDN or external image requests.
// Raw HTML is disabled rather than sanitized after insertion. Only safe parser
// renderers produce markup, and URLs must be explicit HTTP(S) destinations.
import MarkdownIt from "./vendor/markdown-it-15.1.0.mjs";

// Nesting is bounded because parse time grows with depth. At the limit
// markdown-it silently skips the rest of the container's lines (for a list,
// the rest of the reply), so a reply that reaches it is shown as plain text.
const MAX_NESTING = 40;
const markdown = new MarkdownIt({ html: false, linkify: false, maxNesting: MAX_NESTING });
const validateLink = markdown.validateLink.bind(markdown);
markdown.validateLink = (url) => /^https?:\/\//i.test(url) && validateLink(url);
markdown.renderer.rules.image = (tokens, index) =>
  markdown.utils.escapeHtml(tokens[index].content || "[image]");
markdown.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
  tokens[index].attrSet("target", "_blank");
  tokens[index].attrSet("rel", "noopener noreferrer");
  return renderer.renderToken(tokens, index, options);
};
// Table alignment must use stylesheet classes under the app's strict CSP.
for (const type of ["th_open", "td_open"]) {
  markdown.renderer.rules[type] = (tokens, index, options, env, renderer) => {
    const token = tokens[index];
    const alignment = token.attrGet("style")?.match(/^text-align:(left|center|right)$/)?.[1];
    const styleIndex = token.attrIndex("style");
    if (styleIndex >= 0) token.attrs.splice(styleIndex, 1);
    if (alignment) token.attrJoin("class", `align-${alignment}`);
    return renderer.renderToken(tokens, index, options);
  };
}
markdown.renderer.rules.table_open = () => '<div class="table-scroll" tabindex="0" role="region" aria-label="Table"><table>\n';
markdown.renderer.rules.table_close = () => "</table></div>\n";

function plainResponse(notice, text) {
  return `<p class="notice">${notice}</p><pre class="plain-response">${markdown.utils.escapeHtml(text)}</pre>`;
}

// Block levels change only through opening and closing tokens. The last
// opening level below the cap is where the parser can start omitting text.
function reachedLimit(tokens) {
  return tokens.some((token) => token.nesting === 1 && token.level >= MAX_NESTING - 1);
}

export function renderMarkdown(src) {
  const text = String(src || "");
  // Bound expensive parsing of adversarial or unexpectedly large output while
  // retaining every character for reading/copying. No silent truncation.
  if (text.length > 200_000) return plainResponse("Large response shown as plain text.", text);
  const nested = "Deeply nested response shown as plain text.";
  // For long replies, avoid parsing thousands of continuation lines at every
  // quote/list level if the opening line alone already reaches the cap. Use
  // the same parser for this bounded check so indented code stays code.
  if (text.length > 32_768) {
    const end = text.indexOf("\n");
    if (end >= MAX_NESTING - 1 && end <= 2048 && reachedLimit(markdown.parse(text.slice(0, end), {}))) {
      return plainResponse(nested, text);
    }
  }
  const env = {};
  const tokens = markdown.parse(text, env);
  if (reachedLimit(tokens)) return plainResponse(nested, text);
  return markdown.renderer.render(tokens, markdown.options, env);
}
