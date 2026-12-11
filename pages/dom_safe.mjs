// Shared, dependency-free DOM / URL safety helpers for the GitHub Pages bundle.
// Kept tiny and synchronous so it can be unit-tested under plain `node --test`
// without a browser, DOM shim, or network access (CPU-only, deterministic).
//
// These helpers are the single source of truth for:
//   - escaping untrusted strings before they are ever concatenated into markup,
//   - stripping control / bidi / zero-width characters that spoof display order,
//   - validating that a URL is a real https URL on an allow-listed host,
//   - validating that a GitHub issue-compose URL points at the expected repo.

const HTML_ESCAPES = Object.freeze({
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
});

/**
 * Escape a value for safe interpolation into HTML text or a double/single
 * quoted attribute. Always returns a string; null/undefined become ''.
 */
export function escapeHtml(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, (c) => HTML_ESCAPES[c]);
}

// C0/C1 controls, bidi overrides/isolates, LTR/RTL marks, zero-width and BOM.
// `<` / `>` are included so a value can never smuggle a tag even if a caller
// mistakenly routes it through innerHTML instead of textContent.
const DANGEROUS_DISPLAY_RE =
  /[\u0000-\u001f\u007f-\u009f\u061c\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff<>]/g;

/**
 * Sanitize a display-only string (player name, model label, error message).
 * Strips control/bidi/zero-width characters and angle brackets, collapses
 * whitespace, trims, and caps the length. Output is safe for textContent and,
 * defensively, for escaped HTML interpolation.
 */
export function sanitizeDisplayText(value, maxLen = 64) {
  const limit = Number.isFinite(Number(maxLen)) ? Math.max(0, Math.trunc(Number(maxLen))) : 64;
  return String(value == null ? '' : value)
    .replace(DANGEROUS_DISPLAY_RE, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, limit);
}

/**
 * Return a normalized absolute URL only if it uses one of `protocols` and its
 * hostname is in `hosts` (exact match or a subdomain of a listed host).
 * Rejects protocol-relative, credentialed, javascript:, data:, and blob: URLs.
 * Returns null when the candidate is not safe to navigate to / fetch from.
 */
export function safeExternalUrl(candidate, { protocols = ['https:'], hosts = [] } = {}) {
  const raw = String(candidate == null ? '' : candidate).trim();
  if (!raw) return null;
  let u;
  try {
    u = new URL(raw);
  } catch {
    return null;
  }
  if (!protocols.includes(u.protocol)) return null;
  if (u.username || u.password) return null;
  if (hosts.length) {
    const host = u.hostname.toLowerCase();
    const allowed = hosts.some((h) => {
      const want = String(h || '').toLowerCase();
      return want !== '' && (host === want || host.endsWith('.' + want));
    });
    if (!allowed) return null;
  }
  return u.toString();
}

// GitHub owner (alnum + hyphen) / repo (alnum + . _ -). No slashes, spaces,
// query fragments, or unicode confusables can survive this.
const GITHUB_REPO_RE = /^[A-Za-z0-9][A-Za-z0-9-]*\/[A-Za-z0-9._-]+$/;
const ISSUE_QUERY_KEYS = new Set([
  'labels',
  'title',
  'body',
  'template',
  'assignees',
  'milestone',
  'projects',
]);

/** True only for a plain https://github.com/<owner>/<repo>/issues/new URL. */
export function isSafeIssueUrl(url, repo) {
  const raw = String(url == null ? '' : url).trim();
  const repoStr = String(repo == null ? '' : repo).trim();
  if (!raw || !GITHUB_REPO_RE.test(repoStr)) return false;
  let u;
  try {
    u = new URL(raw);
  } catch {
    return false;
  }
  if (u.protocol !== 'https:') return false;
  if (u.hostname !== 'github.com' || u.port) return false;
  if (u.username || u.password) return false;
  if (u.pathname !== `/${repoStr}/issues/new`) return false;
  for (const key of u.searchParams.keys()) {
    if (!ISSUE_QUERY_KEYS.has(key)) return false;
  }
  return true;
}

export { GITHUB_REPO_RE };
