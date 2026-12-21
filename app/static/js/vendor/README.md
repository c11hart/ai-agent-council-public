# Vendored Markdown parser

`markdown-it-15.1.0.mjs` is the unmodified standalone browser ESM build from
[markdown-it 15.1.0](https://github.com/markdown-it/markdown-it/releases/tag/15.1.0),
licensed under MIT.

The [npm archive](https://registry.npmjs.org/markdown-it/-/markdown-it-15.1.0.tgz)
contains the bundle at `package/dist/browser/markdown-it.esm.min.mjs`. Its
registry signature and SHA-512 integrity were verified before extraction.

Archive integrity (npm SRI)
`sha512-E6taz2PK9J4gjjLUWLEbUO3l6wnlxUMY4rD221N9SQgusthhVyumVewMFdH+qSnIvD6y4Gq5pcEpIhUCeVnsCQ==`

SHA-256 of the vendored `markdown-it-15.1.0.mjs`
`45590c82572dd1b837ea5bf8770f016890549e1c57ff906d3b70bea687389541`

## Bundled third-party code

The browser build includes the following packages and runtime helpers.
For mdurl, entities, uc.micro, linkify-it and punycode.js, the original files
in the archive's source map matched the listed npm releases byte for byte.
The version shown identifies a matching release where multiple versions
could contain identical source files.

| Package | Version | License | Used for | License text |
| --- | --- | --- | --- | --- |
| markdown-it | 15.1.0 | MIT | Parser, renderer and presets | `markdown-it-LICENSE.txt` |
| mdurl | 2.1.0 | MIT | Link encoding, decoding and parsing | `mdurl-LICENSE.txt` |
| entities | 8.1.0 | BSD-2-Clause | HTML entity decoding | `entities-LICENSE.txt` |
| uc.micro | 3.0.0 | MIT | Unicode character classes | `uc.micro-LICENSE.txt` |
| linkify-it | 6.1.2 | MIT | The parser's link detection engine, disabled in the app | `linkify-it-LICENSE.txt` |
| punycode.js | 2.3.1 | MIT | Link host name normalization | `punycode.js-LICENSE.txt` |
| @oxc-project/runtime | 0.161.0 | MIT | Babel runtime helpers for class fields | `oxc-runtime-LICENSE.txt` |
| rolldown runtime | Not recorded | MIT | Module namespace helper | `rolldown-LICENSE.txt` |

The bundle's path comments identify the Oxc helper version and the Rolldown
runtime. The Oxc notice comes from the runtime package's `LICENSE` for the
Babel helpers it ships. The Rolldown notice matches the license in the
1.4.0 npm release. The bundle omits the exact Rolldown version.

## Updating

Verify the pinned npm archive's signature and integrity. Copy the browser ESM
bundle and license, check the source map and runtime comments, and compare each
inlined package's notice with its upstream license. Update the import in
`../markdown.js`, the filename and package checks in `tests/test_docs.py`, and
the table and hashes above. Run `node --test tests/*.mjs` and
`python -m unittest tests.test_docs`.

The app disables raw HTML, external images and non-HTTP(S) links. The browser
loads the parser locally.
