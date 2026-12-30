# Human Academic & Policy Writing Craft, Stylometric Targets, and Citation Standards

This reference summarizes the empirical stylometric properties measured across our clean human reference corpus (4,500 Wikipedia paragraphs + 1,813 pre-2022 research-paper paragraphs) and establishes practical drafting standards for reports, journal manuscripts, and technical briefs in any domain.

---

## 1. Empirical Human Stylometric Benchmarks (Pre-2022 Research Papers)

When drafting or editing narrative prose, stay close to these measured human distributions:

| Stylometric Dimension | Pre-2022 Human Papers (Median / Mean) | Practical Drafting Target |
|---|---|---|
| **Paragraph length (`n_words`)** | `110` / `122` words | **90 to 145 words** per paragraph (vary naturally between 70 and 165 words; break 200+ word walls into two focused paragraphs) |
| **Sentence length (`mean_sent_len`)** | `24.3` / `25.6` words | Average 18 to 26 words, mixing crisp 8 to 14 word statements with 24 to 32 word analytical sentences |
| **Sentence burstiness (`cv_sent_len`)** | `0.41` / `0.41` | Target **`0.32` to `0.55`** (high variation between short and long sentences) |
| **Parentheses (`paren_per_1k`)** | `12.1` / `16.9` per 1k words | **1 to 2 parentheses per paragraph max** (~8 to 20 per 1k words); never stuff 6+ parenthetical data dumps into one paragraph |
| **Semicolons (`semicolon_per_1k`)** | `0.0` / `2.0` per 1k words | Use sparingly (0 to 1 across several paragraphs); prefer full stops |
| **Commas per sentence (`comma_per_sent`)** | `1.00` / `1.33` | Keep clauses clean and direct; split breathless 4-comma sentences |
| **Em dashes (`em_dash_per_1k`)** | `0.0` | **Strict `0.0`** |
| **Inline bold in prose** | `0.0` | **Strict `0.0`** |
| **Mid-essay bullet items** | `0.0` | **Strict `0.0`** |

---

## 2. Voice, Tonality, and Narrative Architecture

1. **Lead with concrete subjects and direct verbs.** Name the actor, policy, molecule, institution, or metric as the grammatical subject (`"Central banks raised reserve requirements"` rather than `"There was a notable increase in reserve requirements implemented by central banks"`).
2. **One clear analytical claim per paragraph.** Open with a plain topic sentence, present the verified evidence or calculation cleanly, and close without adding a generic `"highlighting the broader importance"` tail.
3. **Avoid synthetic excitement or salesmanship.** Let verified numbers carry the weight. Delete empty intensifiers (`dramatically`, `profoundly`, `strikingly`, `remarkably`, `unprecedented`).
4. **Keep Conclusions short and forward-looking.** Real human papers and senior policy briefs end with one tight synthesis paragraph (100 to 160 words) stating the core mechanism and decision implication, rather than mechanically repeating every statistic from the Abstract and Results.
5. **Respect spelling consistency.** Pick either American English (`modeling`, `analyze`, `percent`, `color`) or British English (`modelling`, `analyse`, `per cent`/`%`, `colour`) matching the target venue, and hold it uniform across prose, tables, and chart labels (preserving exact original spelling inside cited Reference titles).

---

## 3. Venue-Matched Citation Style Selector

Match the citation system to the target publication or audience (never mix styles within one document, and never place em dashes inside Reference titles; use colons for subtitles):

| Target Venue / Audience | Required Citation Style | In-Text Format | Reference List Ordering & Format |
|---|---|---|---|
| **Nature Portfolio / Science / Lancet / Medical** | **Nature Numbered Superscript** | `<sup>1</sup>`, `<sup>2,3</sup>`, `<sup>4&ndash;6</sup>` after punctuation | Numbered `1.`, `2.` strictly in order of first appearance (use a programmatic sequential citation manager in Python so numbers never drift) |
| **IEEE / Engineering / Grid / Computing** | **IEEE Bracketed Numbered** | `[1]`, `[2]`, `[3]&ndash;[5]` before punctuation | Numbered `[1]`, `[2]` strictly in order of first appearance |
| **Economics / Finance / Elsevier / Springer** | **Elsevier / Harvard Author-Date** | `(Smith and Jones, 2024)` or `(World Bank, 2025a)` | Alphabetical by first author surname; compact clean journal/publisher formatting |
| **Multilateral Policy / Development / Social Science** | **APA 7th Edition Author-Date** | `(Organisation, 2025)` or `(Author et al., 2024)` | Alphabetical by first author surname; sentence-case italicized book/report titles |
| **Law / History / Humanities / Long-Form Policy** | **Chicago Notes & Bibliography** | Superscript footnotes or `(Author Year, p. X)` | Alphabetical Bibliography matching footnotes 1-to-1 |

**Rule for Author-Date styles:** Keep in-text citations compact so parenthetical density stays low (`paren_per_1k` moderate). Do not repeat `(Author, 2025, p. 4)` five times in one paragraph when one clean citation at the end of the attributed claim suffices, and place detailed page pinpoints cleanly in tables or source notes where appropriate.

---

## 4. Analytical Integrity & Attribution Rules

- **Explicit `Author's computation` labels:** Every derived metric, modelled output, custom ratio, calculated table, and chart based on your own calculations MUST be explicitly labelled `"Author's computation"` (or `"Authors' computation"` for multi-author works) in prose, table captions/notes, and figure captions. Never blend primary reported statistics and derived estimates without distinguishing them.
- **Programmatic numeric synchronization:** Whenever numbers come from a model or dataset (`model_results.json`, CSV, Excel), bind them programmatically into the manuscript generator using standard `Decimal.ROUND_HALF_UP` rounding so prose, tables, and charts never drift out of sync.
- **Exact source verification:** Verify author names, publication years, titles, and page numbers directly against primary PDFs before finalizing the References section.
