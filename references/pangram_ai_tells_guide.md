# Pangram Labs AI-Writing Tells Reference & Elimination Playbook

This guide distills empirically measured AI-writing tells documented by Pangram Labs (Nov 2026, Dec 2026, and Aug 2026 studies) and translates them into zero-tolerance editorial rules for any subject domain.

---

## 1. Zero-Tolerance Hard Bans (Must Equal `0` Across the Entire Document)

### A. Zero Em Dashes Anywhere (10x AI Multiplier)
- **Forbidden tokens:** `—` (U+2014), `&mdash;`, `&#8212;`, and double-hyphen substitutes (` -- `).
- **Scope:** Zero tolerance everywhere in the document, including title, subtitle, abstract, running headers, page footers, narrative paragraphs, tables, captions, footnotes, and reference titles.
- **Human replacements:**
  - Use a **colon** before a direct explanation or summary (`"The gap comes from one mechanism: borrowing costs."`).
  - Use **commas** or **parentheses** sparingly for brief appositives (`"The bank raised its policy rate, then 14%, by 200 basis points."`).
  - **Split long sentences into two crisp sentences.** Most AI em dashes glue two separate ideas together; splitting them immediately improves rhythm and readability.

### B. Zero Inline Bolding in Narrative Prose (43x AI Multiplier)
- **Rule:** Never place `<strong>`, `<b>`, or `**bold**` inside running `<p>` narrative paragraphs (e.g., `"The audit revealed **three critical gaps**"` or `"- **Liquidity risk:** Firms hold..."`).
- **Where bold IS allowed:** Section headings (`h1`–`h4`), document title/metadata labels, table headers/total rows, and figure/table captions (`Figure 1.`, `Table 2.`).

### C. Zero Mid-Essay Bullet or Numbered Lists in Prose (9x AI Multiplier)
- **Rule:** Do not break narrative sections into `<ul>` or `<ol>` bullet dumps (especially bold lead-in bullets like `1. **First Priority:** ...`).
- **Human replacement:** Convert lists of findings, mechanisms, or policy recommendations into crisp, varied-length prose paragraphs (90 to 145 words each). If you truly need structured multi-column comparisons, use a clean black-and-white native HTML `<table>`.

### D. Zero Unusual Unicode or Math Shortcut Glyphs in Running Prose (48x to 940x Multipliers)
- **Forbidden in running prose:** `→`, `←`, `≈`, `≥`, `≤`, `─`, `⚠`, `✅`, `✔`, `🚀`, `❌`.
- **Human replacement:** Write plain English in narrative paragraphs: `"to"`, `"about"`, `"at least"`, `"up to"`, `"below"`, `"more than"`. Reserve mathematical operators (`≥`, `≤`, `±`, `×`, `−`) strictly for formal display equations and compact numeric table cells.

### E. Zero Banned Pangram AI-Slop Lexicon (12x to 45x Multipliers)
Eliminate every stem below from narrative prose (checked programmatically by `scripts/pangram_rules.py`):

| Category | Forbidden AI Words / Stems | Plain Human Substitutes |
|---|---|---|
| **Connectives & Adverbs** | `moreover`, `furthermore`, `additionally`, `notably`, `crucially`, `strikingly`, `profoundly`, `starkly`, `pivotally`, `seamlessly`, `meticulously`, `relentlessly`, `tirelessly`, `poignantly`, `vibrantly`, `vividly` | *(often delete completely)*, `also`, `in turn`, `still`, `by comparison`, `sharp`, `large`, `careful`, `steady` |
| **Inflated Verbs** | `delve`, `underscore`, `underpin`, `foster`, `harness`, `unleash`, `unlock`, `navigate`, `elevate`, `elucidate`, `embark`, `embody`, `embrace`, `empower`, `endeavor/endeavour`, `entwine`, `intertwine`, `exacerbate`, `exemplify`, `grapple`, `illuminate`, `resonate`, `reverberate`, `showcase`, `transcend`, `unravel`, `catalyse/catalyze` | `examine`, `confirm`, `support`, `encourage`, `use`, `release`, `open`, `manage`, `raise`, `explain`, `begin`, `adopt`, `allow`, `worsen`, `illustrate`, `show`, `display`, `prompt`, `speed up` |
| **Inflated Nouns & Metaphors** | `tapestry`, `kaleidoscope`, `symphony`, `landscape`, `realm`, `testament`, `facet`, `interplay`, `intricacy/intricacies`, `nuance`, `imperative`, `beacon`, `cornerstone`, `bedrock`, `linchpin`, `watershed`, `myriad`, `plethora`, `game-changer` | `mix`, `market`, `sector`, `field`, `evidence`, `part`, `link`, `detail`, `priority`, `base`, `turning point`, `many` |
| **Inflated Adjectives** | `paramount`, `pivotal`, `crucial`, `vital`, `compelling`, `transformative`, `groundbreaking`, `game-changing`, `multifaceted`, `intricate`, `meticulous`, `seamless`, `timeless`, `vibrant`, `stark`, `breathtaking`, `unprecedented`, `ever-evolving`, `fast-paced`, `whimsical`, `relentless`, `nuanced` | `central`, `major`, `strong`, `large`, `new`, `complex`, `close`, `smooth`, `sharp`, `rapid`, `unusual` |

### F. Zero Banned Contrastive & Chatbot Cliché Phrases (3x to 70x Multipliers)
Eliminate all of the following structural templates:
- `"not only X, but also Y"` and `"not just X, but Y"`
- `"is not [simply/merely/just] X; it is Y"` and `"does not merely"` / `"beyond mere"`
- `"sheds light on"`, `"serves as a"`, `"paving the way"`, `"plays a [crucial/pivotal/vital/key] role"`
- `"cautionary tale"`, `"stark reminder"`, `"by stark contrast"`, `"double-edged sword"`, `"paradigm shift"`
- `"important to note"`, `"crucial to note"`, `"it is worth noting"`, `"it bears noting"`, `"valuable insights"`
- `"in conclusion"`, `"in summary"`, `"overall, this"`, `"in today's"`, `"at the end of the day"`, `"the rise of"`
- `"from X to Y, ..."` sweeping openers, `"this paper presents"`, `"highlights the importance"`, `"stands as a testament"`

---

## 2. Soft Structural Tells to Minimize

1. **Trailing participle stacks (`", highlighting..."`, `", demonstrating..."`, `", yielding..."`, `", leaving..."`):**
   - *AI draft:* `"Hospital readmissions fell 18% after discharge coaching, highlighting the value of nurse follow-up and demonstrating clear cost savings."`
   - *Human rewrite:* `"Hospital readmissions fell 18% after discharge coaching. Nurse follow-up drove most of the cost reduction."`
2. **Habitual three-item lists (triads: `X, Y, and Z`):** Use pairs (`X and Y`) or single specific examples frequently; save three-item series for genuine three-part categories.
3. **Throat-clearing sentence openers:** Avoid stacking `"First, ... Second, ... Third, ... Finally, ..."` or starting consecutive sentences with `"However,"`, `"Therefore,"`, `"Consequently,"`.
4. **Repetitive verbal tics:** Watch for over-repeating filler words like `"roughly"`, `"across"`, `"significant"`, or mechanical `"from X to Y in Case A and Z in Case B"` templates.
5. **Over-parenthetical data dumps:** Do not cram 5 to 10 parenthetical qualifiers `(p. 6)`, `(Case 2)`, `(USD 42M)`, `(up 14%)` into a single paragraph. Integrate figures cleanly into normal English clauses.

---

## 3. Concrete Cross-Domain Rewrite Examples

- **Finance (AI -> Human):**
  - *Before:* `"Crucially, regional banks face a pivotal liquidity landscape — not only from deposit flight, but also from unrealized bond losses — underscoring the imperative of **proactive hedging**."`
  - *After:* `"Regional banks face a double squeeze from deposit outflows and unrealized bond losses. Active duration hedging limits both exposures."`
- **Public Health (AI -> Human):**
  - *Before:* `"Moreover, rural clinics grapple with multifaceted staffing bottlenecks (≥40% vacancy; p. 12), leaving maternal wards under-resourced and paving the way for higher referral delays."`
  - *After:* `"Rural clinics still carry vacancy rates of at least 40% in maternal wards. Those shortages lengthen referral delays across neighboring districts."`
- **Software / Systems (AI -> Human):**
  - *Before:* `"This architecture does not merely reduce tail latency; it serves as a cornerstone for seamless scaling → cutting p99 response times ≈35%."`
  - *After:* `"The revised queue layout cuts p99 response times by about 35% and scales linearly under peak load."`
