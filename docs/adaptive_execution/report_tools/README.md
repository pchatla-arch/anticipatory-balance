# Reproduce the research review PDF

The Markdown source is `../Course_Report_20261127_Draft.md`; the delivery is `../Course_Report_20261128_Review.pdf`. It is a review draft with measured development scope, not a claim of final course submission or general reliability.

The delivered [render manifest](../Course_Report_20261128_Review.render.json) and [final content/layout QA receipt](../Course_Report_20261128_Review.qa.json) identify the exact manuscript/source revision and PDF hashes. The current source revision is the QA record's `source_commit` and the render manifest's immutable link-base revision. All pages must be visually checked after each rebuild; all 54 cells in the nine-arm table are checked against the independent CSV.

`build_review_pdf.py` uses the installed Pandoc JSON AST parser, ReportLab, Matplotlib mathtext and Noto/DejaVu fonts. It does not install software, fetch remote images or require a TeX engine. Python, Pandoc, those Python packages/fonts and Poppler for page QA must be available in the reproduction environment.

From the repository root:

```bash
python docs/adaptive_execution/report_tools/build_review_pdf.py   --input docs/adaptive_execution/Course_Report_20261127_Draft.md   --output /workspace/review_pdf/Course_Report_20261128_Review.pdf   --resource-root docs/adaptive_execution   --link-base-url https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/s1b-analysis-s3-readiness-20261128/docs/adaptive_execution/
```

For an immutable reproduction, substitute the manuscript/assets commit recorded in the delivered `.render.json` link-base field. The delivered PDF's relative links resolve to that immutable source revision. The render manifest records exact Markdown SHA-256, image inputs, math expressions/normalizations, output hash and layout metadata.

Math is rendered at 450 dpi and embedded with baseline alignment. Equivalent parser normalizations add braces to single-token math-font arguments and convert paired sized delimiters to mathtext-supported pairs. Original TeX and normalized expressions remain in the manifest. Unsupported math or AST content raises an error. Embedded math is not selectable equation text; use the Markdown for editable equations.

Tables repeat headers across page breaks; figures preserve aspect ratio and use numbered captions from their Markdown alt text. Default paper is US letter with 10.1-point Noto Serif body type. Options allow A4, body size, author, running title and review footer. Header/footers, source references and limitations are retained in the delivery.

After changing the manuscript, rerender and inspect every page:

```bash
pdftoppm -r 110 -png /workspace/review_pdf/Course_Report_20261128_Review.pdf /workspace/review_pdf/page
```

The delivered layout-QA JSON records the final page/figure/table/math counts, text-frame checks and visual review. These layout checks complement, and do not replace, the independent scientific data audit. Intermediate page PNGs and regenerable math assets need not be committed.

## Assemble the compact Claude review packet

`build_claude_review_packet.py` uses only the Python standard library and Git. It verifies selected source files against a full immutable source commit, adds lightweight raw metadata from scientific results `756b9c97887a0c97301f8fc227c9c4c25e2c5254` and runtime code snapshots from `3e76c94525952cd1c6ed0b3b455759a06809bc2e`, and requires the derived PDF/render/QA hashes and link base to match that source manuscript. It does not claim the newly rebuilt PDF existed in the earlier source commit.

After publishing source revision A, rebuilding its PDF with A as the link base, and completing all-page QA, run:

```bash
python docs/adaptive_execution/report_tools/build_claude_review_packet.py \
  --source-repo /path/to/anticipatory-balance \
  --results-root /path/to/anticipatory-balance-results \
  --source-commit FULL_MANUSCRIPT_SOURCE_COMMIT \
  --out /path/to/new/Claude_Review_Packet_20261128.zip
```

The output is a portable ZIP with `START_HERE.md`, `PACKET_MANIFEST.json` and `SHA256SUMS`, plus external checksum, manifest and verification sidecars. Every archive entry is reopened and checked. Actual comparison videos, the paper, figures, CSV and audit outputs are included; high-rate raw traces, checkpoint files and execution credentials are excluded. The complete immutable GitHub results remain necessary for full numerical recomputation. Publish the ZIP and its sidecars alongside the derived PDF after verification. No GPU is needed.
