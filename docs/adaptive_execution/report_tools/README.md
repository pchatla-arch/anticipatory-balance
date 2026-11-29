# Reproduce the research review PDF

The Markdown source is `../Course_Report_20261127_Draft.md`; the delivery is `../Course_Report_20261128_Review.pdf`. It is a review draft with measured development scope, not a claim of final course submission or general reliability.

The delivered [render manifest](../Course_Report_20261128_Review.render.json) and [final content/layout QA receipt](../Course_Report_20261128_Review.qa.json) identify the exact manuscript and PDF hashes. The manuscript/assets source is `c69f37258cd56029390f405816f873034b84b967`. All 14 pages were visually checked; all 54 cells in the nine-arm table match the independent CSV.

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
