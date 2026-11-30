# Neurocomputing Editorial Manager upload checklist

Compiled from `paper_neucom/` (Brief 23). Upload categories match Elsevier Editorial Manager.

| File | Size | EM category |
|------|------|-------------|
| `manuscript.pdf` | 1.22 MB (1,282,026 bytes) | Manuscript |
| `source.zip` | 2.17 MB (2,273,042 bytes) | LaTeX Source Files |
| `highlights.txt` | 394 B (394 bytes) | Highlights |
| `highlights.docx` | 10.4 KB (10,606 bytes) | Highlights |
| `figures/Fig1.pdf` | 390.7 KB (400,118 bytes) | Figure |
| `figures/Fig1.tif` | 18.39 MB (19,285,404 bytes) | Figure |
| `figures/Fig2.pdf` | 519.8 KB (532,239 bytes) | Figure |
| `figures/Fig2.tif` | 21.74 MB (22,791,804 bytes) | Figure |
| `figures/Fig3.pdf` | 549.2 KB (562,430 bytes) | Figure |
| `figures/Fig3.tif` | 29.03 MB (30,435,756 bytes) | Figure |
| `figures/FigG4.pdf` | 792.6 KB (811,663 bytes) | Figure |
| `figures/FigG4.tif` | 22.40 MB (23,493,084 bytes) | Figure |

## Notes

- `manuscript.pdf`: 28-page preprint PDF from `paper_neucom/main.pdf`.
- `source.zip`: editable LaTeX only (`main.tex`, `refs.bib`, `main.bbl`, `numbers.tex`, `math_commands.tex`, `tables/*.tex`, `figures/*.pdf` referenced by `\includegraphics`).
- Figures: vector PDF plus 600 dpi TIFF; metadata stripped with `exiftool -all=`.
- Code/data release: https://github.com/heyronith/gos_release (tag `v1.0`).
