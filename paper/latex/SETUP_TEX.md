# TeX setup (this machine + local laptop)

## This shared GPU host

System TeXLive is **not** installed. A user-local **Tectonic 0.14.1** binary is at:

```text
~/.local/bin/tectonic
```

(OpenSSL 1.1 compatible; 0.15.x needs `libssl.so.3` and fails here.)

### One-shot compile

```bash
cd Agriculture_project/paper/latex
./build.sh
# → main.pdf
```

### Live rebuild on save (watch)

```bash
cd Agriculture_project/paper/latex
./watch.sh
# edits to main.tex or figures/ trigger rebuild
```

In Cursor/VS Code: open `main.pdf` beside `main.tex` (PDF preview), or install the **LaTeX Workshop** extension and set:

```json
"latex-workshop.latex.tools": [
  {
    "name": "tectonic",
    "command": "tectonic",
    "args": ["-X", "compile", "--keep-logs", "--keep-intermediates", "%DOC%.tex"],
    "env": { "PATH": "%USERPROFILE%/.local/bin:${env:PATH}" }
  }
],
"latex-workshop.latex.recipes": [
  { "name": "tectonic", "tools": ["tectonic"] }
]
```

On Linux use `"$HOME/.local/bin"` in PATH instead of `%USERPROFILE%`.

## Your local Windows/Mac (you already have TeX)

Copy `paper/latex/` and compile with either:

```bash
pdflatex main.tex && pdflatex main.tex
# or
latexmk -pdf -pvc main.tex
```

`elsarticle` is on CTAN / TeX Live (`texlive-publishers`). If missing:

```bash
tlmgr install elsarticle
# MikTeX: install on first compile prompt
```

## Layout: IEEE journal (`IEEEtran`)

- Based on Michael Shell `bare_jrnl.tex` / `IEEEtran.cls` journal mode
- `\IEEEPARstart`, `IEEEkeywords`, numbered sections, biography
- Previous Elsevier `elsarticle` draft kept as `main_elsarticle_backup.tex`
- Content still compares against Nguyen et al. (SAT 2026) under the same source-only protocol
