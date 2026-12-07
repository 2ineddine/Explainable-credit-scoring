"""Build the slide decks: two PDFs per deck, from slides/src/decks/NN-name.tex.

    python slides/src/build.py              # every deck
    python slides/src/build.py 02-xgboost   # one deck
    make slides                             # the figures first, then every deck

1. Projection build: the slides only          -> slides/projection/NN-name.pdf
2. Handbook build: a cover, then each slide on an even page and its speaker script on the
   odd page after it (the script shows the slide's projection page as a thumbnail, so the
   projection build comes first)               -> slides/NN-name.pdf
3. Checks: the handbook has 1 + 2 x the slides' pages (a slide never lands on an odd page),
   no number is missing, and no slide overflows its page.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent  # slides/src: LaTeX runs here
SLIDES = SRC.parent  # slides/: the PDFs
OVERFLOW_PT = 2.0  # a slide whose content is taller than its page by more than this fails


def build(deck: Path) -> None:
    name = deck.stem
    # 1. Slides only
    projection = latexmk(deck, "projection")
    (SLIDES / "projection").mkdir(exist_ok=True)
    shutil.copy(projection, SLIDES / "projection" / f"{name}.pdf")

    # 2. Handbook: \buildmode switches the scripts and the cover on (slides/src/theme.sty)
    pretex = rf"\def\buildmode{{handbook}}\def\projectionpdf{{../projection/{name}.pdf}}"
    handbook = latexmk(deck, "handbook", pretex)
    shutil.copy(handbook, SLIDES / f"{name}.pdf")

    # 3. Checks
    slides, pages = page_count(projection), page_count(handbook)
    if pages != 1 + 2 * slides:
        raise RuntimeError(f"{name}: {pages} handbook pages for {slides} slides (expected {1 + 2 * slides})")
    for mode in ("projection", "handbook"):
        check_log(SRC / "build" / mode / f"{name}.log", name)
    print(f"{name:20s} {slides:3d} slides, {pages:3d} handbook pages")


def latexmk(deck: Path, mode: str, pretex: str = "") -> Path:
    """Compile one deck in one mode; return its PDF."""
    outdir = Path("build") / mode  # relative: the project's path has a space, which LaTeX dislikes
    command = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-quiet", f"-outdir={outdir}"]
    if pretex:
        command.append(f"-usepretex={pretex}")
    result = subprocess.run([*command, str(deck.relative_to(SRC))], cwd=SRC, capture_output=True, text=True)
    if result.returncode != 0:
        log = (SRC / outdir / f"{deck.stem}.log").read_text(errors="replace")
        errors = [line for line in log.splitlines() if line.startswith("!")][:5]
        raise RuntimeError(f"{deck.stem} ({mode}) failed: {errors or result.stdout[-2000:]}")
    return SRC / outdir / f"{deck.stem}.pdf"


def page_count(pdf: Path) -> int:
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE).group(1))


def check_log(log_file: Path, name: str) -> None:
    """Fail on a missing number or reference; fail on a slide taller than its page."""
    log = log_file.read_text(errors="replace")
    if "Unknown result" in log or re.search(r"LaTeX Warning: (Reference|Citation) .* undefined", log):
        raise RuntimeError(f"{name}: a number or reference is missing, see {log_file}")
    too_tall = [float(pt) for pt in re.findall(r"Overfull \\vbox \(([\d.]+)pt too high\)", log)]
    if any(pt > OVERFLOW_PT for pt in too_tall):
        raise RuntimeError(f"{name}: a page overflows by {max(too_tall):.0f}pt, see {log_file}")


def main() -> None:
    wanted = sys.argv[1:]
    decks = sorted((SRC / "decks").glob("*.tex"))
    for deck in decks:
        if not wanted or deck.stem in wanted:
            build(deck)


if __name__ == "__main__":
    main()
