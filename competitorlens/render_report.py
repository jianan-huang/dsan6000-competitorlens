"""Render one QMD as a manuscript website and standalone Quarto article PDF.

Quarto 1.6.40's manuscript/Tectonic TeX-bundle hook looks for a moved PDF.
Rendering the same source separately avoids that packaging hook without
altering the manuscript, the article content, or the installed Quarto files.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'competitorlens/report'
DEST=ROOT/'output/competitorlens/final/report'

def main():
    subprocess.run(['quarto','render',str(SOURCE),'--to','html'],check=True)
    with tempfile.TemporaryDirectory(prefix='competitorlens-report-') as temp:
        work=Path(temp)
        shutil.copy2(SOURCE/'index.qmd',work/'index.qmd')
        shutil.copytree(SOURCE/'figures',work/'figures')
        (work/'_quarto.yml').write_text('''project:
  type: default
format:
  pdf:
    pdf-engine: tectonic
    keep-tex: false
    documentclass: article
    papersize: letter
    fontsize: 10pt
    geometry:
      - margin=0.85in
    colorlinks: true
    toc: false
    number-sections: true
execute:
  enabled: false
''')
        subprocess.run(['quarto','render','index.qmd','--to','pdf'],cwd=work,check=True)
        shutil.copy2(work/'index.pdf',DEST/'index.pdf')
    print('Rendered manuscript HTML and PDF from the same index.qmd.')

if __name__=='__main__':main()
