# Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
"""REPORT.md -> REPORT.html -> REPORT.pdf (Microsoft Edge, headless). Needs: pip install markdown.

usage: python report/make_pdf.py [input.md]   (default report/REPORT.md; writes the .html and .pdf next to it)
"""
import os
import subprocess
import sys

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
EDGE = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #101828; max-width: 100%; }
h1 { font-size: 20pt; margin: 0 0 6pt; } h2 { font-size: 14pt; margin: 18pt 0 6pt; border-bottom: 1px solid #CDD5E0; padding-bottom: 3pt; }
h3 { font-size: 12pt; margin: 12pt 0 4pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9pt; page-break-inside: auto; }
th, td { border: 1px solid #CDD5E0; padding: 3pt 5pt; vertical-align: top; text-align: left; }
th { background: #E9EDF3; } tr { page-break-inside: avoid; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #F2F4F7; padding: 0 2pt; }
pre { background: #F2F4F7; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; }
img { max-width: 100%; }
"""


def main():
    src = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, 'REPORT.md')
    base = os.path.splitext(src)[0]
    md = open(src, encoding='utf-8').read()
    title = md.splitlines()[0].lstrip('# ').strip()
    body = markdown.markdown(md, extensions=['tables', 'fenced_code', 'sane_lists'])
    html = base + '.html'
    with open(html, 'w', encoding='utf-8') as f:
        f.write(f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>')
    pdf = base + '.pdf'
    subprocess.run([EDGE, '--headless', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pdf}',
                    'file:///' + html.replace('\\', '/')], check=True, timeout=120)
    print('wrote', pdf, os.path.getsize(pdf), 'bytes')


if __name__ == '__main__':
    main()
