"""Build a homework report .docx from a Markdown draft, matching Kevin's report format.

Usage:
    python3 homework/templates/build_report.py homework/hw3/report.md homework/hw3/ChuKevin_HW3Report.docx

The draft starts with a front-matter block:
    ---
    hw: 3
    topic: Recurrent Neural Network
    course: CS 5173
    author: Kevin Chu
    ---
Everything after it is normal Markdown (`# Step N: ...` headings, **bold questions**, pipe tables,
images as ![](figs/plot.png){width=6in}). The cover page (blank title lines, then
"HWN Report / topic / course / author", then a page break) is generated to match HW1/HW2.
Styles come from reference.docx: pandoc's default skeleton with the HW2 report's styles.xml and theme
(fonts, Title/Heading 1/Code/Grid Table Light) plus the pandoc styles the report lacked (e.g. "Table";
without it tables render broken).
"""
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, "reference.docx")


def parse(md):
    m = re.match(r"^---\n(.*?)\n---\n", md, re.S)
    if not m:
        sys.exit("Draft must start with a --- front-matter block (hw, topic, course, author).")
    meta = dict(line.split(":", 1) for line in m.group(1).splitlines() if ":" in line)
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    return meta, md[m.end():]


def cover(meta):
    title_p = '<w:p><w:pPr><w:pStyle w:val="Title"/><w:spacing w:line="276" w:lineRule="auto"/></w:pPr>{}</w:p>'
    run = lambda text: f'<w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'
    br = '<w:r><w:br/></w:r>'
    blanks = title_p.format("") * 6
    lines = run(f"HW{meta.get('hw', '?')} Report") + br + run(meta.get("topic", "")) + br \
        + run(meta.get("course", "CS 5173")) + br + br + run(meta.get("author", "Kevin Chu"))
    page_break = '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
    return "```{=openxml}\n" + blanks + title_p.format(lines) + page_break + "\n```\n\n"


def restyle(out):
    """Map pandoc's default styles onto the ones Kevin's reports use."""
    with zipfile.ZipFile(out) as z:
        files = {n: z.read(n) for n in z.namelist()}
    doc = files["word/document.xml"].decode("utf-8")
    # Tables: centered "Table Grid Light", like the HW1/HW2 results tables.
    doc = doc.replace('<w:tblStyle w:val="Table" />', '<w:tblStyle w:val="TableGridLight" />')
    doc = re.sub(r'(<w:tblPr>.*?)<w:jc w:val="start" />(.*?</w:tblPr>)', r'\1<w:jc w:val="center" />\2', doc)
    # Inline `code`: use the report's Code character style.
    doc = doc.replace('w:val="VerbatimChar"', 'w:val="CodeChar"')
    # Body paragraphs: plain Normal style (12pt), as in the original reports.
    doc = re.sub(r'<w:pStyle w:val="(BodyText|FirstParagraph)" />', '', doc)
    files["word/document.xml"] = doc.encode("utf-8")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)


def main(src, out):
    meta, body = parse(open(src, encoding="utf-8").read())
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write(cover(meta) + body)
        tmp = f.name
    try:
        subprocess.run(["pandoc", tmp, "-f", "markdown", "-o", out, "--reference-doc", REFERENCE,
                        "--resource-path", os.path.dirname(os.path.abspath(src))], check=True)
    finally:
        os.remove(tmp)
    restyle(out)
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
