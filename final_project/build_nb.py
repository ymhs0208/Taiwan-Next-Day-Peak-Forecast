import re, sys, nbformat
sys.path.insert(0, "."); from md_text import MD, END
src = open("cells.py", encoding="utf-8").read()
parts = re.split(r"^# %% \[code\] ?([^\n]*)\n", src, flags=re.M)
nb = nbformat.v4.new_notebook(); cells = []
for name, body in zip(parts[1::2], parts[2::2]):
    name = name.strip()
    if MD.get(name): cells.append(nbformat.v4.new_markdown_cell(MD[name]))
    cells.append(nbformat.v4.new_code_cell(body.strip("\n")))
if END: cells.append(nbformat.v4.new_markdown_cell(END))
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbformat.write(nb, "台灣用電尖峰_機器學習期末專題.ipynb")
print("cells:", len(cells))
