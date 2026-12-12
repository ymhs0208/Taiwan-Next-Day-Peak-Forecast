import nbformat, re, sys
nb = nbformat.read("台灣用電尖峰_機器學習期末專題.ipynb", as_version=4)
for i, c in enumerate(nb.cells):
    if c.cell_type != "code": continue
    print(f"===== [{i}] {c.source.splitlines()[0][:60]}")
    for o in c.outputs:
        if o.output_type == "stream": print(o.text[:4000])
        elif o.output_type in ("execute_result", "display_data"):
            t = o.get("data", {}).get("text/plain")
            if t and "Figure" not in t: print(t[:4000])
        elif o.output_type == "error": print("ERROR", o.ename, o.evalue)
