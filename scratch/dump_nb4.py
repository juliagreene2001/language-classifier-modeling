import json

with open("notebooks/04_ngram_style_screen.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    print(f"--- Cell {i} ({cell['cell_type']}) ---")
    print("".join(cell.get("source", []))[:300])
    for out in cell.get("outputs", []):
        if "text" in out:
            print("[OUTPUT]:", "".join(out["text"])[:300])
        elif "data" in out and "text/plain" in out["data"]:
            print("[OUTPUT]:", "".join(out["data"]["text/plain"])[:300])
