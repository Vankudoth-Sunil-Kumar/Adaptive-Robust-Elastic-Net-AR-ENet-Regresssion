import json, pathlib, re

def clean_notebook(nb_path):
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    # filter out markdown cells containing unwanted headings/steps
    cleaned_cells = []
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'markdown':
            src = ''.join(cell.get('source', []))
            # patterns to remove
            if re.search(r'# CS3103 Machine Learning Laboratory', src):
                continue
            if re.search(r'Step\s*1', src, re.IGNORECASE):
                continue
            if re.search(r'Step\s*2', src, re.IGNORECASE):
                continue
            if re.search(r'##\s*Step\s*1', src, re.IGNORECASE):
                continue
            if re.search(r'##\s*Step\s*2', src, re.IGNORECASE):
                continue
            # also remove lines starting with "---" that are used as separators after such sections
            # but keep other separators
        cleaned_cells.append(cell)
    nb['cells'] = cleaned_cells
    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"Cleaned {nb_path}")

project = pathlib.Path(r"C:\\Users\\vanku\\.gemini\\antigravity\\scratch\\regression_project\\notebooks")
for nb_file in project.glob('*.ipynb'):
    clean_notebook(nb_file)
