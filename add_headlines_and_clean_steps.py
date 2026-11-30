import json, pathlib, re

def clean_notebook(nb_path):
    nb_path = pathlib.Path(nb_path)
    with nb_path.open('r', encoding='utf-8') as f:
        nb = json.load(f)
    new_cells = []
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'markdown':
            # replace "## Step X: ..." with "## ..."
            src = ''.join(cell.get('source', []))
            src = re.sub(r'##\s*Step\s*\d+\s*:\s*', '## ', src, flags=re.IGNORECASE)
            # also replace "## Step X" without colon
            src = re.sub(r'##\s*Step\s*\d+\s*', '## ', src, flags=re.IGNORECASE)
            cell['source'] = [src]
            new_cells.append(cell)
        elif cell.get('cell_type') == 'code':
            # get first comment line as short headline if exists
            src_lines = cell.get('source', [])
            headline = None
            for line in src_lines:
                stripped = line.lstrip()
                if stripped.startswith('#'):
                    headline = stripped.lstrip('#').strip()
                    break
            if headline:
                # prepend a markdown cell with a short headline
                md_cell = {
                    'cell_type': 'markdown',
                    'metadata': {},
                    'source': [f'### {headline}\n']
                }
                new_cells.append(md_cell)
            new_cells.append(cell)
        else:
            new_cells.append(cell)
    nb['cells'] = new_cells
    with nb_path.open('w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f'Processed {nb_path}')

project = pathlib.Path(r"C:\\Users\\vanku\\.gemini\\antigravity\\scratch\\regression_project\\notebooks")
for nb_file in project.glob('*.ipynb'):
    clean_notebook(nb_file)
