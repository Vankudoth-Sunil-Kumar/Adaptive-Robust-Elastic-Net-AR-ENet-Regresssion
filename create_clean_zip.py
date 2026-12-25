import os, zipfile, pathlib, sys
project_root = pathlib.Path(r"C:\\Users\\vanku\\.gemini\\antigravity\\scratch\\regression_project")
output_zip = pathlib.Path(r"C:\\Users\\vanku\\.gemini\\antigravity\\brain\\c152f18a-6ccb-4436-aaac-517ee67f57e8\\regression_project_clean.zip")
with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(project_root):
        for file in files:
            file_path = pathlib.Path(root) / file
            arcname = file_path.relative_to(project_root.parent)
            zipf.write(file_path, arcname)
print('ZIP created at', output_zip)
