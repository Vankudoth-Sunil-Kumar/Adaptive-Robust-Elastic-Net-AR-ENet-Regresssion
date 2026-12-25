import os, zipfile, pathlib, sys
project_root = pathlib.Path(r"C:\\Users\\vanku\\.gemini\\antigravity\\scratch\\regression_project")
output_zip = pathlib.Path(r"C:\\Users\\vanku\\.gemini\\antigravity\\brain\\817c169a-5319-44d4-a774-8f345fcdf6a6\\regression_project_final.zip")
with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(project_root):
        for file in files:
            file_path = pathlib.Path(root) / file
            # archive name relative to the parent of project_root so that the top folder is 'regression_project'
            arcname = file_path.relative_to(project_root.parent)
            zipf.write(file_path, arcname)
print('ZIP created at', output_zip)
