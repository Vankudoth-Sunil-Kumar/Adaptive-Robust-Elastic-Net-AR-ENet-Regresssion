import pypdf
r = pypdf.PdfReader(r'C:\Users\vanku\.gemini\antigravity\brain\c152f18a-6ccb-4436-aaac-517ee67f57e8\.user_uploaded\media_1795019108523_2c274220.pdf')
print('Pages:', len(r.pages))
for i, p in enumerate(r.pages):
    print(f'--- PAGE {i+1} ---')
    print(p.extract_text()[:3000])
