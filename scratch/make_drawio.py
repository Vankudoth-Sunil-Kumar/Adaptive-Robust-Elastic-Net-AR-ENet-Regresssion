"""Ultra-compact horizontal AR-ENet draw.io flowchart."""
import xml.etree.ElementTree as ET

OUT = r"C:\Users\vanku\.gemini\antigravity\scratch\regression_project\reports\Flowchart_2401CS54.drawio"

mxfile = ET.Element('mxfile', host="app.diagrams.net")
diagram = ET.SubElement(mxfile, 'diagram', id='fc', name='AR-ENet Flowchart')
model = ET.SubElement(diagram, 'mxGraphModel')
for k, v in {'dx':'1422','dy':'762','grid':'1','gridSize':'10','guides':'1',
             'tooltips':'1','connect':'1','arrows':'1','fold':'1','page':'1',
             'pageScale':'1','pageWidth':'950','pageHeight':'420',
             'math':'0','shadow':'0'}.items():
    model.set(k, v)

root = ET.SubElement(model, 'root')
ET.SubElement(root, 'mxCell', id='0')
ET.SubElement(root, 'mxCell', id='1', parent='0')

_c=[2]
def nid():
    r=str(_c[0]); _c[0]+=1; return r

S_PILL="rounded=1;whiteSpace=wrap;html=1;arcSize=50;fontStyle=1;fontSize=10;"
S_BOX="rounded=1;whiteSpace=wrap;html=1;fontSize=9;"
S_DIA="rhombus;whiteSpace=wrap;html=1;fontSize=8;"
S_ARR="endArrow=block;endFill=1;html=1;fontSize=8;"
S_LBL="text;html=1;strokeColor=none;fillColor=none;align=center;fontStyle=1;fontSize=8;fontColor=#888888;"

def nd(x,y,w,h,t,s):
    i=nid()
    c=ET.SubElement(root,'mxCell',id=i,value=t,style=s,vertex='1',parent='1')
    g=ET.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h)); g.set('as','geometry')
    return i

def ed(s,t,l='',ex='',pts=None):
    i=nid()
    c=ET.SubElement(root,'mxCell',id=i,value=l,style=S_ARR+ex,edge='1',source=s,target=t,parent='1')
    g=ET.SubElement(c,'mxGeometry',relative='1'); g.set('as','geometry')
    if pts:
        a=ET.SubElement(g,'Array'); a.set('as','points')
        for px,py in pts: ET.SubElement(a,'mxPoint',x=str(px),y=str(py))

# ═══ ROW 1 (left → right) ═══
R1=95
n_start = nd(20, R1, 90, 35, "Start", S_PILL)
n_data  = nd(145, R1, 130, 35, "Input Data &amp;<br>Preprocess", S_BOX)
n_pilot = nd(310, R1, 130, 35, "Pilot Ridge &amp;<br>Adaptive Weights", S_BOX)
n_enet  = nd(475, R1, 130, 35, "Fit ElasticNet<br>(IRLS Loop)", S_BOX)
n_conv  = nd(640, R1-12, 100, 58, "Converged?", S_DIA)

# ═══ ROW 2 (right → left) ═══
R2=290
n_store = nd(640, R2, 110, 35, "Store Linear<br>Prediction", S_BOX)
n_boost = nd(495, R2, 120, 35, "Residual<br>Boosting", S_BOX)
n_gate  = nd(355, R2, 115, 35, "Self-Gating<br>(K-Fold CV)", S_BOX)
n_final = nd(215, R2, 115, 35, "Final<br>Prediction", S_BOX+"fontStyle=1;")
n_eval  = nd(75, R2-12, 110, 58, "Rank 1?", S_DIA)
n_res   = nd(20, R2+70, 140, 35, "AR-ENet: Best Model", S_PILL)

# ═══ STAGE LABELS ═══
nd(145, 62, 130, 18, "Data", S_LBL)
nd(310, 62, 290, 18, "Stage 1: Adaptive Robust Elastic Net", S_LBL)
nd(495, 258, 275, 18, "Stage 2 &amp; 3: Boosting + Gating", S_LBL)

# ═══ EDGES ═══
# Row 1
ed(n_start, n_data)
ed(n_data, n_pilot)
ed(n_pilot, n_enet)
ed(n_enet, n_conv)

# No loop back
ed(n_conv, n_enet, "No",
   "exitX=0.5;exitY=0;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;fontStyle=2;",
   pts=[(690, 60), (540, 60)])

# Yes down to Store
ed(n_conv, n_store, "Yes",
   "exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;")

# Row 2
ed(n_store, n_boost)
ed(n_boost, n_gate)
ed(n_gate, n_final)
ed(n_final, n_eval)

# Rank 1 → Yes → Result
ed(n_eval, n_res, "Yes",
   "exitX=0.5;exitY=1;exitDx=0;exitDy=0;entryX=0.5;entryY=0;entryDx=0;entryDy=0;")

# ═══ SAVE ═══
ET.indent(mxfile)
ET.ElementTree(mxfile).write(OUT, xml_declaration=True, encoding='utf-8')
print(f"Saved: {OUT}")
