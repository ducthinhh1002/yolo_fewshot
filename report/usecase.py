from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse,Rectangle
plt.rcParams['font.family']='Times New Roman'
f,a=plt.subplots(figsize=(11,6.2));a.set_xlim(0,11);a.set_ylim(0,6.2);a.axis('off')
def actor(x,y,name):
    a.add_patch(plt.Circle((x,y+.75),.17,fill=False,lw=1.5));a.plot([x,x],[y+.58,y+.05],'k',lw=1.5);a.plot([x-.3,x+.3],[y+.4,y+.4],'k',lw=1.5)
    a.plot([x,x-.25],[y+.05,y-.35],'k',lw=1.5);a.plot([x,x+.25],[y+.05,y-.35],'k',lw=1.5);a.text(x,y-.85,name,ha='center',va='top',fontsize=12)
a.add_patch(Rectangle((2.2,.25),6.6,5.7,fill=False,lw=1.5,ec='#273895'));a.text(5.5,5.65,'Blood-cell screening prototype',ha='center',fontsize=13,weight='bold',color='#273895')
cases=[(5.5,4.9,'Upload single-cell image'),(5.5,4.05,'Upload smear image'),(5.5,3.2,'Choose classifier'),(5.5,2.35,'View label, probability\nand confidence'),(5.5,1.4,'View heatmap'),(5.5,.65,'Try validation examples')]
for x,y,t in cases:
    a.add_patch(Ellipse((x,y),3.6,.7,fill=True,fc='#E8EBF7',ec='#273895',lw=1.2));a.text(x,y,t,ha='center',va='center',fontsize=11)
actor(1.0,3.0,'Researcher /\nclinician');actor(10.0,3.3,'YOLO + DINOv2\nmodels')
for x,y,_ in cases:a.plot([1.3,x-1.8],[3.4,y],color='#555',lw=.8)
for x,y,_ in cases[1:5]:a.plot([x+1.8,9.7],[y,3.7],color='#999',lw=.8,ls='--')
f.tight_layout();f.savefig(Path(__file__).resolve().parent/'figures/usecase_en.png',dpi=170)
