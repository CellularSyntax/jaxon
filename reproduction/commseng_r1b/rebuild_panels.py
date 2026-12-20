from pathlib import Path
import fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon
base=Path('figures/main_R1')
doc=fitz.open()
page=doc.new_page(width=510,height=651)
old=fitz.open('pdf',fitz.open('figures/main/fig0_concept_overview.png').convert_to_pdf())
def pic(box,source,clip=None):
 page.show_pdf_page(fitz.Rect(box),source,0,clip=clip)
def orig(box,region):
 pic(box,old,fitz.Rect(region)*(old[0].rect.width/1100))
def part(box,name):
 pic(box,fitz.open(base/'fig1_panels'/('fig1'+name+'.pdf')))
def title(x,y,t):
 page.insert_text((x,y),t,fontname='hebo',fontsize=10,color=(.06,.15,.23))
title(2,11,'a   Differentiable simulation and optimization')
orig((0,18,249,163),(16,40,509,324))
title(260,11,'b   Anatomy and extracellular field')
orig((256,16,509,87),(554,48,1059,183))
orig((257,89,405,164),(545,187,825,327))
part((405,85,510,166),'b_fiber_key')
part((258,168,380,270),'b_Ve_profile')
part((383,168,510,270),'b_activating_function')
title(2,183,'c   Fiber models and equivalent circuits')
orig((0,192,251,322),(16,364,539,620))
title(2,341,'d   Forward-pass speedup and selectivity optimization')
page.draw_line((0,329),(510,329),color=(.68,.73,.77),width=.55)
part((5,352,183,503),'d_speedup')
part((186,351,347,514),'d_activation_map')
part((351,353,506,505),'d_contact_grid')
part((0,510,176,649),'d_waveform')
part((178,542,509,580),'d_legend')
page.insert_text((187,603),'Contact rows from the inner to the outer ring',fontname='hebo',fontsize=8)
page.insert_text((187,616),'Axial positions of -1.35 mm, 0 mm and +1.35 mm',fontsize=8)
doc.save(base/'overview.pdf',garbage=4,deflate=True)
a=pd.read_csv('rev1_results/multiseed/multiseed_per_nerve.csv')
assert a.groupby(['species','nerve','label']).size().to_dict()=={k:(8 if k[2]=='centroid' else 5) for k in a.groupby(['species','nerve','label']).groups}
a=a.groupby(['species','nerve','label']).mean(numeric_only=True)
a=a.drop(columns=['rng_seed','realization'])
a['absolute']=a.overest.abs()
a.to_csv('analysis/pooled_R1b.csv')
fig,axes=plt.subplots(1,2,figsize=(7.1,3.8),sharey=True,layout='constrained')
rows=[]
labels=['centroid','1/fasc','3/fasc','10/fasc']
def num(x):return f'{x:.3f}'.replace('-','$-$')
def cell(v):
 l,m,h=map(num,v.quantile([.25,.5,.75]))
 return r'\makecell{'+m+r'\\{\scriptsize['+l+', '+h+']}}'
def pval(v):
 p=wilcoxon(v).pvalue
 return '$<0.001$' if p<.001 else num(p)
for ax,sp,color in zip(axes,['swine','human'],['#b95206','#106da2']):
 b=a.loc[sp]
 x=b.penalty.unstack()[labels]
 ax.axhline(0,color='.55',lw=.8,ls='--')
 ax.plot([1,2,3],x.values[:,1:].T,color=color,alpha=.38,lw=1,marker='o',ms=3)
 ax.scatter([0]*len(x),x.centroid,color=color,alpha=.45,s=14)
 ax.plot([1,2,3],x.median().values[1:],color=color,lw=2.6,marker='o')
 ax.scatter([0],[x.centroid.median()],color=color,marker='*',s=140,edgecolor='black',lw=.5)
 ax.set(xticks=range(4),xticklabels=['Centroid','1','3','10'],xlim=(-.35,3.3),ylim=(-.035,.49),xlabel='Sampling per fascicle')
 ax.set_title(f'{sp.title()} ({len(x)} nerves)',loc='left',weight='bold',fontsize=11)
 ax.spines[['top','right']].set_visible(False)
 rows.append(r'\multicolumn{7}{l}{\textbf{'+sp.title()+r'}\quad Dense SI '+num(b.si_dense.median())+' ['+', '.join(map(num,b.xs("centroid",level="label").si_dense.quantile([.25,.75])))+r']}\\')
 for lab in labels:
  v=b.xs(lab,level='label')
  rows.append(' & '.join([lab.split('/')[0],cell(v.si_sparse),cell(v.si_transfer),cell(v.overest),pval(v.overest),cell(v.absolute),cell(v.penalty)])+r'\\[3pt]')
  print(sp,lab,v.overest.median(),pval(v.overest),v.absolute.median(),pval(v.penalty))
axes[0].set_ylabel('Deployment penalty (SI units)')
fig.savefig('figures/supp/density_pooled.pdf')
Path('pooled_rows.tex').write_text('\n'.join(rows)+'\n')
