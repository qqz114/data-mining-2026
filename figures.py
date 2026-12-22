from pathlib import Path
import numpy as np, csv, sys, io
from zipfile import ZipFile
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_curve
root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
out=Path('results')
def rows(key):
    with open(out/(key+'.csv')) as f:return list(csv.DictReader(f))
def font(s):
    for n in ['arial.ttf','DejaVuSans.ttf']:
        try:return ImageFont.truetype(n,s)
        except OSError:pass
    return ImageFont.load_default(size=s)
def canvas(h):
    global im,d
    im=Image.new('RGB',(1440,h),'white');d=ImageDraw.Draw(im)
def label(x,y,s,size=26,c='#182a40',anchor='mm'):
    d.text((x,y),s,font=font(size),anchor=anchor,fill=c)
def end(name):im.save(out/(name+'.png'))
def tile(z,k,x,y,w):
    a=Image.open(io.BytesIO(z.read(k))).convert('RGB').resize((w,w))
    im.paste(a,(x,y))

canvas(258)
z=ZipFile(root/'Cluster.zip')
r=rows('cluster')
for j,k in enumerate(sorted(set(t['true'] for t in r))):
    tile(z,next(t['file'] for t in r if t['true']==k),j*240+15,0,210)
    label(j*240+120,235,k)
end('classes')
canvas(330)
z=ZipFile(root/'Image_Anomaly_Detection.zip')
for j,(c,y,high) in enumerate([('hazelnut',0,1),('hazelnut',1,1),('zipper',0,1),('zipper',1,0),('zipper',1,1)]):
    r=sorted((t for t in rows(c) if int(t['bad'])==y),key=lambda t:float(t['tree']))
    q=r[-1 if high else 0]
    tile(z,'Image_Anomaly_Detection/'+q['file'],j*288+14,0,260)
    label(j*288+144,282,c+' / '+Path(q['file']).stem,24)
    label(j*288+144,311,('bad' if y else 'good')+'   '+q['tree'],24)
    print(q)
end('cases')
a=np.loadtxt(out/'weather.csv',delimiter=',',skiprows=1,usecols=(1,2,3,4))
e=abs(a[:,0]-a[:,1])
for mask in [e<=2,e>5]:print(mask.sum(),abs(a[mask,1:]-a[mask,:1]).mean(0))
canvas(385)
colors=['#183658','#d76025','#008276']
v=a[:144];lo=np.floor(v.min()/10)*10;hi=np.ceil(v.max()/10)*10
def ymap(y):return 318-250*(y-lo)/(hi-lo)
for tick in np.linspace(lo,hi,5):
    y=ymap(tick);d.line([(95,y),(1400,y)],'#ccd6df',2);label(78,y,'%g'%tick,23,anchor='rm')
for t in range(0,145,12):label(95+t*9.05,347,str(t//6),23)
for i,(name,col) in enumerate(zip(['Observed (ppm)','Persistence','Ridge (12 steps)'],[0,1,3])):
    label(330+395*i,27,name,27,colors[i])
    d.line([(95+j*9.05,ymap(x)) for j,x in enumerate(v[:,col])],colors[i],4 if i==0 else 3)
label(750,375,'Hours from test start',21)
end('forecast')
canvas(444)
for i,c in enumerate(['hazelnut','zipper','thyroid']):
    x=75+480*i
    label(x+170,24,c,29)
    for k in [0,.5,1]:
        yy=352-k*286;d.line([(x,yy),(x+340,yy)],'#ccd6df',2);label(x-10,yy,str(k),22,anchor='rm');label(x+k*340,377,str(k),22)
    d.line([(x,66),(x,352),(x+340,352)],colors[0],2)
    d.line([(x,352),(x+340,66)],'#a5b1bd',2)
    rr=rows(c)
    for j,key in enumerate(['knn','maxZ' if i==2 else 'tree']):
        f,t,_=roc_curve([int(r.get('bad',r.get('label'))) for r in rr],[float(r[key]) for r in rr])
        d.line([(x+340*u,352-286*v) for u,v in zip(f,t)],colors[j+1],5)
        label(x+95+150*j,417,key,26,colors[j+1])
end('roc')

