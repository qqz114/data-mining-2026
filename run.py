"""Reproduce all four experiments and the shared anomaly model."""
import csv, json, io, sys, datetime as dt
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import Ridge
from sklearn import metrics as m

root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
out=Path('results')
out.mkdir(exist_ok=True)
def save(name,cols,rows):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(cols.split());w.writerows(rows)

def load_image(z,key):
    return Image.open(io.BytesIO(z.read(key))).convert('RGB')

def cluster():
    z=ZipFile(root/'Cluster.zip')
    names=sorted(k for k in z.namelist() if k.startswith('Cluster/dataset/') and k.endswith('.png'))
    rgb=np.array([np.asarray(load_image(z,k).resize((16,16),Image.Resampling.BOX)) for k in names],float)
    res={}
    for tag,X in [('mean',rgb.mean((1,2))),('grid',rgb.reshape(len(names),-1))]:
        pred=KMeans(n_clusters=6,n_init=30,random_state=26).fit_predict(X)
        labels=json.loads(z.read('Cluster/cluster_labels.json'))
        classes,y=np.unique([labels[Path(n).name] for n in names],return_inverse=True)
        a=m.cluster.contingency_matrix(y,pred)
        i,j=linear_sum_assignment(-a)
        res[tag]=[np.trace(a[:,j])/len(y),m.adjusted_rand_score(y,pred),m.normalized_mutual_info_score(y,pred),m.silhouette_score(X,pred)]
        if tag=='grid':
            save('cluster','file true cluster matched',zip(names,classes[y],pred,classes[np.argsort(j)[pred]]))
            print(classes,a[:,j])
    return res

def encode(im):
    # Pool local colour and texture statistics, retaining rare large responses.
    a=np.asarray(im.resize((192,192)),float)/255
    g=a.mean(2)
    layers=[*a.transpose(2,0,1),g,a.max(2)-a.min(2)]
    for s in [1,3,8]:
        delta=g-gaussian_filter(g,s)
        layers.extend([delta,abs(delta)])
    f=[]
    for h in layers:
        for b in [8,24]:
            tiles=h.reshape(192//b,b,192//b,b).transpose(0,2,1,3).reshape(-1,b*b)
            for v in [tiles.mean(1),tiles.std(1)]:
                f.extend(np.percentile(v,[0,1,10,50,90,99,100]))
    return f

def assess(y,s,t):
    pred=s>t
    return [m.roc_auc_score(y,s),m.average_precision_score(y,s),t,m.precision_score(y,pred,zero_division=0),m.recall_score(y,pred),m.f1_score(y,pred),*m.confusion_matrix(y,pred).ravel()]

def shared(train,test,y,name):
    scaler=StandardScaler().fit(train)
    a,b=scaler.transform(train),scaler.transform(test)
    nn=NearestNeighbors(n_neighbors=5).fit(a)
    ref=nn.kneighbors()[0].mean(1) # sklearn excludes self for X=None
    s=nn.kneighbors(b)[0].mean(1)
    t=np.quantile(ref,.95)
    save(name+'_normal','loo_distance',zip(ref))
    return s,assess(y,s,t)

def anomaly(cat):
    z=ZipFile(root/'Image_Anomaly_Detection.zip')
    base='Image_Anomaly_Detection/'
    keys=sorted(k for k in z.namelist() if k.startswith(base+cat+'/') and k.endswith('.png'))
    X=np.array([encode(load_image(z,k)) for k in keys])
    train=np.array(['/train/' in k for k in keys])
    bad=np.array(['/bad/' in k for k in keys])
    model=ExtraTreesClassifier(n_estimators=500,class_weight='balanced',random_state=26)
    model.fit(X[train],bad[train])
    p=model.predict_proba(X[~train])[:,1]
    labels=json.loads(z.read(base+'image_anomaly_labels.json'))
    names=[k[len(base):] for k in keys if '/test/' in k]
    y=np.array([labels[k]['label']=='bad' for k in names])
    s,r=shared(X[train&~bad],X[~train],y,cat)
    save(cat,'file bad knn tree',zip(names,y.astype(int),s,p))
    return dict(knn=r,tree=assess(y,p,.5))

def thyroid():
    z=ZipFile(root/'thyroid.zip')
    a,b=[np.loadtxt(io.BytesIO(z.read('thyroid/'+k+'-set.csv')),delimiter=',',skiprows=1) for k in ['train','test']]
    y=b[:,-1].astype(int)
    s,r=shared(a,b[:,:6],y,'thyroid')
    sc=StandardScaler().fit(a)
    u,v=[abs(sc.transform(x)).max(1) for x in (a,b[:,:6])]
    save('thyroid','id label knn maxZ',zip(range(len(y)),y,s,v))
    return dict(shape=[len(a),len(y),sum(y)],std=a.std(0),knn=r,maxZ=assess(y,v,np.quantile(u,.95)))

def weather():
    with open(root/'weather.csv',encoding='utf-8-sig') as f:
        rows=list(csv.reader(f))[1:]
    times=[dt.datetime.strptime(r[0],'%Y/%m/%d %H:%M') for r in rows]
    x=np.array([r[1:] for r in rows],float)
    keep=np.r_[True,np.diff(times)!=dt.timedelta(0)]
    x=x[keep];times=np.array(times)[keep]
    ok=(np.diff(times)==dt.timedelta(minutes=10))
    idx=np.where(np.lib.stride_tricks.sliding_window_view(ok,12).all(1))[0]+12
    good=x[:,-1]!=-9999
    idx=idx[good[idx]]
    missing=(x==-9999).sum(0)
    for i,j in zip(*np.where(x==-9999)):
        assert i>0
        x[i,j]=x[i-1,j]
    n=int(.8*len(idx))
    z=StandardScaler().fit(x[:idx[n]]).transform(x)
    X=z[idx[:,None]+np.arange(-12,0)].reshape(len(idx),-1)
    y=x[idx,-1];prev=x[idx-1,-1]
    pred={'persist':prev[n:]}
    for key,A in [('one',X[:,-21:]),('full',X)]:
        reg=Ridge(alpha=10).fit(A[:n],(y-prev)[:n])
        pred[key]=prev[n:]+reg.predict(A[n:])
    save('weather','time actual persist one full',zip(times[idx[n:]],y[n:],*pred.values()))
    result=dict(missing=missing,n=[n,len(idx)-n],split=str(times[idx[n]]))
    for k,v in pred.items():
        e=v-y[n:]
        result[k]=[abs(e).mean(),np.mean(e**2)**.5,m.r2_score(y[n:],v),np.quantile(abs(e),.95)]
    return result

if __name__=='__main__':
    results={}
    for k,fn in [('weather',weather),('thyroid',thyroid),('cluster',cluster),('hazelnut',lambda:anomaly('hazelnut')),('zipper',lambda:anomaly('zipper'))]:
        results[k]=fn()
        print(k,results[k],flush=True)
        (out/'metrics.json').write_text(json.dumps(results,indent=2,default=lambda x:x.tolist()))

