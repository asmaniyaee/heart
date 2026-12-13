import cv2,numpy as np,sys,subprocess
VIDEO = sys.argv[1] if len(sys.argv) > 1 else 'input.mp4'   # مسیر ویدیوی اصلی
cap = cv2.VideoCapture(VIDEO)
FULL = []
while True:
    ok, fr = cap.read()
    if not ok: break
    FULL.append(fr)
R = np.stack([f[640:1080, 180:560] for f in FULL])   # ناحیه‌ی دستگاه کپی و سطل

N,h,w,_=R.shape
# ---- clean plate
P=np.median(R[::2],axis=0).astype(np.uint8)
hsv=cv2.cvtColor(P,cv2.COLOR_BGR2HSV)
ms=((hsv[...,1]>60)&(hsv[...,2]>110)).astype(np.uint8)
ms[:262]=0
ms=cv2.dilate(ms,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
C=cv2.inpaint(P,ms*255,6,cv2.INPAINT_TELEA)
# ---- heart shape
def heart_mask(s,ss=4):
    S=int(s*2.6*ss)|1; m=np.zeros((S,S),np.uint8); c=S//2
    def B(p0,p1,p2,p3,n=24):
        t=np.linspace(0,1,n)[:,None]
        return (1-t)**3*p0+3*(1-t)**2*t*p1+3*(1-t)*t**2*p2+t**3*p3
    k=s*ss
    pts=np.vstack([B(np.array([0,-.3]),np.array([-.1,-.8]),np.array([-1,-.7]),np.array([-1,-.1])),
                   B(np.array([-1,-.1]),np.array([-1,.5]),np.array([-.2,.7]),np.array([0,1])),
                   B(np.array([0,1]),np.array([.2,.7]),np.array([1,.5]),np.array([1,-.1])),
                   B(np.array([1,-.1]),np.array([1,-.7]),np.array([.1,-.8]),np.array([0,-.3]))])*k
    pts=(pts+c).astype(np.int32)
    cv2.fillPoly(m,[pts],255)
    m=cv2.resize(m,(S//ss,S//ss),interpolation=cv2.INTER_AREA)
    return m
A10=(heart_mask(10)>127).sum()
def put_heart(layer,glow,cx,cy,area,col,rot=0.0):
    s=10*np.sqrt(max(area,12)*0.85/A10)
    m=heart_mask(s)
    H=m.shape[0]
    M=cv2.getRotationMatrix2D((H/2,H/2),np.degrees(rot),1)
    m=cv2.warpAffine(m,M,(H,H))
    x0=int(round(cx-H/2)); y0=int(round(cy-H/2))
    xa,ya=max(x0,0),max(y0,0); xb,yb=min(x0+H,w),min(y0+H,h)
    if xb<=xa or yb<=ya: return
    sub=m[ya-y0:yb-y0,xa-x0:xb-x0].astype(np.float32)/255
    for ch in range(3):
        layer[ya:yb,xa:xb,ch]=layer[ya:yb,xa:xb,ch]*(1-sub)+col[ch]*sub
    glow[ya:yb,xa:xb]=np.maximum(glow[ya:yb,xa:xb],sub)
def col_from(f,mask):
    px=f[mask>0]
    if len(px)==0: return np.array([255,200,255],np.float32)
    v=px.sum(1); sel=px[v>=np.percentile(v,55)]
    c=sel.mean(0).astype(np.float32)
    hh=cv2.cvtColor(c.reshape(1,1,3).astype(np.uint8),cv2.COLOR_BGR2HSV)[0,0].astype(np.int32)
    hh[1]=min(255,int(hh[1]*1.35)+25); hh[2]=min(255,int(hh[2]*1.05)+10)
    return cv2.cvtColor(hh.reshape(1,1,3).astype(np.uint8),cv2.COLOR_HSV2BGR)[0,0].astype(np.float32)
rng=np.random.RandomState(7)
def process(f,idx):
    D=np.abs(f.astype(np.int16)-C.astype(np.int16)).sum(2)
    D=cv2.GaussianBlur(D.astype(np.float32),(0,0),1.0)
    m=(D>70).astype(np.uint8)
    m[:150]=0
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    n,lab,st,cen=cv2.connectedComponentsWithStats(m,connectivity=8)
    big=np.zeros_like(m); comps=[]
    for i in range(1,n):
        a=st[i,4]
        if a<10: continue
        comps.append(i)
    maskall=np.isin(lab,comps).astype(np.uint8)
    maskd=cv2.dilate(maskall,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    soft=cv2.GaussianBlur(maskd.astype(np.float32),(0,0),1.6)[...,None]
    base=f.astype(np.float32)*(1-soft)+C.astype(np.float32)*soft
    layer=base.copy(); glow=np.zeros((h,w),np.float32)
    for i in comps:
        a=st[i,4]; cx,cy=cen[i]; cm=(lab==i).astype(np.uint8)
        col=col_from(f,cm)
        if a>240:     # pile: seeded hearts packed inside the blob
            x,y,bw,bh=st[i,:4]
            sp=9
            pts=[]
            for gy in range(y-4,y+bh+6,sp-2):
                for gx in range(x-4,x+bw+6,sp):
                    r=np.random.RandomState(gx*131+gy*17)
                    px=gx+int(r.randint(-3,4)+((gy//(sp-2))%2)*4); py=gy+int(r.randint(-2,3))
                    if 0<=px<w and 0<=py<h and maskall[py,px]:
                        pts.append((py,px,r.uniform(-.7,.7)))
            pts.sort()
            for py,px,rt in pts:
                patch=f[max(py-3,0):py+4,max(px-3,0):px+4]
                pm=np.ones(patch.shape[:2],np.uint8)
                c=col_from(patch,pm)
                put_heart(layer,glow,px,py,40,c,rt)
        else:
            rot=0.5*np.sin(cy*0.07+cx*0.03)
            put_heart(layer,glow,cx,cy,a,col,rot)
    g=cv2.GaussianBlur(glow,(0,0),5)[...,None]*0.55
    out=layer+g*np.array([200,200,255],np.float32)*0.35+g*layer*0.0
    return np.clip(out,0,255).astype(np.uint8)

# ---------------- پخش زنده ----------------
# ESC برای خروج
print('در حال پخش... (ESC = خروج)')
i = 0
while True:
    full = FULL[i % len(FULL)].copy()
    full[640:1080, 180:560] = process(R[i % len(FULL)], i)
    cv2.imshow('hearts', cv2.resize(full, (540, 960)))
    if cv2.waitKey(33) == 27: break
    i += 1
cv2.destroyAllWindows()
