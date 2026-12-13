"""GPT-6.3 Astra | concept film. No footage, music or network access required.

Windows 10/11 with Chinese fonts, Python 3.12 and FFmpeg (libx264) on PATH.
python -m pip install numpy==2.2.6 opencv-python-headless==4.12.0.88 pillow==11.3.0 scipy==1.16.3
python astra.py                       # 24 s, 1080p30, stereo
python astra.py --still 12.8          # single frame
python astra.py --width 1280 --jobs 2 # lower memory use
"""
import argparse
from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import wave
from concurrent.futures import ProcessPoolExecutor

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import cv2 as cv
import numpy as np
from numpy import sin, cos, pi, exp, sqrt
from PIL import Image, ImageDraw, ImageFont

cv.setNumThreads(1)
FPS, DURATION = 30, 24
W, H, S = 1920, 1080, 1.
FONTS = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
WHITE, SOFT, ICE, AMBER = (245, 251, 255), (158, 190, 211), (148, 236, 255), (255, 163, 87)


def setup(width):
    global W,H,S
    W,H,S = width,width*9//16,width/1920


def smooth(a,b,x):
    u = min(1.,max(0.,(x-a)/(b-a)))
    return u*u*(3-2*u)


def ease(x):
    return 1-(1-min(1.,max(0.,x)))**4


@lru_cache(8)
def field(n,seed=1):
    return np.random.default_rng(seed).random((6,n),dtype='f')


def spin(x,y,angle):
    c,s = math.cos(angle),math.sin(angle)
    return x*c-y*s, y*c+x*s


def resize(a,w,h,method=cv.INTER_LINEAR):
    return cv.resize(a,(w,h),interpolation=method)


class Light:
    """Three additive spectral layers, projected with a bilinear point spread."""
    def __init__(self):
        self.buf=np.zeros((3,H,W),'f')

    def plot(self,x,y,energy,band=0):
        x=np.asarray(x*S,dtype='f').ravel()
        y=np.asarray(y*S,dtype='f').ravel()
        keep=(x>=0)&(y>=0)&(x<W-1)&(y<H-1)
        x,y=x[keep],y[keep]
        e=np.broadcast_to(energy,keep.shape)[keep]*(S*S)
        i,j=x.astype('i'),y.astype('i')
        dx,dy=x-i.astype('f'),y-j.astype('f')
        idx=i+j*W
        a=self.buf[band].ravel()
        np.add.at(a,idx,e*(1-dx)*(1-dy))
        np.add.at(a,idx+1,e*dx*(1-dy))
        np.add.at(a,idx+W,e*(1-dx)*dy)
        np.add.at(a,idx+W+1,e*dx*dy)

    def flare(self,x,y,p,band=0,span=1):
        if p<=0:return
        b=self.buf[band]
        for length,thick,k in [(690,1.1,1.3),(320,3,1.8),(80,7,2.1),(20,14,3.4),(2,120,.55)]:
            rx,ry=length*span*S,thick*span*S
            i,j=int(x*S),int(y*S)
            l,r=max(0,int(i-3*rx)),min(W,int(i+3*rx)+1)
            u,v=max(0,int(j-3*ry)),min(H,int(j+3*ry)+1)
            if l>=r or u>=v: continue
            ax=(np.arange(l,r,dtype='f')-i)/rx
            ay=(np.arange(u,v,dtype='f')-j)/ry
            b[u:v,l:r]+=p*k*np.outer(exp(-ay**2),exp(-ax**2))

    def film(self,t,base=1.):
        a=cv.merge(tuple(self.buf))
        soft=cv.GaussianBlur(a,(5,5),.82*S)
        full=cv.addWeighted(a,.30,soft,.96,0.)
        for d,sig,gain in [(4,1.65,.56),(12,2.55,.63),(40,3.6,.8)]:
            q=resize(soft,W//d,H//d,cv.INTER_AREA)
            q=cv.GaussianBlur(q,(0,0),sig*S)
            cv.addWeighted(full,1.,resize(q,W,H),gain,0,dst=full)
        # Glacier glass, deep blue and tungsten. An exponential shoulder preserves highlights.
        rgb=cv.transform(full,np.array([[.36,.065,1.42],[.86,.23,.38],[1.,1.26,.075]],'f'))
        small=ambient(W,H)
        cv.addWeighted(rgb,1.,resize(small,W,H),base,0,dst=rgb)
        cv.sqrt(rgb,dst=rgb)
        idx=cv.convertScaleAbs(rgb,alpha=109)
        out=cv.LUT(idx,tonemap())
        return out


@lru_cache(1)
def tonemap():
    x=(np.arange(256)/109)**2
    return np.uint8(np.rint(255*(1-np.exp(-x))**.78))


@lru_cache(1)
def ambient(w,h):
    y,x=np.mgrid[-1:1:108j,-1:1:192j].astype('f')
    q=exp(-1.8*x*x-1.5*y*y)
    return cv.merge((.007+.01*q,.012+.025*q,.028+.06*q))


def stars(L,t,amount=1):
    a,b,c,d,e,f=field(5200,101)
    z=.16+.84*c
    x=(a-.5)*2200+960+35*sin(t*.25)/z
    y=(b-.5)*1380+540+12*cos(t*.36)/z
    l=(.042+1.95*d**9)*(.65+.35*sin(e*20+t*(1+f*3)))*amount
    L.plot(x,y,l)
    L.plot(x[::6],y[::6],l[::6]*.9,2)


def iris(L,t):
    # Pulses travel along many individually twisted filaments in a tilted annulus.
    a,b,c,d,e,f=field(430000,2)
    rise=ease((t-.18)/2.55)
    dive=smooth(4.22,5.85,t)**2
    rad=(22+258*rise+12*t)*(1+3.4*dive)
    tilt=(1-rise)*1.52+.15*sin(.83*t)
    ang=(np.floor(a*2600)/2600)*2*pi
    fuzz=(b-.5)**3*2
    h=sin(ang*13+sin(ang*7)+t*1.9)+.5*sin(ang*31-t*2.8)
    r=1.02+(.68+h*.155+.12*sin(ang*4+t))*c**2.35+fuzz*.18
    theta=ang+.56*(r-1)+.145*t+.038*sin(ang*6+t*1.5)*c
    xx,yy=r*cos(theta),r*sin(theta)
    zz=.12*h*c+.16*fuzz
    yy,zz=spin(yy,zz,tilt)
    xx,yy=spin(xx,yy,-.18*(1-rise))
    scale=rad/(1.08+.24*zz)
    x,y=960+xx*scale,540+yy*scale
    power=(.13+1.6*e**5)*(.23+.77*(1-c))*(.55+.45*sin(ang*9+2*c+t)**2)
    power*=smooth(.1,1.48,t)*(1+1.65*dive)
    L.plot(x,y,power,1)
    L.plot(x[::2],y[::2],power[::2]*(.45+.4*h[::2]**2),0)
    fire=(.5+.5*cos(theta-.56*t-1.8))**36+.78*(.5+.5*cos(theta-.56*t+1.36))**77
    hot=fire>.009
    L.plot(x[hot],y[hot],power[hot]*fire[hot]*3.5,2)
    a,b,c,d,e,f=field(95000,7)
    ring=np.floor(a*14)
    th=b*2*pi
    r=rad*(.938+.025*ring+.05*sin(3*th+t+ring*.6)+.001*c)
    x,y=r*cos(th),r*sin(th)
    y,z=spin(y,r*.14*sin(th*2+ring*.48+t),tilt)
    x,y=spin(x,y,-.18*(1-rise))
    p=(.065+.53*(.5+.5*cos(th*3+t*2+ring))**6)*rise
    L.plot(960+x,540+y,p)
    L.plot(960+x[::7],540+y[::7],p[::7]*1.6,2)
    # Rotating engraved orbital scale.
    a,b,c,d,e,f=field(28000,19)
    k=np.floor(360*a)
    th=k*pi/180+.135*t
    r=rad*(1.61+.024*b+.045*b*(k%10==0))
    L.plot(960+r*cos(th),540+r*sin(th),.13*rise*(.5+.5*cos(4*th))**2)
    L.flare(960,540,(1-rise)*(.13+3*exp(-((t-.48)/.24)**2)),0,.65+.45*rise)
    ph=.56*t+1.8
    L.flare(960+rad*cos(ph),540+rad*sin(ph),.64*rise,2,.39)
    L.flare(960-rad*cos(ph),540-rad*sin(ph),.36*rise,0,.52)


def tide(L,t):
    # Fly over a moving lattice. A narrow amber front crosses each crest.
    a,b,c,d,e,f=field(490000,4)
    v=(np.floor(a*168)/168-t*.103)%1
    u=b*2-1
    z=1.2+v*6.5
    x=u*z*.915
    phase=x*2.3+z*2-t*2.35
    h=.36*sin(phase+.86*sin(z*2.41+t*.67))+.24*cos(x*3-z*1.6+t*1.22)
    h+=.08*cos(6*x+z*5+t*.6)+.11*cos(3*z+t*2)
    h+=.052*(d-.5)**3*8
    h+=.55*exp(-((x-.87*sin(1.4*z-t*.6))/.75)**2)*sin(z*2-t)
    y=(.96-h)*1110/z+335
    x=960+x*1110/z
    x,y=spin(x-960,y-480,.095*sin(t*.92-.5))
    x+=960
    y+=480-125*smooth(3.4,5.2,t)
    p=(.26+1.5*e**5)*(.48+.48*sin(phase*.5+1)**2)*(1.4-v)*np.minimum(v*55,1)
    p*=np.minimum((1-v)*15,1)
    p*=.5+.5*(.5+.5*sin(9*v+t*1.3))**3
    front=exp(-((z-(7.8-t*1.46+.42*sin(1.9*x/300+t)))/.19)**2)
    L.plot(x,y,p*(.6+1.5*h*h))
    L.plot(x[::2],y[::2],p[::2]*2.5,1)
    fire=front>.01
    L.plot(x[fire],y[fire],front[fire]*p[fire]*8,2)
    dust=c<.12
    L.plot(x[dust],y[dust]-f[dust]**5*530,p[dust]*.88)
    L.flare(960+480*sin(t*.87),432-125*smooth(3.4,5.2,t),.49,0,1.25)


def knot(L,t):
    # A torus knot with a twisting ribbon cross section and animated highlight.
    a,b,c,d,e,f=field(470000,8)
    th=a*2*pi
    strand=np.floor(b*182)/181
    v=(strand-.5)*2
    phi=3*th+.6*t
    twist=th*5-.93*t+v*.42
    width=v*.66+.028*(d-.5)**3
    radial=1.63+.84*cos(phi)+width*cos(twist)
    x,y=radial*cos(2*th),radial*sin(2*th)
    z=.96*sin(phi)+width*sin(twist)
    x,z=spin(x,z,.6*t-1.29)
    y,z=spin(y,z,.35*sin(t*1.1)-.15)
    x,y=spin(x,y,-t*.36+.5)
    intro=1-ease(t/1.64)
    end=smooth(4.36,5.74,t)
    r=(149+220*intro+15*sin(t*.88)+end*270)/(1+.098*z)
    x=1280+x*r-end*320-320*intro
    y=548+y*r
    sheen=(.5+.5*cos(th*8+v*1.6+t*1.8))**5
    edge=(.22+.75*abs(v)**8+.66*sheen)*(.5+.55*cos(29*strand+.7*t)**2)
    p=(.22+1.9*c**6)*edge*(1-.21*z)
    # Phase-swept light thread follows the full length of the curve.
    pulse=(.5+.5*cos(th*3-t*3.6))**62
    heat=(.5+.5*sin(3*th+t*1.6+v))**10
    L.plot(x,y,p*(.52+1.68*pulse))
    L.plot(x[::2],y[::2],p[::2]*1.4,1)
    fire=heat>.023
    L.plot(x[fire],y[fire],p[fire]*heat[fire]*4.5,2)
    dust=e<.08
    L.plot(x[dust]+(e[dust]-.04)*1800,y[dust]+(f[dust]-.5)*185,p[dust]*.86)

    # The flare is anchored to a stable point on the knot.
    idx=3113
    L.flare(x[idx],y[idx],.4*(.6+.4*cos(t*3)),0,.48)


def astroid(L,t):
    # A fast flight toward a four-pointed caustic. The paths settle into an Astra monogram.
    a,b,c,d,e,f=field(338000,22)
    q=ease((t-.74)/2.98)
    settle=smooth(2.6,4.12,t)
    theta=a*2*pi
    layer=np.floor(b*102)/101
    phi=theta+.14*sin(t*.9+theta*4+layer*3)
    rad=(.53+.47*layer**.64)
    x,y=cos(phi)**3*rad,sin(phi)**3*rad
    twist=(layer-.66)*(.41+.09*sin(t*1.52))+.068*sin(t*1.43)
    x,y=x*cos(twist)-y*sin(twist),x*sin(twist)+y*cos(twist)
    x,y=spin(x,y,1.82*(1-q))
    z=(c-.57*t)%1
    spread=(.36+1.51*b)/(z+.06)
    u=theta+z*.42+t*.44
    streak=.047*d*(1-q)
    expand=(1-q)*(.32+spread+streak/(z+.065)**2)
    size=390-202*settle
    x=960+size*(x*q+expand*cos(u))
    y=540-193*settle+size*(y*q+expand*sin(u))
    p=(.13+1.29*e**7)*(.35+layer**5+.22*sin(phi*8+t)**2)
    p*=((1-q)*np.minimum(1,12*(1-z))+q)*(.9-.61*settle)
    heat=(.5+.5*cos(4*phi-t*1.37+layer*2))**12
    L.plot(x,y,p)
    L.plot(x[::2],y[::2],p[::2]*1.42,1)
    L.plot(x[::3],y[::3],p[::3]*heat[::3]*6.5,2)
    L.flare(960,540-193*settle,(.18-.13*settle)+1.1*exp(-((t-2.8)/.4)**2),0,.83)
    # Radial star trails leave the frame as the emblem resolves.
    if t<3.41:
        a,b,c,d,e,f=field(2000,10)
        ang=a*2*pi
        depth=(b-t*.65)%1
        r=70/(depth+.031)
        for k in range(18):
            s=r*(1+k*.013)
            L.plot(960+s*cos(ang),540+s*sin(ang),c**8*.55*(1-smooth(1.62,3.41,t)),k%2)


@lru_cache(48)
def lettering(text,font,size,tracking,scale):
    # Cache small antialiased glyph strips, with optical spacing for the logotype.
    ft=ImageFont.truetype(str(FONTS/font),round(size*scale*2))
    width=int(ft.getlength(text)+max(tracking,0)*scale*2*len(text)+size*scale)
    mask=Image.new('L',(width,int(size*scale*3.6)),0)
    pen=ImageDraw.Draw(mask)
    if tracking==0:
        pen.text((0,0),text,font=ft,fill=255)
    else:
        x=size*scale*.25
        for letter in text:
            pen.text((round(x),0),letter,font=ft,fill=255)
            x+=ft.getlength(letter)+tracking*scale*2
    mask=mask.crop(mask.getbbox())
    return np.asarray(mask.resize((max(1,mask.width//2),max(1,mask.height//2)),Image.Resampling.LANCZOS),dtype='f')/255


def type_on(frame,text,x,y,size,opacity,font='segoeui.ttf',space=0,color=WHITE,align='center',wipe=1):
    if opacity<.003:return
    mask=lettering(text,font,size,space,S)
    h,w=mask.shape
    i,j=round(x*S)-(w//2 if align=='center' else 0),round(y*S)-h//2
    dst=frame[j:j+h,i:i+w]
    alpha=mask*opacity
    if wipe<1:
        alpha*=np.clip((wipe*1.24-np.linspace(0,1,w))/.24,0,1)
    dst[:]=dst+(np.array(color,'f')-dst)*alpha[:,:,None]


def chapter(a,t,at,until,caption,title,x,y,center=False):
    align='center' if center else 'left'
    intro=ease((t-at)/1.1)
    leave=smooth(until-.46,until,t)
    op=intro*(1-leave)
    type_on(a,caption,x,y,24,op,'consola.ttf',4,ICE,align,intro)
    for k,ch in enumerate(title):
        u=ease((t-at-.09-k*.069)/.87)
        pos=x+98*k-(len(title)-1)*49*center
        type_on(a,ch,pos,y+99+49*(1-u)-20*leave,83,u*(1-leave),'msyh.ttc',0,WHITE,align)


def titles(a,t):
    if t<5.55:
        q=ease((t-1.03)/1.31)
        op=q*(1-smooth(4.18,4.95,t))
        type_on(a,'GPT-6.3',960,443,37,op,'segoeui.ttf',10,ICE,wipe=q)
        for i,(ch,dx) in enumerate(zip('Astra',[-137,-48,15,76,148])):
            u=ease((t-1.17-i*.063)/.9)
            type_on(a,ch,960+dx*(1+.28*(1-u)),569+[0,15,6,15,15][i]+58*(1-u),
                    167,op*u,'segoeuil.ttf')
    elif t<10.6:
        # Upper gradient creates negative space above the moving horizon.
        fade=smooth(5.56,6.26,t)*(1-smooth(9.6,10.55,t))
        n=int(445*S)
        a[:n]=a[:n]*np.linspace(1-.73*fade,1,n,dtype='f')[:,None,None]
        chapter(a,t,5.8,10.02,'01   /   SIGNAL','捕捉每一束微光',960,122,True)
    elif t<16.2:
        op=smooth(10.85,11.65,t)*(1-smooth(14.85,15.77,t))
        n=int(915*S)
        a[:,:n]=a[:,:n]*np.linspace(1-.77*op,1,n,dtype='f')[None,:,None]
        chapter(a,t,11.12,15.46,'02   /   SYNTHESIS','让想法成形',148,436)
    else:
        q=ease((t-20.02)/1.04)
        type_on(a,'GPT-6.3 Astra',960,631+47*(1-q),148,q,'segoeuisl.ttf',-3,WHITE,wipe=q)
        q=ease((t-20.55)/1.05)
        type_on(a,'从提问，到创造',960,799+20*(1-q),40,q,'msyh.ttc',10,SOFT,wipe=q)
        type_on(a,'C O N C E P T   F I L M',960,997,17,q*.8,'consola.ttf',1,SOFT)


def frame(t):
    L=Light()
    stars(L,t,.85)
    if t<5.55:
        iris(L,t)
    elif t<10.6:
        tide(L,t-5.55)
    elif t<16.2:
        knot(L,t-10.6)
    else:
        astroid(L,t-16.2)
    flash=0.
    for cut,k in [(5.55,1.),(10.6,.86),(16.2,.73)]:
        v=k*math.exp(-((t-cut)/.133)**2)
        if v>.0001:
            L.flare(960,540,v*7,0,2.24)
            flash+=v
    a=L.film(t)
    titles(a,t)
    if flash>.003:
        a=cv.addWeighted(a,1-.38*flash,a,0,167*flash)
    shade=(.22+.78*smooth(0,.39,t))*(1-smooth(23.21,24.,t))
    if shade<1:
        a=cv.convertScaleAbs(a,alpha=shade)
    return a


def segment(task):
    start,end,width,directory=task
    setup(width)
    dest=Path(directory)/f'shot-{start:04d}.mp4'
    command=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-video_size',f'{W}x{H}','-r',str(FPS),'-i','pipe:0','-an','-vcodec','libx264',
             '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
             '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
             '-threads','2','-crf','16','-preset','veryfast',str(dest)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as p:
        for i in range(start,end):
            p.stdin.write(memoryview(frame(i/FPS)))
        p.stdin.close()
        if p.wait():raise RuntimeError('FFmpeg segment failed')
    return dest.name


def render(width,jobs,folder):
    start=time.monotonic()
    tasks=[(i,min(i+60,FPS*DURATION),width,folder) for i in range(0,FPS*DURATION,60)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        paths=[]
        for n,name in enumerate(pool.map(segment,tasks),1):
            paths.append("file '"+name+"'")
            print(f'{n}/{len(tasks)} segments, {time.monotonic()-start:.1f}s',flush=True)
    (folder/'shots.txt').write_text('\n'.join(paths),encoding='utf-8')


def effects(path):
    """Non-musical Foley: band-limited turbulence, actuator clicks and pressure transients."""
    from scipy.signal import butter, sosfilt
    rate=48000
    rng=np.random.default_rng(63)
    mix=np.zeros((DURATION*rate,2),float)

    def wind(n,low,high):
        filt=butter(3,[low,high],btype='bandpass',fs=rate,output='sos')
        y=sosfilt(filt,rng.standard_normal(n))
        return y/(np.std(y)+1e-9)

    def place(at,sound,pan=0):
        i=round(at*rate)
        n=min(len(sound),len(mix)-i)
        if n<=0:return
        pos=np.clip(np.broadcast_to(pan,sound.shape)[:n],-1,1)
        mix[i:i+n,0]+=sound[:n]*sqrt(.5-.5*pos)
        mix[i:i+n,1]+=sound[:n]*sqrt(.5+.5*pos)

    def sweep(peak,pre,tail,gain,direction=1):
        t=np.arange(round(rate*(pre+tail)))/rate-pre
        env=np.where(t<0,np.maximum(0,1+t/pre)**3,np.exp(-5*t/tail))
        pan=direction*.88*np.tanh(t*4)
        for low,high,k in [(40,155,.58),(180,800,.32),(840,3600,.14),(4400,12000,.043)]:
            place(peak-pre,wind(len(t),low,high)*env**(1+low/3300)*gain*k,pan)
        place(peak-pre,wind(len(t),70,360)*env*gain*.3,-pan)

    def shock(at,gain):
        t=np.arange(2*rate)/rate
        pressure=sin(2*pi*(32*t+6.7*(1-exp(-13*t))))
        envelope=(1-exp(-500*t))*exp(-4.7*t)
        place(at,gain*pressure*envelope)
        place(at,gain*wind(len(t),32,105)*exp(-3.2*t)*.36)
        place(at,gain*wind(len(t),220,4900)*exp(-92*t)*.21)
        for delay,pan in [(.083,-.76),(.139,.8),(.224,-.64)]:
            place(at+delay,gain*.075*wind(len(t),180,2300)*exp(-13*t),pan)

    def click(at,gain,pan):
        t=np.arange(3600)/rate
        place(at,gain*wind(len(t),1500,10200)*exp(-252*t),pan)
        place(at+.017,gain*.65*wind(len(t),320,2600)*exp(-143*t),pan*.46)

    # Diffuse air pressure follows the camera, with space between the transitions.
    t=np.arange(len(mix))/rate
    breathing=.24+.4*exp(-((t-7.6)/2.5)**2)+.56*exp(-((t-17.3)/2.5)**2)
    for p in [-.82,.82]:
        place(0,wind(len(t),34,130)*breathing*.12,p)
        place(0,wind(len(t),310,2100)*breathing*.033,p)
    for hit,pre,tail,g,d in [(.46,.45,1.64,.43,1),(1.57,.66,1.34,.16,-1),
                              (5.52,1.58,2.1,.76,-1),(8.75,1.98,1.63,.34,1),
                              (10.57,.96,1.93,.55,1),(12.95,1.42,1.61,.26,-1),
                              (16.14,1.65,2.69,.82,1),(18.91,1.26,1.87,.5,-1),
                              (20.21,.6,1.7,.21,1)]:
        sweep(hit,pre,tail,g,d)
    for at,g in [(.43,.71),(5.55,1.),(10.6,.83),(16.2,1.08),(19.02,.63),(20.29,.32)]:
        shock(at,g)
    for at,pan in [(.17,0),(1.17,-.4),(1.31,.4),(6.04,-.49),(11.32,-.58),(20.07,0)]:
        click(at,.18,pan)
    for at,length,count in [(2.3,1.5,16),(6.25,3.47,41),(11.72,3.2,31),(16.25,2.6,62)]:
        for _ in range(count):
            offset=rng.uniform(0,length)
            click(at+offset,rng.uniform(.012,.072)*sin(pi*offset/length),rng.uniform(-1,1))
    mix*=np.minimum(1,t*13)[:,None]*np.clip((DURATION-.16-t)/1.58,0,1)[:,None]
    mix=np.tanh(mix*1.28)
    pcm=np.round(28700*mix/np.max(abs(mix))).astype('<i2')
    with wave.open(str(path),'wb') as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(pcm.tobytes())


def finish(folder,dest):
    effects(folder/'effects.wav')
    subprocess.run(['ffmpeg','-nostdin','-y','-loglevel','error','-f','concat','-safe','0',
                    '-i',str(folder/'shots.txt'),'-i',str(folder/'effects.wav'),
                    '-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','256k',
                    '-ar','48000','-movflags','+faststart','-metadata',
                    'title=GPT-6.3 Astra | Concept Film',str(dest)],check=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--width',type=int,default=1920)
    cli.add_argument('--jobs',type=int,default=3)
    cli.add_argument('--still',type=float,metavar='SECONDS')
    cli.add_argument('--output',type=Path,default=Path('dist/GPT-6.3-Astra.mp4'))
    args=cli.parse_args()
    if args.width<640 or args.width%32 or args.jobs<1:
        cli.error('Width must be a multiple of 32 (at least 640). Jobs must be positive.')
    dest=args.output.resolve()
    dest.parent.mkdir(exist_ok=True,parents=True)
    if args.still is not None:
        if not 0<=args.still<DURATION:cli.error('Choose a time in [0,24).')
        setup(args.width)
        dest=dest.with_suffix('.png')
        Image.fromarray(frame(args.still)).save(dest)
    else:
        with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
            folder=Path(directory)
            render(args.width,args.jobs,folder)
            finish(folder,dest)
    print(dest)


if __name__=='__main__':
    main()

