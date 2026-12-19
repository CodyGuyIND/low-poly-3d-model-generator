#!/usr/bin/env python3
import os, json, zipfile, math, random
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

ROOT=os.path.expanduser("./output/")
random.seed(7); np.random.seed(7)
_tex={}
def tex(color):
    if color in _tex: return _tex[color]
    c=np.array(color,float); img=np.ones((128,128,3))*c
    noise=np.random.normal(0,10,(128,128,1)); img=np.clip(img+noise,0,255).astype('uint8')
    # subtle stripes
    img[::16]=np.clip(img[::16]*0.85,0,255)
    im=Image.fromarray(img); _tex[color]=im; return im

def mesh(geom,color):
    # UVs: simple planar from xy normalized
    v=geom.vertices; uv=np.zeros((len(v),2))
    for i,ax in enumerate([0,2]):
        lo,hi=v[:,ax].min(),v[:,ax].max(); uv[:,i]=(v[:,ax]-lo)/max(hi-lo,1e-6)
    mat=PBRMaterial(name=f"Mat_{color[0]}_{color[1]}_{color[2]}", baseColorTexture=tex(color), roughnessFactor=0.85, metallicFactor=0.0)
    geom.visual=TextureVisuals(uv=uv, material=mat)
    return geom

def T(g,x=0,y=0,z=0,rx=0,ry=0,rz=0):
    # y is up in our design; trimesh z up -> build in xyz with z up directly: params x,y(depth),z(up)
    m=np.eye(4)
    for ang,ax in [(rx,[1,0,0]),(ry,[0,1,0]),(rz,[0,0,1])]:
        if ang: m=trimesh.transformations.rotation_matrix(math.radians(ang),ax)@m
    m[:3,3]=[x,y,z]; g.apply_transform(m); return g

def box(sx,sy,sz,x,y,z,c,rx=0,ry=0,rz=0):
    return mesh(T(trimesh.creation.box(extents=[sx,sy,sz]),x,y,z,rx,ry,rz),c)
def cyl(r,h,x,y,z,c,rx=0,ry=0,rz=0,seg=12):
    return mesh(T(trimesh.creation.cylinder(radius=r,height=h,sections=seg),x,y,z,rx,ry,rz),c)
def cone(r,h,x,y,z,c,rx=0,ry=0,rz=0,seg=12):
    g=trimesh.creation.cone(radius=r,height=h,sections=seg); g.apply_translation([0,0,-h/2])
    return mesh(T(g,x,y,z,rx,ry,rz),c)
def sph(r,x,y,z,c,sx=1,sy=1,sz=1):
    g=trimesh.creation.icosphere(subdivisions=2,radius=r); g.apply_scale([sx,sy,sz])
    return mesh(T(g,x,y,z),c)
def tor(R,r,x,y,z,c,rx=0,ry=0,rz=0):
    g=trimesh.creation.torus(major_radius=R,minor_radius=r,major_sections=16,minor_sections=8)
    return mesh(T(g,x,y,z,rx,ry,rz),c)

# palette helpers
WOOD=(139,94,60); DWOOD=(101,67,50); STONE=(150,150,155); DARK=(60,60,66)
RED=(196,60,50); GREEN=(74,140,74); BLUE=(70,110,180); SAND=(220,190,130)
WHITE=(240,240,238); GOLD=(220,175,60); BROWN=(120,80,50); LEAF=(60,150,80)

# ---- archetype builders: each returns list of meshes, ground z=0 ----
def house(wall,roof):
    p=[box(1.6,1.4,1.1,0,0,0.55,wall),box(0.45,0.06,0.75,0,-0.72,0.38,DWOOD),
       box(0.35,0.06,0.35,-0.5,-0.72,0.7,(255,220,130)),box(0.35,0.06,0.35,0.5,-0.72,0.7,(255,220,130))]
    # prism roof via rotated boxes
    p+=[box(1.85,0.95,0.09,0,-0.38,1.38,roof,rx=38),box(1.85,0.95,0.09,0,0.38,1.38,roof,rx=-38),
        box(0.25,0.25,0.6,0.55,0.3,1.55,STONE)]
    return p
def tower(c,roof):
    return [cyl(0.55,1.9,0,0,0.95,c,seg=14),cone(0.75,0.8,0,0,2.3,roof,seg=14),
            box(0.35,0.08,0.6,0,-0.55,0.3,DWOOD),box(0.25,0.08,0.35,0,-0.55,1.3,(255,220,130)),
            cyl(0.62,0.18,0,0,1.85,DARK,seg=14)]
def tree(leaf,trunk=BROWN,snow=False):
    p=[cyl(0.13,0.7,0,0,0.35,trunk),cone(0.75,1.1,0,0,1.15,leaf,seg=10),cone(0.55,0.95,0,0,1.75,leaf,seg=10),cone(0.35,0.8,0,0,2.3,leaf,seg=10)]
    if snow: p+=[cone(0.4,0.5,0,0,2.45,WHITE,seg=10)]
    return p
def palm():
    p=[cyl(0.11,1.7,0,0,0.85,BROWN,ry=10)]
    for a in range(6):
        ang=a*60; x=0.55*math.cos(math.radians(ang)); y=0.55*math.sin(math.radians(ang))
        p.append(box(1.05,0.16,0.05,x+0.18,y,1.85,LEAF,rz=ang,ry=-22))
    p+=[sph(0.13,0.18,0.12,1.62,BROWN),sph(0.13,0.3,-0.1,1.6,BROWN)]
    return p
def barrel(c=WOOD,band=DARK):
    return [cyl(0.42,0.95,0,0,0.48,c,seg=14),tor(0.43,0.035,0,0,0.25,band),tor(0.45,0.035,0,0,0.55,band),tor(0.43,0.035,0,0,0.85,band)]
def crate(c=WOOD,fill=None):
    p=[box(0.85,0.85,0.65,0,0,0.33,c),box(0.92,0.92,0.09,0,0,0.68,DWOOD)]
    if fill:
        for i in range(7):
            p.append(sph(0.14,random.uniform(-0.28,0.28),random.uniform(-0.28,0.28),0.78,fill))
    return p
def table(top=WOOD,leg=DWOOD):
    p=[box(1.5,0.9,0.09,0,0,0.78,top)]
    for x in(-0.65,0.65):
        for y in(-0.35,0.35): p.append(box(0.1,0.1,0.75,x,y,0.38,leg))
    return p
def chair(c=WOOD):
    p=[box(0.6,0.6,0.08,0,0,0.48,c),box(0.6,0.08,0.75,0,0.28,0.9,c)]
    for x in(-0.24,0.24):
        for y in(-0.24,0.24): p.append(box(0.08,0.08,0.48,x,y,0.24,DWOOD))
    return p
def bench(c=WOOD):
    p=[box(1.6,0.5,0.09,0,0,0.5,c),box(1.6,0.08,0.45,0,0.24,0.85,c)]
    for x in(-0.7,0.7): p.append(box(0.1,0.45,0.5,x,0,0.25,DARK))
    return p
def lamp(post=DARK,glow=(255,215,120)):
    return [cyl(0.3,0.12,0,0,0.06,post),cyl(0.06,1.7,0,0,0.95,post),box(0.34,0.34,0.42,0,0,1.95,glow),cone(0.32,0.28,0,0,2.3,post,seg=4)]
def pot(c,plant=True):
    p=[cyl(0.34,0.5,0,0,0.25,c,seg=12),tor(0.35,0.05,0,0,0.5,c)]
    if plant:
        p+=[sph(0.38,0,0,0.85,LEAF),sph(0.1,0.25,0.1,1.05,RED),sph(0.1,-0.25,-0.05,1.0,(255,180,60)),sph(0.1,0.05,-0.28,1.08,(240,130,180))]
    return p
def campfire():
    p=[cyl(0.55,0.12,0,0,0.06,STONE,seg=12)]
    for a in range(8):
        p.append(sph(0.14,0.52*math.cos(a*0.785),0.52*math.sin(a*0.785),0.12,STONE))
    p+=[cyl(0.07,0.8,0,0,0.18,BROWN,rx=90,rz=20),cyl(0.07,0.8,0,0,0.2,BROWN,rx=90,rz=110),
        cone(0.3,0.75,0,0,0.55,(255,130,40),seg=8),cone(0.17,0.5,0,0,0.5,(255,200,70),seg=8)]
    return p
def tent(c):
    return [box(1.7,1.15,0.08,0,-0.42,0.62,c,rx=48),box(1.7,1.15,0.08,0,0.42,0.62,c,rx=-48),
            box(0.55,0.06,0.8,0,-0.78,0.4,DARK),cyl(0.04,1.15,0.85,0,0.58,DWOOD),cyl(0.04,1.15,-0.85,0,0.58,DWOOD)]
def cart():
    p=[box(1.5,0.95,0.45,0,0,0.75,WOOD),box(1.5,0.08,0.35,0,-0.5,1.05,DWOOD),box(1.5,0.08,0.35,0,0.5,1.05,DWOOD)]
    for x in(-0.55,0.55):
        for y in(-0.55,0.55): p.append(cyl(0.34,0.09,x,y,0.34,DWOOD,rx=90,seg=14))
    p+=[sph(0.42,0,0,1.15,(235,205,120),sz=0.65)]
    return p
def well():
    return [cyl(0.55,0.75,0,0,0.38,STONE,seg=14),cyl(0.46,0.06,0,0,0.72,(60,120,200),seg=14),
            box(0.1,0.1,1.25,-0.6,0,0.95,DWOOD),box(0.1,0.1,1.25,0.6,0,0.95,DWOOD),
            box(1.5,0.8,0.08,0,-0.28,1.72,RED,rx=35),box(1.5,0.8,0.08,0,0.28,1.72,RED,rx=-35),
            cyl(0.07,1.2,0,0,1.35,BROWN,rz=90)]
def fence(c=WOOD):
    p=[]
    for i,x in enumerate([-0.8,-0.4,0,0.4,0.8]): p.append(box(0.13,0.06,0.95,x,0,0.48,c))
    p+=[box(1.85,0.06,0.13,0,-0.05,0.35,c),box(1.85,0.06,0.13,0,-0.05,0.72,c)]
    return p
def shelf(c=WOOD,items=(RED,BLUE,GREEN,GOLD)):
    p=[box(0.09,0.45,1.7,-0.65,0,0.85,c),box(0.09,0.45,1.7,0.65,0,0.85,c)]
    for z in(0.12,0.68,1.24,1.72): p.append(box(1.4,0.45,0.08,0,0,z,c))
    for row,z in enumerate([0.42,0.98,1.5]):
        for i in range(5): p.append(box(0.16,0.3,0.42,-0.48+i*0.24,0,z,items[(i+row)%len(items)]))
    return p
def cannon():
    return [cyl(0.2,1.5,0,0,0.75,DARK,ry=78,seg=14),sph(0.24,-0.68,0,0.55,DARK),
            box(0.9,0.7,0.35,-0.1,0,0.42,DWOOD),
            cyl(0.32,0.1,-0.25,-0.42,0.32,BROWN,rx=90,seg=14),cyl(0.32,0.1,-0.25,0.42,0.32,BROWN,rx=90,seg=14),
            sph(0.2,0.75,0.45,0.2,DARK),sph(0.2,0.75,0.05,0.2,DARK),sph(0.2,0.75,0.25,0.52,DARK)]
def boat(hull,sail=WHITE):
    return [box(2.0,0.8,0.55,0,0,0.45,hull),box(0.7,0.65,0.5,1.15,0,0.55,hull,rz=0,ry=-18),
            box(1.9,0.9,0.1,0,0,0.78,DWOOD),cyl(0.06,1.9,-0.1,0,1.7,DWOOD),
            box(0.06,0.95,1.15,0.05,0,1.85,sail),box(0.5,0.05,0.3,-0.1,0,2.72,RED)]
def anchor():
    return [cyl(0.09,1.7,0,0,0.95,DARK),tor(0.22,0.06,0,0,1.95,DARK,rx=90),
            box(0.95,0.09,0.09,0,0,1.55,DWOOD),
            box(0.85,0.1,0.1,-0.38,0,0.32,DARK,ry=38),box(0.85,0.1,0.1,0.38,0,0.32,DARK,ry=-38),
            cone(0.18,0.4,-0.72,0,0.55,DARK,ry=50,seg=8),cone(0.18,0.4,0.72,0,0.55,DARK,ry=-50,seg=8)]
def snowman():
    return [sph(0.55,0,0,0.5,WHITE,sz=0.9),sph(0.4,0,0,1.25,WHITE),sph(0.28,0,0,1.82,WHITE),
            cone(0.07,0.4,0,-0.38,1.82,(255,130,40),rx=-90,seg=8),
            sph(0.045,-0.1,-0.25,1.92,DARK),sph(0.045,0.1,-0.25,1.92,DARK),
            cyl(0.3,0.07,0,0,2.08,DARK,seg=14),cyl(0.2,0.32,0,0,2.26,DARK,seg=14),
            cyl(0.035,0.85,-0.62,0,1.45,BROWN,ry=55),cyl(0.035,0.85,0.62,0,1.45,BROWN,ry=-55),
            tor(0.3,0.09,0,0,1.58,RED)]
def igloo():
    p=[sph(0.95,0,0,0.15,WHITE,sz=0.78),box(0.55,0.7,0.65,0,-0.95,0.33,(225,240,250)),box(0.4,0.08,0.45,0,-1.28,0.24,DARK)]
    for z,r in[(0.35,0.92),(0.62,0.8)]: p.append(tor(r,0.03,0,0,z,(200,225,245)))
    return p
def sled(c=RED):
    p=[box(1.5,0.75,0.1,0,0,0.42,c),box(0.45,0.75,0.1,0.85,0,0.58,c,ry=-35)]
    for y in(-0.32,0.32):
        p+=[box(1.7,0.07,0.07,0,y,0.08,DARK),box(0.08,0.08,0.32,-0.6,y,0.26,DWOOD),box(0.08,0.08,0.32,0.6,y,0.26,DWOOD)]
    return p
def crystal(c):
    return [cone(0.34,1.5,-0.25,0,0.75,c,ry=10,seg=6),cone(0.26,1.05,0.3,0.15,0.52,c,ry=-14,seg=6),
            cone(0.2,0.75,0.05,-0.35,0.38,c,rx=12,seg=6),cyl(0.62,0.22,0,0,0.11,STONE,seg=10)]
def rocket():
    p=[cyl(0.42,1.7,0,0,1.15,WHITE,seg=16),cone(0.42,0.75,0,0,2.38,RED,seg=16),
       cyl(0.2,0.1,0,-0.42,1.55,(90,180,230),rx=90,seg=14)]
    for a in(0,120,240):
        x=0.48*math.cos(math.radians(a)); y=0.48*math.sin(math.radians(a))
        p.append(box(0.08,0.5,0.75,x,y,0.55,RED,rz=a))
    p+=[cone(0.26,0.65,0,0,0.05,(255,160,60),rx=180,seg=12)]
    return p
def robot(body,accent):
    return [box(0.75,0.55,0.85,0,0,0.95,body),box(0.6,0.5,0.55,0,0,1.68,body),
            box(0.42,0.06,0.2,0,-0.27,1.72,(80,220,255)),
            cyl(0.04,0.4,0,0,2.15,DARK),sph(0.09,0,0,2.38,accent),
            box(0.2,0.2,0.75,-0.52,0,0.95,accent),box(0.2,0.2,0.75,0.52,0,0.95,accent),
            box(0.24,0.28,0.55,-0.22,0,0.28,DARK),box(0.24,0.28,0.55,0.22,0,0.28,DARK),
            cyl(0.16,0.08,0,-0.3,1.05,accent,rx=90,seg=14)]
def console_():
    return [box(1.5,0.7,0.85,0,0,0.43,DARK),box(1.35,0.08,0.85,0,-0.18,1.25,(50,90,110),rx=-18),
            box(1.1,0.05,0.55,0,-0.24,1.3,(80,220,200),rx=-18)]
def drone(c):
    p=[box(0.55,0.55,0.22,0,0,0.75,c),sph(0.14,0,-0.3,0.68,DARK)]
    for x in(-0.55,0.55):
        for y in(-0.55,0.55):
            p+=[cyl(0.05,0.18,x,y,0.85,DARK),box(0.62,0.09,0.03,x,y,0.96,STONE,rz=25)]
    return p
def stall(awning):
    p=table()+[box(0.09,0.09,1.55,-0.8,-0.45,1.15,DWOOD),box(0.09,0.09,1.55,0.8,-0.45,1.15,DWOOD),
               box(0.09,0.09,1.55,-0.8,0.45,1.15,DWOOD),box(0.09,0.09,1.55,0.8,0.45,1.15,DWOOD)]
    for i in range(5):
        p.append(box(0.38,1.25,0.06,-0.76+i*0.38,0,2.0,awning if i%2==0 else WHITE,rx=14))
    for i,c in enumerate([RED,(255,170,50),GREEN]): p.append(sph(0.17,-0.45+i*0.45,0,0.98,c))
    return p
def signpost(c=WOOD,board=RED):
    return [cyl(0.08,1.8,0,0,0.9,c),box(1.05,0.07,0.3,0.28,0,1.55,board,rz=6),box(0.9,0.07,0.28,-0.22,0,1.18,board,rz=-8),cone(0.16,0.3,0,0,1.95,DWOOD,seg=8)]
def cauldron():
    return [sph(0.58,0,0,0.58,DARK,sz=0.85),cyl(0.5,0.08,0,0,0.98,(90,220,120),seg=16),
            sph(0.13,-0.2,0.1,1.08,(140,255,160)),sph(0.1,0.25,-0.12,1.06,(140,255,160)),
            cyl(0.06,0.45,-0.4,0,0.2,DARK,ry=25),cyl(0.06,0.45,0.4,0,0.2,DARK,ry=-25),
            cyl(0.04,1.0,0.35,0,1.25,BROWN,ry=-30)]
def coffin(c=DWOOD):
    return [box(0.75,1.9,0.42,0,0,0.25,c),box(0.95,0.8,0.42,0,0.45,0.25,c),box(0.6,1.7,0.1,0,0,0.5,(90,60,45)),
            box(0.12,0.55,0.06,0,0.35,0.58,GOLD),box(0.38,0.12,0.06,0,0.42,0.58,GOLD)]
def pumpkin():
    p=[sph(0.55,0,0,0.48,(240,130,35),sz=0.85),cyl(0.09,0.3,0,0,1.0,GREEN,ry=12)]
    for a in range(6):
        p.append(tor(0.5,0.035,0,0,0.48,(215,105,25),ry=a*30))
    p+=[box(0.13,0.06,0.13,-0.2,-0.5,0.58,DARK,rz=45),box(0.13,0.06,0.13,0.2,-0.5,0.58,DARK,rz=45),
        box(0.45,0.06,0.1,0,-0.52,0.32,DARK)]
    return p
def gravestone():
    return [box(0.85,0.18,1.15,0,0,0.62,STONE),cyl(0.43,0.18,0,0,1.2,STONE,rx=90,seg=14),
            box(1.05,0.5,0.18,0,0,0.09,(120,120,125)),box(0.5,0.05,0.09,0,-0.11,0.85,DARK),box(0.09,0.05,0.45,0,-0.11,0.72,DARK)]
def torii():
    return [cyl(0.13,2.0,-0.75,0,1.0,RED,seg=12),cyl(0.13,2.0,0.75,0,1.0,RED,seg=12),
            box(2.3,0.22,0.28,0,0,2.12,RED),box(1.9,0.16,0.2,0,0,1.68,RED),box(0.18,0.18,0.55,0,0,1.9,RED)]
def bridge(c=RED):
    p=[]
    for i in range(7):
        x=-0.95+i*0.32; z=0.35+0.45*math.sin(i/6*math.pi)
        p.append(box(0.34,0.95,0.09,x,0,z,c,ry=math.degrees(math.cos(i/6*math.pi))*0.55))
    for y in(-0.45,0.45):
        for i in range(4):
            x=-0.85+i*0.57; z=0.55+0.45*math.sin((i+0.5)/4*math.pi)
            p.append(box(0.08,0.08,0.55,x,y,z,DWOOD))
    return p
def windmill():
    p=[cyl(0.62,2.0,0,0,1.0,(235,225,205),seg=12),cone(0.78,0.7,0,0,2.35,BROWN,seg=12),box(0.4,0.08,0.7,0,-0.62,0.36,DWOOD)]
    for a in(0,90,180,270):
        x=0.72*math.cos(math.radians(a)); z=2.05+0.72*math.sin(math.radians(a))
        p.append(box(1.35,0.06,0.34,x,-0.72,z,WHITE,ry=-a))
    p.append(sph(0.14,0,-0.75,2.05,DWOOD))
    return p
def fridge(c):
    return [box(0.95,0.8,1.9,0,0,0.95,c),box(0.85,0.05,0.05,0,-0.42,1.35,STONE),
            box(0.06,0.06,0.55,0.36,-0.44,1.05,STONE),box(0.06,0.06,0.35,0.36,-0.44,1.58,STONE)]
def stove():
    p=[box(1.05,0.85,0.95,0,0,0.48,WHITE),box(0.8,0.05,0.55,0,-0.44,0.42,DARK)]
    for x in(-0.26,0.26):
        for y in(-0.2,0.2): p.append(cyl(0.16,0.05,x,y,0.98,DARK,seg=14))
    p+=[cyl(0.24,0.28,-0.26,-0.2,1.14,STONE,seg=14),cyl(0.2,0.05,-0.26,-0.2,1.3,DARK,seg=14)]
    return p
def gift(c,ribbon):
    return [box(0.8,0.8,0.65,0,0,0.33,c),box(0.88,0.88,0.14,0,0,0.72,c),
            box(0.16,0.9,0.7,0,0,0.4,ribbon),box(0.9,0.16,0.7,0,0,0.4,ribbon),
            tor(0.16,0.05,-0.14,0,0.88,ribbon,ry=35),tor(0.16,0.05,0.14,0,0.88,ribbon,ry=-35)]
def cactus():
    return [cyl(0.3,1.7,0,0,0.85,(70,160,90),seg=12),sph(0.3,0,0,1.7,(70,160,90)),
            cyl(0.16,0.75,-0.48,0,1.05,(70,160,90),seg=10),cyl(0.16,0.55,-0.36,0,0.78,(70,160,90),rz=90,seg=10),
            cyl(0.16,0.6,0.48,0,1.25,(70,160,90),seg=10),cyl(0.16,0.55,0.36,0,1.0,(70,160,90),rz=90,seg=10),
            sph(0.12,0,0,2.02,(245,130,170))]
def pyramid():
    return [cone(1.15,1.35,0,0,0.68,SAND,seg=4),box(0.4,0.1,0.55,0,-0.72,0.28,DARK)]
def umbrella(c):
    p=[cyl(0.045,1.8,0,0,0.9,WHITE),cone(1.05,0.45,0,0,1.95,c,seg=12)]
    for a in range(6):
        p.append(box(0.5,0.28,0.04,0.62*math.cos(a*1.047),0.62*math.sin(a*1.047),1.86,WHITE,rz=math.degrees(a*1.047),ry=-24))
    return p
def sandcastle():
    return [box(1.3,1.0,0.55,0,0,0.28,SAND),cyl(0.32,0.95,-0.55,-0.3,0.48,SAND,seg=12),cyl(0.32,0.95,0.55,-0.3,0.48,SAND,seg=12),
            cyl(0.38,1.25,0,0.25,0.63,SAND,seg=12),cone(0.4,0.45,0,0.25,1.48,RED,seg=12),
            box(0.35,0.08,0.45,0,-0.52,0.23,DARK)]
def surfboard(c):
    return [sph(0.42,0,0,1.0,c,sx=0.75,sy=0.16,sz=2.4),box(0.16,0.05,1.7,0,-0.09,1.0,WHITE)]
def hydrant():
    return [cyl(0.26,0.85,0,0,0.48,RED,seg=12),sph(0.27,0,0,0.92,RED,sz=0.7),cyl(0.34,0.14,0,0,0.07,RED,seg=12),
            cyl(0.13,0.3,-0.32,0,0.62,RED,rz=90,seg=10),cyl(0.13,0.3,0.32,0,0.62,RED,rz=90,seg=10),cyl(0.1,0.14,0,0,1.12,GOLD,seg=8)]
def mailbox(c):
    return [box(0.1,0.1,0.95,0,0,0.48,DWOOD),box(0.85,0.5,0.5,0,0,1.2,c),cyl(0.26,0.85,0,0,1.45,c,rz=90,seg=12),
            box(0.06,0.35,0.28,0.46,0,1.35,RED)]
def cone_traffic():
    return [box(0.65,0.65,0.08,0,0,0.04,(240,110,40)),cone(0.34,0.95,0,0,0.55,(240,110,40),seg=14),
            cyl(0.24,0.2,0,0,0.52,WHITE,seg=14)]
def cage():
    p=[box(1.1,1.1,0.1,0,0,0.05,DARK),box(1.1,1.1,0.1,0,0,1.45,DARK)]
    for x in(-0.5,-0.25,0,0.25,0.5):
        p+=[cyl(0.035,1.4,x,-0.52,0.75,STONE),cyl(0.035,1.4,x,0.52,0.75,STONE),
            cyl(0.035,1.4,-0.52,x,0.75,STONE),cyl(0.035,1.4,0.52,x,0.75,STONE)]
    return p
def torch_stand():
    return [cyl(0.32,0.12,0,0,0.06,DARK,seg=12),cyl(0.06,1.45,0,0,0.8,DARK),
            cyl(0.2,0.3,0,0,1.62,BROWN,seg=10),cone(0.2,0.55,0,0,2.0,(255,140,45),seg=8),cone(0.11,0.38,0,0,1.98,(255,205,80),seg=8)]
def potion(c):
    return [sph(0.34,0,0,0.36,c,sz=1.05),cyl(0.13,0.4,0,0,0.85,c,seg=12),cyl(0.15,0.16,0,0,1.1,BROWN,seg=10),
            sph(0.09,-0.15,-0.28,0.45,WHITE)]
def anvil():
    return [box(0.75,0.55,0.5,0,0,0.25,DWOOD),box(0.55,0.4,0.3,0,0,0.65,DARK),
            box(1.25,0.42,0.32,0,0,0.95,(95,100,110)),cone(0.2,0.65,0.85,0,0.95,(95,100,110),ry=-90,seg=10)]
def toolbox(c):
    return [box(1.05,0.55,0.5,0,0,0.28,c),box(1.1,0.6,0.14,0,0,0.6,c),tor(0.32,0.05,0,0,0.78,DARK,rx=0),
            box(0.3,0.06,0.16,0,-0.3,0.45,GOLD)]
def fountain():
    return [cyl(0.95,0.4,0,0,0.2,STONE,seg=16),cyl(0.85,0.08,0,0,0.42,(80,170,230),seg=16),
            cyl(0.18,0.95,0,0,0.85,STONE,seg=12),cyl(0.5,0.16,0,0,1.35,STONE,seg=14),
            cyl(0.45,0.06,0,0,1.45,(80,170,230),seg=14),sph(0.16,0,0,1.68,(160,220,250))]
def hedge():
    return [box(1.7,0.65,0.8,0,0,0.42,(55,130,70)),sph(0.42,-0.6,0,0.85,(65,145,80)),sph(0.45,0,0,0.9,(60,140,75)),sph(0.42,0.6,0,0.85,(65,145,80)),
            sph(0.09,-0.4,-0.34,0.65,RED),sph(0.09,0.3,-0.34,0.8,(255,190,80))]
def scarecrow():
    return [cyl(0.07,1.9,0,0,0.95,DWOOD),cyl(0.06,1.5,0,0,1.45,DWOOD,rz=90),
            box(0.65,0.4,0.8,0,0,1.15,(90,130,180)),sph(0.3,0,0,1.85,SAND),
            cyl(0.48,0.07,0,0,2.08,(235,205,120),seg=14),cone(0.3,0.35,0,0,2.28,(235,205,120),seg=12),
            box(0.55,0.35,0.7,0,0,0.45,(110,90,70))]
def tractor():
    p=[box(1.5,0.8,0.65,0.15,0,0.85,GREEN),box(0.75,0.75,0.85,-0.55,0,1.55,(80,170,220)),
       box(0.85,0.85,0.12,-0.55,0,2.03,GREEN),cyl(0.07,0.7,0.75,0.25,1.5,DARK)]
    for y in(-0.48,0.48):
        p+=[cyl(0.52,0.22,-0.65,y,0.52,DARK,rx=90,seg=16),cyl(0.24,0.24,-0.65,y,0.52,GOLD,rx=90,seg=12),
            cyl(0.34,0.18,0.75,y,0.34,DARK,rx=90,seg=14),cyl(0.15,0.2,0.75,y,0.34,GOLD,rx=90,seg=10)]
    return p
def coral(c):
    p=[cyl(0.09,1.0,0,0,0.5,c,ry=12,seg=8)]
    for a,x,z in[(35,-0.3,0.85),(-35,0.3,0.95),(20,-0.18,1.2),(-20,0.2,1.3)]:
        p.append(cyl(0.07,0.75,x,0,z,c,ry=a,seg=8)); p.append(sph(0.11,x*1.7,0,z+0.32,c))
    p.append(sph(0.5,0,0,0.12,STONE,sz=0.4))
    return p
def seaweed():
    p=[]
    for i,x in enumerate([-0.4,-0.15,0.12,0.38]):
        for j in range(4):
            p.append(box(0.16,0.05,0.45,x+0.09*math.sin(j+i),0,0.25+j*0.42,(50,170,110),ry=14*math.cos(j+i)))
    p.append(sph(0.5,0,0,0.1,SAND,sz=0.35))
    return p
def clam():
    return [sph(0.65,0,0,0.3,(245,200,190),sz=0.55),sph(0.62,0,0.28,0.62,(250,215,200),sz=0.5),
            sph(0.2,0,-0.05,0.48,(255,250,240))]
def submarine():
    return [sph(0.55,0,0,0.75,(245,190,50),sx=2.2,sz=1.0),cyl(0.3,0.5,-0.25,0,1.35,(245,190,50),seg=12),
            cyl(0.16,0.08,0.55,-0.5,0.85,(90,180,230),rx=90,seg=12),cyl(0.16,0.08,0.05,-0.54,0.85,(90,180,230),rx=90,seg=12),
            box(0.1,0.7,0.55,-1.25,0,0.95,(220,160,40)),box(0.1,0.55,0.7,-1.25,0,0.55,(220,160,40))]
def christmas_tree():
    p=tree((45,130,75))
    for i,(x,y,z,c) in enumerate([(0.45,-0.3,1.0,RED),(-0.4,-0.35,1.25,GOLD),(0.3,-0.35,1.6,BLUE),(-0.25,-0.3,1.9,RED),(0.15,-0.28,2.2,GOLD)]):
        p.append(sph(0.09,x,y,z,c))
    p.append(cone(0.16,0.34,0,0,2.85,GOLD,seg=5))
    return p
def bookshelf(): return shelf(DWOOD,(RED,BLUE,GREEN,(160,90,180)))
def backpack(c):
    return [box(0.75,0.5,1.0,0,0,0.55,c),box(0.6,0.18,0.55,0,-0.34,0.45,(90,90,95)),
            tor(0.28,0.06,0,0,1.12,DARK),box(0.78,0.52,0.14,0,0,1.02,c)]
def axe_stump():
    return [cyl(0.45,0.55,0,0,0.28,BROWN,seg=14),cyl(0.4,0.06,0,0,0.58,SAND,seg=14),
            cyl(0.05,1.05,0.18,0,1.05,DWOOD,ry=-32),box(0.42,0.08,0.3,0.02,0,0.72,STONE,ry=-20)]
def haystack():
    return [cone(0.85,1.35,0,0,0.68,(235,205,120),seg=12),tor(0.62,0.05,0,0,0.45,(210,175,90)),tor(0.42,0.05,0,0,0.85,(210,175,90))]
def shield(c):
    return [cyl(0.62,0.12,0,0,0.85,c,rx=90,seg=18),tor(0.62,0.07,0,-0.06,0.85,DWOOD),
            sph(0.2,0,-0.12,0.85,GOLD,sz=0.6),box(0.12,0.5,0.85,0,0.18,0.42,DWOOD)]
def banner(c):
    return [cyl(0.07,2.3,0,0,1.15,DWOOD),box(0.85,0.06,1.15,0.46,0,1.55,c),box(0.95,0.08,0.1,0.46,0,2.16,GOLD),
            sph(0.11,0,0,2.38,GOLD),cyl(0.3,0.14,0,0,0.07,STONE,seg=12)]
def catapult():
    p=[box(1.4,0.9,0.25,0,0,0.55,DWOOD),box(0.16,0.16,1.25,-0.45,-0.4,1.05,DWOOD,ry=25),box(0.16,0.16,1.25,-0.45,0.4,1.05,DWOOD,ry=25),
       box(1.5,0.14,0.14,0.25,0,1.25,BROWN,ry=-38),sph(0.26,0.85,0,1.72,STONE)]
    for x in(-0.55,0.55):
        for y in(-0.52,0.52): p.append(cyl(0.3,0.1,x,y,0.3,BROWN,rx=90,seg=14))
    return p
def gate():
    return [box(0.45,0.6,2.0,-0.85,0,1.0,STONE),box(0.45,0.6,2.0,0.85,0,1.0,STONE),
            box(2.2,0.65,0.45,0,0,2.15,STONE),box(0.75,0.1,1.55,-0.4,0,0.8,DWOOD),box(0.75,0.1,1.55,0.4,0,0.8,DWOOD),
            cone(0.4,0.55,-0.85,0,2.62,RED,seg=4),cone(0.4,0.55,0.85,0,2.62,RED,seg=4)]
def water_tower():
    p=[cyl(0.75,1.0,0,0,2.0,BROWN,seg=14),cone(0.9,0.55,0,0,2.78,DWOOD,seg=14)]
    for x in(-0.55,0.55):
        for y in(-0.55,0.55): p.append(box(0.12,0.12,1.6,x,y,0.8,DWOOD))
    p+=[box(1.25,0.08,0.12,0,-0.55,0.8,DWOOD,rz=0),box(1.25,0.08,0.12,0,0.55,0.8,DWOOD)]
    return p
def saloon():
    p=house((190,150,105),DWOOD); p+=[box(2.0,0.7,0.1,0,-0.95,1.05,DWOOD),box(1.7,0.08,0.42,0,-0.78,1.55,(160,110,70))]
    for x in(-0.9,0.9): p.append(box(0.1,0.1,1.05,x,-1.2,0.53,DWOOD))
    return p
def wagon():
    p=cart(); p+=[sph(0.72,-0.15,0,1.25,WHITE,sx=1.15,sz=0.85)]
    return p
def bonsai():
    return [box(0.95,0.65,0.32,0,0,0.16,(90,90,110)),cyl(0.11,0.65,0,0,0.62,BROWN,ry=14),
            sph(0.48,-0.25,0,1.12,LEAF,sz=0.62),sph(0.42,0.32,0.08,1.32,(70,165,90),sz=0.62),sph(0.34,0,0,1.55,LEAF,sz=0.6)]
def stone_lantern():
    return [box(0.65,0.65,0.18,0,0,0.09,STONE),cyl(0.16,0.75,0,0,0.55,STONE,seg=10),
            box(0.55,0.55,0.45,0,0,1.12,STONE),box(0.36,0.06,0.28,0,-0.29,1.12,(255,220,140)),
            cone(0.62,0.42,0,0,1.56,STONE,seg=4),sph(0.12,0,0,1.85,STONE)]
def bamboo_fence():
    p=[]
    for i,x in enumerate(np.linspace(-0.85,0.85,8)):
        p.append(cyl(0.065,1.25,x,0,0.63,(150,190,110) if i%2 else (130,175,95),seg=8))
    p+=[box(1.85,0.06,0.09,0,-0.08,0.4,DARK),box(1.85,0.06,0.09,0,-0.08,0.95,DARK)]
    return p
def haunted_tree():
    p=[cyl(0.28,1.6,0,0,0.8,(85,70,65),ry=7,seg=10)]
    for a,x,z in[(45,-0.55,1.75),(-50,0.55,1.9),(25,-0.35,2.15),(-25,0.4,2.3)]:
        p.append(cyl(0.09,1.05,x,0,z,(85,70,65),ry=a,seg=8))
    p+=[sph(0.11,-0.12,-0.26,1.25,(255,220,120)),sph(0.11,0.16,-0.26,1.25,(255,220,120))]
    return p
def ghost():
    return [sph(0.5,0,0,1.15,WHITE,sz=1.25),cyl(0.48,0.75,0,0,0.62,WHITE,seg=14),
            sph(0.09,-0.17,-0.44,1.3,DARK),sph(0.09,0.17,-0.44,1.3,DARK),sph(0.11,0,-0.47,1.02,DARK,sz=1.3),
            sph(0.2,-0.58,0,1.05,WHITE),sph(0.2,0.58,0,1.05,WHITE)]
def candles():
    p=[]
    for x,h in[(-0.4,0.65),(0,0.95),(0.4,0.5)]:
        p+=[cyl(0.17,h,x,0,h/2,(245,235,215),seg=12),cone(0.09,0.3,x,0,h+0.16,(255,180,70),seg=8)]
    p.append(cyl(0.72,0.09,0,0,0.05,GOLD,seg=16))
    return p
def wreath():
    p=[cyl(0.07,1.5,0,0,0.75,DWOOD),tor(0.52,0.17,0,0,1.55,(55,135,75),rx=90)]
    for a in range(8):
        p.append(sph(0.09,0.52*math.cos(a*0.785),-0.16,1.55+0.52*math.sin(a*0.785),RED))
    p.append(box(0.34,0.08,0.22,0,-0.18,1.02,RED))
    return p
def satellite():
    p=[box(0.65,0.65,0.85,0,0,1.05,(210,215,225)),cyl(0.3,0.35,0,0,1.68,GOLD,seg=12)]
    for s in(-1,1):
        p+=[box(0.7,0.06,0.08,s*0.65,0,1.15,STONE),box(1.15,0.05,0.7,s*1.45,0,1.15,(55,95,190))]
    p.append(cone(0.32,0.3,0,-0.5,0.85,WHITE,rx=-90,seg=14))
    return p
def rover():
    p=[box(1.25,0.8,0.45,0,0,0.72,WHITE),box(0.7,0.6,0.35,-0.15,0,1.12,GOLD),
       cyl(0.05,0.85,0.45,0,1.35,STONE),box(0.42,0.3,0.28,0.45,0,1.85,DARK)]
    for x in(-0.55,0,0.55):
        for y in(-0.5,0.5): p.append(cyl(0.27,0.16,x,y,0.27,DARK,rx=90,seg=14))
    return p
def antenna():
    p=[cyl(0.07,1.9,0,0,0.95,STONE),cone(0.75,0.45,0,-0.25,1.85,WHITE,rx=-55,seg=16),
       cyl(0.04,0.8,0,-0.55,2.05,DARK,rx=55),sph(0.09,0,-0.82,2.28,RED),box(0.7,0.7,0.35,0,0,0.18,DARK)]
    return p
def battery():
    return [box(0.7,0.55,1.15,0,0,0.62,(70,180,110)),box(0.4,0.35,0.18,0,0,1.28,STONE),
            box(0.36,0.06,0.12,0,-0.3,0.85,WHITE),box(0.12,0.06,0.36,0,-0.3,0.85,WHITE)]
def oven_bakery():
    p=[box(1.35,0.95,1.25,0,0,0.63,(175,120,90)),box(0.85,0.08,0.65,0,-0.5,0.55,DARK),
       box(0.7,0.05,0.45,0,-0.55,0.55,(255,150,60)),cyl(0.18,0.8,0.45,0.2,1.65,STONE,seg=12),
       box(1.5,1.05,0.14,0,0,1.32,DWOOD)]
    return p
def bread_shelf():
    p=shelf(WOOD,((235,190,120),)*4)
    return p
def cake_stand():
    return [cyl(0.42,0.09,0,0,0.05,GOLD,seg=16),cyl(0.09,0.45,0,0,0.3,GOLD,seg=10),cyl(0.62,0.08,0,0,0.56,WHITE,seg=18),
            cyl(0.48,0.38,0,0,0.8,(250,200,215),seg=18),cyl(0.5,0.1,0,0,1.02,WHITE,seg=18),
            sph(0.1,0,0,1.16,RED),sph(0.09,-0.28,-0.18,1.1,RED),sph(0.09,0.28,-0.18,1.1,RED)]
def flour_sack():
    return [sph(0.52,0,0,0.48,(235,225,200),sz=0.95),tor(0.3,0.08,0,0,0.92,BROWN),box(0.45,0.06,0.3,0,-0.48,0.5,(190,150,100))]
def counter(c):
    p=[box(1.7,0.75,0.95,0,0,0.48,c),box(1.85,0.9,0.1,0,0,1.0,WHITE),box(1.45,0.05,0.55,0,-0.4,0.55,(170,220,240))]
    for i,col in enumerate([RED,GOLD,GREEN]): p.append(sph(0.15,-0.5+i*0.5,0,1.18,col))
    return p
def forge():
    return [box(1.25,0.95,0.95,0,0,0.48,STONE),box(0.75,0.08,0.55,0,-0.5,0.45,DARK),
            sph(0.3,0,-0.45,0.42,(255,130,45),sz=0.7),cyl(0.22,0.95,0.4,0.25,1.4,STONE,seg=12)]
def workbench():
    p=table(DWOOD,DARK); p+=[box(0.55,0.4,0.28,-0.4,0,0.97,RED),cyl(0.16,0.45,0.45,0,1.05,STONE,seg=12)]
    return p
def watering_can(c):
    return [cyl(0.38,0.6,0,0,0.32,c,seg=14),cyl(0.07,0.85,-0.55,0,0.42,c,ry=55,seg=10),
            cone(0.16,0.25,-0.88,0,0.68,c,ry=55,seg=10),tor(0.3,0.05,0.35,0,0.55,c,ry=90)]
def cooler(c):
    return [box(0.95,0.65,0.65,0,0,0.36,c),box(1.0,0.7,0.16,0,0,0.76,WHITE),box(0.4,0.06,0.12,0,-0.36,0.55,DARK)]
def basket(fill):
    p=[cyl(0.48,0.55,0,0,0.28,(190,150,95),seg=14),tor(0.48,0.06,0,0,0.56,BROWN),tor(0.42,0.05,0,0,0.82,BROWN,rx=0)]
    for i in range(6): p.append(sph(0.15,random.uniform(-0.28,0.28),random.uniform(-0.28,0.28),0.62,fill))
    return p
def spike_trap():
    p=[box(1.3,1.3,0.14,0,0,0.07,STONE)]
    for x in(-0.45,-0.15,0.15,0.45):
        for y in(-0.45,-0.15,0.15,0.45): p.append(cone(0.11,0.55,x,y,0.4,(190,195,205),seg=8))
    return p
def crystal_ball():
    p=table(DWOOD,DARK); p+=[cyl(0.3,0.18,0,0,0.92,GOLD,seg=14),sph(0.42,0,0,1.42,(170,140,255))]
    return p
def staff_rack():
    p=[box(0.9,0.4,0.12,0,0,0.06,DWOOD)]
    for i,c in enumerate([RED,BLUE,(170,90,220)]):
        x=-0.3+i*0.3; p+=[cyl(0.045,1.7,x,0,0.9,BROWN,ry=(i-1)*7),sph(0.14,x+(i-1)*0.1,0,1.82,c)]
    return p
def longhouse():
    p=house((150,115,80),(120,85,55)); p[0]=box(2.2,1.5,1.05,0,0,0.53,(150,115,80))
    p+=[box(2.45,1.05,0.09,0,-0.42,1.32,(120,85,55),rx=38),box(2.45,1.05,0.09,0,0.42,1.32,(120,85,55),rx=-38)]
    return p
def clay_pot(c):
    return [sph(0.48,0,0,0.45,c,sz=1.0),cyl(0.24,0.35,0,0,0.95,c,seg=12),tor(0.26,0.05,0,0,1.12,c)]
def bed(c):
    p=[box(1.15,2.0,0.35,0,0,0.35,DWOOD),box(1.05,1.9,0.22,0,0,0.62,WHITE),box(1.05,1.25,0.16,0,-0.3,0.72,c),
       box(0.75,0.45,0.16,0,0.68,0.78,WHITE),box(1.15,0.12,0.95,0,1.02,0.75,DWOOD)]
    return p
def sofa(c):
    p=[box(1.8,0.8,0.5,0,0,0.45,c),box(1.8,0.28,0.85,0,0.32,0.85,c),
       box(0.32,0.85,0.75,-0.92,0,0.68,c),box(0.32,0.85,0.75,0.92,0,0.68,c),
       box(0.55,0.18,0.55,-0.45,-0.18,0.82,(255,205,90)),box(0.55,0.18,0.55,0.45,-0.18,0.82,(240,140,160))]
    return p
def tv_stand():
    p=[box(1.7,0.55,0.5,0,0,0.32,DWOOD),box(1.55,0.09,0.95,0,0.05,1.25,DARK),box(1.4,0.05,0.8,0,-0.02,1.25,(90,180,230))]
    return p
def wardrobe(c):
    return [box(1.35,0.65,2.05,0,0,1.03,c),box(0.05,0.05,1.8,0,-0.35,1.03,DARK),
            sph(0.06,-0.14,-0.38,1.05,GOLD),sph(0.06,0.14,-0.38,1.05,GOLD),box(1.45,0.72,0.12,0,0,2.12,DWOOD)]
def desk_lamp(c):
    return [cyl(0.3,0.09,0,0,0.05,DARK,seg=14),cyl(0.045,0.85,-0.1,0,0.5,DARK,ry=18),
            cone(0.34,0.42,0.18,0,1.02,c,ry=-35,seg=14),sph(0.11,0.3,0,0.92,(255,225,150))]
def toilet():
    return [box(0.75,0.35,0.75,0,0.42,0.85,WHITE),cyl(0.36,0.55,0,-0.08,0.42,WHITE,seg=14),
            tor(0.36,0.09,0,-0.08,0.72,WHITE),box(0.45,0.6,0.4,0,0.25,0.2,WHITE)]
def bathtub():
    return [box(1.9,0.95,0.65,0,0,0.42,WHITE),box(1.7,0.75,0.1,0,0,0.72,(150,215,245)),
            cyl(0.05,0.55,-0.82,0.32,0.95,STONE),cyl(0.05,0.45,-0.68,0.32,1.2,STONE,rz=90)]
def sink():
    return [box(0.95,0.7,0.85,0,0,0.43,DWOOD),box(0.85,0.6,0.14,0,0,0.92,WHITE),
            cyl(0.04,0.45,0,0.28,1.18,STONE),cyl(0.04,0.4,0,0.12,1.38,STONE,rx=90)]
def washing_machine():
    return [box(0.95,0.85,1.15,0,0,0.58,WHITE),cyl(0.36,0.1,0,-0.44,0.58,(90,160,210),rx=90,seg=18),
            tor(0.38,0.06,0,-0.48,0.58,STONE),box(0.7,0.05,0.16,0,-0.44,1.05,DARK)]
def arcade(c):
    return [box(0.95,0.75,1.85,0,0,0.93,c),box(0.75,0.06,0.65,0,-0.4,1.35,(80,220,255),rx=-10),
            box(0.85,0.45,0.1,0,-0.48,0.82,DARK),sph(0.09,-0.25,-0.62,0.95,RED),sph(0.09,0.05,-0.62,0.95,GOLD),
            cyl(0.035,0.3,0.3,-0.55,0.98,DARK,rx=25),sph(0.09,0.3,-0.68,1.14,RED)]
def piano():
    p=[box(1.7,0.65,1.15,0,0,0.72,DARK),box(1.5,0.35,0.09,0,-0.48,0.78,WHITE)]
    for i in range(10): p.append(box(0.07,0.22,0.05,-0.63+i*0.14,-0.55,0.84,DARK))
    p+=[box(1.15,0.4,0.1,0,-0.95,0.48,DARK),box(0.09,0.35,0.48,-0.5,-0.95,0.24,DARK),box(0.09,0.35,0.48,0.5,-0.95,0.24,DARK)]
    return p
def guitar(c):
    return [sph(0.5,0,0,0.55,c,sz=1.15,sy=0.42),sph(0.38,0,0,1.08,c,sy=0.42),
            cyl(0.19,0.06,0,-0.22,0.78,DARK,rx=90,seg=16),box(0.16,0.09,1.05,0.18,0,1.75,BROWN,ry=-14),
            box(0.22,0.1,0.35,0.32,0,2.32,DWOOD,ry=-14)]
def drum():
    return [cyl(0.55,0.65,0,0,0.55,RED,seg=18),cyl(0.56,0.07,0,0,0.9,WHITE,seg=18),
            cyl(0.035,0.85,-0.35,-0.3,1.15,DWOOD,ry=35,rx=20),cyl(0.035,0.85,0.35,-0.3,1.15,DWOOD,ry=-35,rx=20)]
def school_desk():
    p=table((220,190,140),STONE); p+=[box(0.5,0.35,0.07,-0.3,0,0.87,BLUE),box(0.42,0.3,0.06,0.35,0.05,0.86,RED)]
    return p
def blackboard():
    return [box(0.1,0.1,1.5,-0.85,0,0.75,DWOOD),box(0.1,0.1,1.5,0.85,0,0.75,DWOOD),
            box(1.95,0.09,1.15,0,0,1.35,(45,95,75)),box(2.05,0.12,0.12,0,0,1.98,DWOOD),box(2.05,0.14,0.1,0,-0.08,0.75,DWOOD)]
def globe():
    return [cyl(0.42,0.1,0,0,0.05,DWOOD,seg=16),cyl(0.06,0.55,0,0,0.35,DARK),
            sph(0.55,0,0,1.12,(80,150,220)),sph(0.3,-0.28,-0.38,1.3,GREEN,sz=0.7),sph(0.24,0.35,-0.35,0.92,(120,190,110),sz=0.7),
            tor(0.58,0.03,0,0,1.12,GOLD,ry=23)]
def microscope():
    return [box(0.65,0.5,0.12,0,0,0.06,DARK),box(0.12,0.12,0.85,-0.2,0.15,0.55,DARK),
            cyl(0.11,0.85,0.05,0,1.05,STONE,ry=28,seg=12),box(0.6,0.5,0.07,0.12,0,0.48,DARK),
            cyl(0.09,0.22,0.28,0,1.42,DARK,ry=28,seg=10)]
def dumbbell(c):
    return [cyl(0.06,1.0,0,0,0.35,STONE,rz=90),cyl(0.34,0.18,-0.42,0,0.35,c,rz=90,seg=16),cyl(0.34,0.18,0.42,0,0.35,c,rz=90,seg=16),
            cyl(0.26,0.14,-0.6,0,0.35,c,rz=90,seg=16),cyl(0.26,0.14,0.6,0,0.35,c,rz=90,seg=16)]
def treadmill():
    return [box(0.85,1.9,0.18,0,0,0.18,DARK),box(0.65,1.65,0.06,0,-0.05,0.3,(70,70,78)),
            box(0.1,0.12,1.15,-0.42,0.85,0.85,STONE),box(0.1,0.12,1.15,0.42,0.85,0.85,STONE),
            box(0.95,0.18,0.45,0,0.88,1.5,DARK),box(0.7,0.06,0.28,0,0.76,1.52,(80,220,200))]
def yoga_mat(c):
    return [cyl(0.26,1.55,0,0,0.27,c,rz=90,seg=16),tor(0.27,0.04,-0.45,0,0.27,WHITE,ry=90),tor(0.27,0.04,0.45,0,0.27,WHITE,ry=90)]
def punching_bag(c):
    return [box(0.12,0.12,2.2,-0.75,0,1.1,DARK),box(1.0,0.12,0.12,-0.28,0,2.18,DARK),box(0.8,0.6,0.14,-0.75,0,0.07,DARK),
            cyl(0.34,1.25,0.15,0,1.25,c,seg=16),sph(0.34,0.15,0,1.88,c,sz=0.55),sph(0.34,0.15,0,0.62,c,sz=0.55)]
def tent_camp(): return tent((80,150,90))
def fishing_rod():
    return [cyl(0.035,2.1,0,0,1.0,BROWN,ry=32),cyl(0.09,0.22,-0.42,0,0.42,DARK,rx=90,seg=12),
            box(0.55,0.4,0.35,0.55,0.25,0.18,RED)]
def picnic_table():
    p=[box(1.8,0.95,0.09,0,0,0.82,WOOD)]
    for y in(-0.72,0.72): p.append(box(1.8,0.38,0.08,0,y,0.48,WOOD))
    for x in(-0.7,0.7):
        p+=[box(0.12,1.55,0.1,x,0,0.42,DWOOD,rx=0),box(0.12,0.12,0.85,x,-0.35,0.42,DWOOD,ry=18),box(0.12,0.12,0.85,x,0.35,0.42,DWOOD,ry=-18)]
    return p
def telescope():
    return [cyl(0.16,1.35,0,0,1.25,(70,90,160),ry=55,seg=14),cyl(0.2,0.3,0.5,0,1.62,GOLD,ry=55,seg=14),
            cyl(0.05,1.05,-0.35,-0.3,0.52,DARK,ry=22,rx=-18),cyl(0.05,1.05,-0.35,0.3,0.52,DARK,ry=22,rx=18),cyl(0.05,1.05,0.25,0,0.52,DARK,ry=-22)]
def camp_chair(c):
    return [box(0.7,0.65,0.07,0,0,0.48,c),box(0.7,0.07,0.7,0,0.3,0.88,c),
            box(0.07,0.07,0.75,-0.3,-0.25,0.25,STONE,ry=15),box(0.07,0.07,0.75,0.3,-0.25,0.25,STONE,ry=-15),
            box(0.07,0.07,0.75,-0.3,0.25,0.25,STONE,ry=-15),box(0.07,0.07,0.75,0.3,0.25,0.25,STONE,ry=15)]

PACKS=[
 ("MedievalVillage",[("CottageHouse",lambda:house((238,225,200),RED)),("StoneWell",well),("HayCart",cart),("WoodenFence",lambda:fence()),("Haystack",haystack)]),
 ("CastleDefense",[("CastleTower",lambda:tower(STONE,BLUE)),("CastleGate",gate),("BannerPole",lambda:banner(RED)),("Catapult",catapult),("RoundShield",lambda:shield(BLUE))]),
 ("PirateHarbor",[("PirateBoat",lambda:boat(DWOOD)),("Cannon",cannon),("RumBarrel",lambda:barrel()),("Anchor",anchor),("TreasureCrate",lambda:crate(DWOOD,GOLD))]),
 ("FarmLife",[("RedBarn",lambda:house((190,70,60),DWOOD)),("Tractor",tractor),("Scarecrow",scarecrow),("AppleCrate",lambda:crate(WOOD,RED)),("Windmill",windmill)]),
 ("ForestCamp",[("CampTent",tent_camp),("Campfire",campfire),("LogBench",lambda:bench(BROWN)),("Backpack",lambda:backpack((200,90,50))),("AxeStump",axe_stump)]),
 ("DesertOasis",[("Cactus",cactus),("PalmTree",palm),("Pyramid",pyramid),("ClayPot",lambda:clay_pot((190,110,75))),("DesertTent",lambda:tent(SAND))]),
 ("SnowVillage",[("Igloo",igloo),("Snowman",snowman),("Sled",lambda:sled()),("SnowPine",lambda:tree((60,130,95),snow=True)),("IceCrystal",lambda:crystal((165,220,250)))]),
 ("CozyKitchen",[("Stove",stove),("Fridge",lambda:fridge((190,225,235))),("KitchenTable",lambda:table()),("Chair",lambda:chair()),("PantryShelf",lambda:shelf(WOOD,((240,180,80),RED,GREEN,BLUE)))]),
 ("BakeryShop",[("BakeryOven",oven_bakery),("BreadShelf",bread_shelf),("CakeStand",cake_stand),("FlourSack",flour_sack),("BakeryCounter",lambda:counter((245,215,190)))]),
 ("BlacksmithWorkshop",[("Workbench",workbench),("Anvil",anvil),("Toolbox",lambda:toolbox(RED)),("Forge",forge),("ToolBarrel",lambda:barrel(DWOOD))]),
 ("GardenDecor",[("FlowerPot",lambda:pot((200,110,80))),("GardenBench",lambda:bench((90,150,95))),("Fountain",fountain),("Hedge",hedge),("WateringCan",lambda:watering_can(GREEN))]),
 ("BeachDay",[("BeachUmbrella",lambda:umbrella(RED)),("Sandcastle",sandcastle),("Surfboard",lambda:surfboard((60,180,210))),("Cooler",lambda:cooler(BLUE)),("BeachPalm",palm)]),
 ("SpaceStation",[("Rocket",rocket),("Satellite",satellite),("MoonRover",rover),("DishAntenna",antenna),("SciFiCrate",lambda:crate((120,140,170),(80,220,255)))]),
 ("RobotLab",[("Robot",lambda:robot((205,215,230),RED)),("ControlConsole",console_),("BatteryPack",battery),("Drone",lambda:drone((90,110,140))),("ChargingDock",lambda:counter((90,100,120)))]),
 ("CityStreet",[("StreetLamp",lambda:lamp()),("CityBench",lambda:bench((80,120,90))),("FireHydrant",hydrant),("Mailbox",lambda:mailbox(BLUE)),("TrafficCone",cone_traffic)]),
 ("MarketDay",[("MarketStall",lambda:stall(RED)),("FruitCrate",lambda:crate(WOOD,(255,150,50))),("Signpost",lambda:signpost()),("FruitBasket",lambda:basket(RED)),("GoodsBarrel",lambda:barrel())]),
 ("DungeonProps",[("IronCage",cage),("TorchStand",torch_stand),("Coffin",lambda:coffin()),("PotionShelf",lambda:shelf(DWOOD,((90,220,140),(180,90,230),(80,180,255)))),("SpikeTrap",spike_trap)]),
 ("WizardRoom",[("CrystalBallTable",crystal_ball),("SpellBookshelf",bookshelf),("Cauldron",cauldron),("StaffRack",staff_rack),("MagicPotion",lambda:potion((150,90,230)))]),
 ("VikingVillage",[("Longhouse",longhouse),("VikingShield",lambda:shield((170,60,50))),("VikingBoat",lambda:boat((130,90,60),(220,90,70))),("FirePit",campfire),("WoodStumpAxe",axe_stump)]),
 ("JapaneseGarden",[("ToriiGate",torii),("StoneLantern",stone_lantern),("BonsaiTree",bonsai),("ArchedBridge",lambda:bridge()),("BambooFence",bamboo_fence)]),
 ("WildWest",[("Saloon",saloon),("CoveredWagon",wagon),("DesertCactus",cactus),("WaterTower",water_tower),("WestSignpost",lambda:signpost(DWOOD,(190,150,100)))]),
 ("HalloweenNight",[("JackOLantern",pumpkin),("Gravestone",gravestone),("HauntedTree",haunted_tree),("Ghost",ghost),("CandleCluster",candles)]),
 ("ChristmasJoy",[("ChristmasTree",christmas_tree),("GiftBoxRed",lambda:gift(RED,GOLD)),("GiftBoxGreen",lambda:gift(GREEN,RED)),("HolidaySled",lambda:sled(GREEN)),("WreathStand",wreath)]),
 ("UnderwaterWorld",[("CoralReef",lambda:coral((245,120,140))),("SeaweedCluster",seaweed),("GiantClam",clam),("SunkenAnchor",anchor),("MiniSubmarine",submarine)]),
]
# NOTE: 24 packs above; extra archetypes (bed/sofa/etc.) kept for future packs

def render_preview(models,path,title):
    W,H=1600,900; img=Image.new('RGB',(W,H),(245,247,250)); d=ImageDraw.Draw(img)
    try: font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",44)
    except: font=ImageFont.load_default()
    try: small=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",30)
    except: small=font
    d.text((40,28),title,fill=(35,40,55),font=font)
    d.text((40,86),"5 low-poly textured models  •  GLB + OBJ + PBR textures",fill=(110,120,140),font=small)
    # isometric-ish projection: screen x = x - y*0.5, screen y = -z + y*0.28
    for idx,(name,parts) in enumerate(models):
        cx=170+idx*315; base=760; scale=105
        tris=[]
        for g in parts:
            col=(180,180,180)
            try:
                im=g.visual.material.baseColorTexture; col=tuple(np.array(im)[64,64])
            except: pass
            v=g.vertices; f=g.faces
            for face in f:
                pts=v[face]; depth=pts[:,1].mean()
                sp=[(cx+(p[0]-p[1]*0.45)*scale, base-(p[2]-p[1]*0.22)*scale) for p in pts]
                # shading by normal z
                n=np.cross(pts[1]-pts[0],pts[2]-pts[0]); ln=np.linalg.norm(n)+1e-9; sh=0.72+0.28*abs(n[2]/ln)
                tris.append((depth,sp,tuple(int(min(255,c*sh)) for c in col)))
        tris.sort(key=lambda t:-t[0])
        for _,sp,col in tris: d.polygon(sp,fill=col,outline=tuple(int(c*0.82) for c in col))
        d.text((cx-110,800),name,fill=(50,55,70),font=small)
    img.save(path,quality=90)

def main():
    os.makedirs(ROOT,exist_ok=True)
    summary=[]
    for pi,(pack,models_def) in enumerate(PACKS,1):
        packdir=os.path.join(ROOT,f"{pi:02d}_{pack}")
        os.makedirs(os.path.join(packdir,"models"),exist_ok=True)
        os.makedirs(os.path.join(packdir,"textures"),exist_ok=True)
        os.makedirs(os.path.join(packdir,"preview"),exist_ok=True)
        built=[]; tris_total=0
        for name,fn in models_def:
            parts=fn(); built.append((name,parts))
            scene=trimesh.Scene()
            for i,g in enumerate(parts): scene.add_geometry(g,node_name=f"{name}_part{i+1}")
            glb=os.path.join(packdir,"models",f"LP_{name}.glb")
            obj=os.path.join(packdir,"models",f"LP_{name}.obj")
            scene.export(glb); scene.export(obj)
            tris=sum(len(g.faces) for g in parts); tris_total+=tris
            # texture swatches
            seen=set()
            for g in parts:
                try:
                    im=g.visual.material.baseColorTexture; key=im.tobytes()[:64]
                    if key not in seen:
                        seen.add(key); im.save(os.path.join(packdir,"textures",f"{name}_{len(seen):02d}_BaseColor.png"))
                except: pass
        render_preview(built,os.path.join(packdir,"preview","preview.jpg"),f"{pack} — Low Poly 5 Pack")
        names=[n for n,_ in built]
        listing=f"""# {pack} — Low Poly Game Props 5 Pack

Price: $5

5 stylized low-poly textured game props: {', '.join(names)}.

Includes per model: GLB (embedded PBR base-color textures), OBJ, base-color texture PNGs.
UV-mapped, origin at base centre, metre scale, game-ready for Unity / Unreal / Godot.
Total triangles (pack): {tris_total:,}

License: royalty-free commercial use in games/media. No standalone resale or redistribution of the model files.

Tags: lowpoly, game asset, 3d props, {pack.lower()}, stylized, unity, unreal, godot
"""
        open(os.path.join(packdir,"LISTING.md"),"w").write(listing)
        open(os.path.join(packdir,"LICENSE.txt"),"w").write("Royalty-free commercial use in games and media projects. You may not resell, redistribute, or share the model files standalone. Marketplace EULA prevails where applicable.\n")
        open(os.path.join(packdir,"README.md"),"w").write(listing)
        zpath=os.path.join(ROOT,f"{pi:02d}_{pack}_5Pack.zip")
        with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED) as z:
            for root,_,files in os.walk(packdir):
                for f in files:
                    fp=os.path.join(root,f); z.write(fp,os.path.relpath(fp,ROOT))
        summary.append({"pack":pack,"models":names,"tris":tris_total,"zip":os.path.basename(zpath),
                        "zip_mb":round(os.path.getsize(zpath)/1e6,2),"price_usd":5})
        print(pi,pack,tris_total,summary[-1]["zip_mb"],"MB")
    json.dump(summary,open(os.path.join(ROOT,"stats.json"),"w"),indent=2)
    md="# 24 Low-Poly 5-Model Combo Packs — $5 each\n\n| # | Pack | Models | Tris | Zip |\n|---|---|---|---|---|\n"
    for i,s in enumerate(summary,1):
        md+=f"| {i} | {s['pack']} | {', '.join(s['models'])} | {s['tris']:,} | {s['zip']} ({s['zip_mb']} MB) |\n"
    open(os.path.join(ROOT,"PACKS-LIST.md"),"w").write(md)
    print("DONE",len(summary))

if __name__=="__main__": main()
