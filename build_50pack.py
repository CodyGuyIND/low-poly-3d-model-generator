#!/usr/bin/env python3
import os,sys,json,zipfile,math
sys.path.insert(0,os.path.expanduser("./output/"))
import build_24packs as B
import numpy as np, trimesh
from PIL import Image,ImageDraw,ImageFont
ROOT=os.path.expanduser("./output/")
# 50 easy, instantly readable game assets
M=[
("House",lambda:B.house((240,225,190),B.RED)),("Tower",lambda:B.tower(B.STONE,B.BLUE)),
("PineTree",lambda:B.tree(B.LEAF)),("PalmTree",B.palm),("Barrel",lambda:B.barrel()),
("Crate",lambda:B.crate()),("AppleCrate",lambda:B.crate(fill=B.RED)),("Table",lambda:B.table()),
("Chair",lambda:B.chair()),("Bench",lambda:B.bench()),("StreetLamp",lambda:B.lamp()),
("FlowerPot",lambda:B.pot((180,90,60))),("Campfire",B.campfire),("Tent",lambda:B.tent((80,150,90))),
("Cart",B.cart),("Well",B.well),("Fence",lambda:B.fence()),("Shelf",lambda:B.shelf()),
("Boat",lambda:B.boat(B.WOOD)),("Anchor",B.anchor),("Snowman",B.snowman),("Igloo",B.igloo),
("Crystal",lambda:B.crystal((120,200,255))),("Rocket",B.rocket),("Robot",lambda:B.robot(B.STONE,B.RED)),
("Drone",lambda:B.drone(B.DARK)),("MarketStall",lambda:B.stall(B.RED)),("Signpost",lambda:B.signpost()),
("Cauldron",B.cauldron),("Pumpkin",B.pumpkin),("ToriiGate",B.torii),("Bridge",lambda:B.bridge()),
("Windmill",B.windmill),("GiftBox",lambda:B.gift(B.RED,B.GOLD)),("Cactus",B.cactus),
("Pyramid",B.pyramid),("Umbrella",lambda:B.umbrella(B.BLUE)),("Surfboard",lambda:B.surfboard((255,140,60))),
("Hydrant",B.hydrant),("Mailbox",lambda:B.mailbox(B.BLUE)),("TrafficCone",B.cone_traffic),
("PotionBottle",lambda:B.potion((160,80,220))),("Anvil",B.anvil),("Toolbox",lambda:B.toolbox(B.RED)),
("Fountain",B.fountain),("Scarecrow",B.scarecrow),("Tractor",B.tractor),
("ChristmasTree",B.christmas_tree),("Backpack",lambda:B.backpack((70,140,90))),("Haystack",B.haystack),
]
assert len(M)==50, len(M)
def font(s):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p,s)
    return ImageFont.load_default()
def render(models,path,W,H,cols,title):
    rows=math.ceil(len(models)/cols); img=Image.new("RGB",(W,H),(245,248,252)); d=ImageDraw.Draw(img)
    d.rectangle([0,0,W,70],fill=(35,45,70)); d.text((30,18),title,fill=(255,255,255),font=font(34))
    cw=W/cols; ch=(H-70)/rows
    for idx,(name,parts) in enumerate(models):
        cx=(idx%cols)*cw+cw/2; base=70+(idx//cols)*ch+ch-28
        # fit scale by extents
        pts=np.vstack([g.vertices for g in parts]); ext=pts.max(0)-pts.min(0)
        scale=min(cw*0.72/max(ext[0]+ext[1]*0.45,0.1), ch*0.72/max(ext[2]+ext[1]*0.22,0.1))
        tris=[]
        for g in parts:
            col=(180,180,180)
            try: col=tuple(np.array(g.visual.material.baseColorTexture)[64,64])
            except: pass
            v,f=g.vertices,g.faces
            for face in f:
                p=v[face]; depth=p[:,1].mean()
                sp=[(cx+(q[0]-q[1]*0.45)*scale, base-(q[2]-q[1]*0.22)*scale) for q in p]
                n=np.cross(p[1]-p[0],p[2]-p[0]); ln=np.linalg.norm(n)+1e-9; sh=0.72+0.28*abs(n[2]/ln)
                tris.append((depth,sp,tuple(int(min(255,c*sh)) for c in col)))
        tris.sort(key=lambda t:-t[0])
        for _,sp,col in tris: d.polygon(sp,fill=col,outline=tuple(int(c*0.82) for c in col))
        tw=d.textlength(name,font=font(15)); d.text((cx-tw/2,base+6),name,fill=(50,55,70),font=font(15))
    img.save(path,quality=92)
def main():
    built=[]; stats=[]; total=0
    # shared PBR helper maps
    Image.fromarray(np.full((128,128,3),200,'uint8')).save(f"{ROOT}/textures/Roughness.png")
    Image.fromarray(np.tile(np.array([128,128,255],'uint8'),(128,128,1))).save(f"{ROOT}/textures/Normal.png")
    Image.fromarray(np.full((128,128,3),255,'uint8')).save(f"{ROOT}/textures/AO.png")
    for i,(name,fn) in enumerate(M,1):
        parts=fn(); built.append((name,parts))
        scene=trimesh.Scene()
        for j,g in enumerate(parts): scene.add_geometry(g,node_name=f"LP_{name}_part{j+1}")
        scene.export(f"{ROOT}/models/{i:02d}_LP_{name}.glb"); scene.export(f"{ROOT}/models/{i:02d}_LP_{name}.obj")
        tris=sum(len(g.faces) for g in parts); total+=tris
        seen=set()
        for g in parts:
            try:
                im=g.visual.material.baseColorTexture; k=im.tobytes()[:64]
                if k not in seen: seen.add(k); im.save(f"{ROOT}/textures/{i:02d}_{name}_{len(seen):02d}_BaseColor.png")
            except: pass
        stats.append({"n":i,"name":name,"tris":tris,"parts":len(parts)})
        print(i,name,tris)
    render(built,f"{ROOT}/preview/contact-sheet-50.jpg",2000,1500,10,"50 Easy Game Assets — Low Poly Pack")
    render(built[:10],f"{ROOT}/preview/preview.jpg",1600,900,5,"50 Easy Game Assets — $10")
    names=", ".join(n for n,_ in M)
    listing=f"""# 50 Easy Game Assets — Low Poly Pack

Price: $10

50 stylized low-poly textured game props, easy to drop into any game: {names}.

Includes per model: GLB (embedded PBR base-color textures, roughness 0.85), OBJ, base-color texture PNGs, plus shared Roughness / Normal / AO maps in textures/.
UV-mapped, origin at base centre, metre scale, game-ready for Unity / Unreal / Godot.
Total triangles (all 50): {total:,}

License: royalty-free commercial use in games/media. No standalone resale or redistribution of the model files.

Tags: lowpoly, game assets, 3d props, stylized, unity, unreal, godot, game dev, indie
"""
    open(f"{ROOT}/LISTING.md","w").write(listing); open(f"{ROOT}/README.md","w").write(listing)
    open(f"{ROOT}/LICENSE.txt","w").write("Royalty-free commercial use in games and media projects. You may not resell, redistribute, or share the model files standalone. Marketplace EULA prevails where applicable.\n")
    json.dump({"models":stats,"total_tris":total,"price_usd":10},open(f"{ROOT}/stats.json","w"),indent=2)
    zp=f"{ROOT}/50_Easy_Game_Assets_LowPoly_Pack.zip"
    with zipfile.ZipFile(zp,"w",zipfile.ZIP_DEFLATED) as z:
        for root,_,files in os.walk(ROOT):
            if "source" in root: continue
            for f in files:
                fp=os.path.join(root,f)
                if fp==zp: continue
                z.write(fp,os.path.relpath(fp,ROOT))
    print("TOTAL",total,"ZIP_MB",round(os.path.getsize(zp)/1e6,2))
if __name__=="__main__": main()
