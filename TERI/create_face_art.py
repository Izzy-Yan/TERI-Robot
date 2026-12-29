"""Regenerate TERI's layered PNG artwork. Requires Pillow only at build time."""
from pathlib import Path
import math
import random
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).with_name('face_art')
OUT.mkdir(exist_ok=True)


def rgba(size):
    return Image.new('RGBA', size, (0, 0, 0, 0))


def glow_line(image, points, fill, width=2, radius=7):
    layer = rgba(image.size)
    ImageDraw.Draw(layer).line(points, fill=fill, width=width, joint='curve')
    image.alpha_composite(layer.filter(ImageFilter.GaussianBlur(radius)))
    ImageDraw.Draw(image).line(points, fill=fill, width=width, joint='curve')


def clamp(value):
    return int(max(0, min(255, value)))


def plate():
    im = Image.new('RGBA', (1000, 600), (1, 9, 13, 255))
    glow = rgba(im.size)
    d = ImageDraw.Draw(glow)
    d.rounded_rectangle((15, 25, 985, 575), radius=110, outline=(0, 200, 217, 130), width=4)
    im.alpha_composite(glow.filter(ImageFilter.GaussianBlur(12)))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((15, 25, 985, 575), radius=110, outline=(22, 156, 174, 255), width=2)
    d.rounded_rectangle((17, 27, 983, 573), radius=108, outline=(9, 54, 66, 255), width=1)
    im.save(OUT / 'plate.png')


def socket():
    im = rgba((320, 200))
    p = im.load()
    for y in range(200):
        for x in range(320):
            dx, dy = (x-160)/140, (y-100)/70
            radial = max(0, 1-math.sqrt(dx*dx+dy*dy))
            light = math.exp(-((x-100)/65)**2-((y-91)/47)**2)
            shadow = math.exp(-((y-42)/29)**2)
            p[x,y] = (clamp(6+24*radial+22*light), clamp(29+91*radial+75*light-15*shadow),
                      clamp(36+97*radial+73*light-12*shadow), 255)
    im.save(OUT / 'socket.png')


def iris():
    size = 148
    im = rgba((size, size)); p=im.load()
    random.seed(23)
    phases=[random.random()*math.tau for _ in range(8)]
    for y in range(size):
        for x in range(size):
            dx,dy=x-73.5,y-73.5
            r=math.hypot(dx,dy); a=math.atan2(dy,dx)
            if r>72: continue
            if r<31:
                reflection=math.exp(-((dx+14)/20)**2-((dy+22)/12)**2)
                p[x,y]=(clamp(2+5*reflection),clamp(12+26*reflection),clamp(17+29*reflection),255)
                continue
            # Dense, smooth radial filaments: no discrete spokes or hard segments.
            fibers=sum(math.sin(a*n+phase+0.025*r*math.sin(a*3)) / (i+2)**0.65
                       for i,(n,phase) in enumerate(zip((37,53,79,103,137,181,223,277),phases)))
            fibers=max(0,min(1,0.5+0.24*fibers))
            radial=max(0,min(1,(r-31)/5,(72-r)/8))
            lower=0.5+0.5*math.sin(a)
            ring=math.exp(-((r-55)/12)**2)
            luminance=radial*(0.28+0.48*fibers+0.35*lower)*ring
            p[x,y]=(clamp(3+55*luminance),clamp(34+235*luminance),clamp(42+230*luminance),255)
    d=ImageDraw.Draw(im)
    d.ellipse((48,39,60,51), fill=(184,250,251,245))
    d.ellipse((57,50,61,54), fill=(80,168,177,200))
    im.save(OUT/'iris.png')


def lids(frame):
    # Left eye, mirrored at runtime for the right. 10 is fully open.
    openness=frame/10
    top=[]; bottom=[]
    for x in range(26,295,2):
        t=(x-26)/268
        mid=100-7*(1-t)
        top.append((x,mid-(56*math.sin(math.pi*t)**0.65+1)*openness))
        bottom.append((x,mid+(50*math.sin(math.pi*t)**0.65+1)*openness))
    mask=Image.new('L',(320,200),0)
    ImageDraw.Draw(mask).polygon(top+list(reversed(bottom)),fill=255)
    mask=mask.filter(ImageFilter.GaussianBlur(0.65))
    mask_rgba = Image.new('RGBA', mask.size, (255, 255, 255, 0))
    mask_rgba.putalpha(mask)
    mask_rgba.save(OUT/f'mask_{frame}.png')
    layer=rgba((320,200)); pixels=layer.load()
    # A shaded curved lid, softly tapering into the dark face.
    for x in range(26,295):
        t=(x-26)/268
        top_y=100-7*(1-t)-(56*math.sin(math.pi*t)**0.65+1)*openness
        for y in range(max(0,int(top_y-43)),min(200,int(top_y))):
            dist=top_y-y
            coverage=(math.sin(math.pi*t)**0.5)*min(1,dist/3)*max(0,1-dist/43)
            sheen=math.exp(-((dist-11)/11)**2)*math.exp(-((t-.48)/.32)**2)
            pixels[x,y]=(clamp(5+48*sheen),clamp(30+128*sheen),clamp(37+139*sheen),clamp(250*coverage))
    d=ImageDraw.Draw(layer)
    d.line(top,fill=(2,14,19,245),width=8,joint='curve')
    upper=[(x,y-4) for x,y in top]
    d.line(upper,fill=(50,132,146,135),width=2,joint='curve')
    glow_line(layer,[(x,y+2) for x,y in bottom],(12,165,179,165),2,7)
    d=ImageDraw.Draw(layer);d.line(bottom,fill=(44,230,236,215),width=2,joint='curve')
    # A small wing blends into the upper edge instead of a flat wedge.
    d.line([(10,82),(22,96),(35,95),(46,90)],fill=(2,15,20,235),width=5,joint='curve')
    layer.save(OUT/f'lid_{frame}.png')


def brow():
    size=(300,70); shell=Image.new('L',size,0); d=ImageDraw.Draw(shell)
    upper=[]; lower=[]
    for x in range(15,286,2):
        t=(x-15)/270
        base=53-23*math.sin(math.pi*t)+7*(t-.5)
        thick=25*(math.sin(math.pi*t)**0.65)*(0.65+0.35*t)
        upper.append((x,base-thick)); lower.append((x,base))
    d.polygon(upper+list(reversed(lower)),fill=255)
    image=rgba(size); p=image.load(); m=shell.load()
    for y in range(70):
        for x in range(300):
            if m[x,y]:
                sheen=math.exp(-((x-130)/100)**2-((y-26)/19)**2)
                p[x,y]=(clamp(6+22*sheen),clamp(32+64*sheen),clamp(41+69*sheen),255)
    glow_line(image,[(x,y-2) for x,y in lower],(42,234,239,225),2,7)
    ImageDraw.Draw(image).line(upper,fill=(44,119,135,165),width=1,joint='curve')
    image.save(OUT/'brow.png')


def mouth(expression, opened):
    im=rgba((280,75)); top=[]; bottom=[]
    tilt=18 if expression=='smirking' else 0 if expression=='happy' else 6
    for x in range(18,263,2):
        t=(x-18)/244
        y=24+(19 if expression=='happy' else 13)*math.sin(math.pi*t)-tilt*t
        top.append((x,y))
        bottom.append((x,y+(22 if opened else 6)*math.sin(math.pi*t)**0.7))
    glow_line(im,[(x,y+3) for x,y in bottom],(0,145,155,155),4,9)
    d=ImageDraw.Draw(im)
    d.polygon(top+list(reversed(bottom)),fill=(7,96,105,255))
    if opened:
        inner_top=[(x,y+3) for x,y in top]
        inner_bottom=[(x,y-3) for x,y in bottom]
        d.polygon(inner_top+list(reversed(inner_bottom)),fill=(1,15,21,255))
    glow_line(im,top,(73,238,238,235),2,4)
    im.save(OUT/f'mouth_{expression}_{"open" if opened else "closed"}.png')


if __name__=='__main__':
    plate();socket();iris();brow()
    for n in range(11): lids(n)
    for expression in ('neutral','smirking','happy'):
        for opened in (False,True): mouth(expression,opened)
