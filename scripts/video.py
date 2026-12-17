"""Composición vertical a partir de campos nodales y tensiones de los HEX8."""
import hashlib,json,subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

slug='penetracion-tres-materiales'
tema=['epica','ambiente','pulso'][int(hashlib.md5(slug.encode()).hexdigest(),16)%3]
datos=json.loads(Path('resultados/medidas.json').read_text())
nombres=['Titanio','Aluminio','Policarbonato']
claves=['Ti','Al','PC']
oro='#CCA757'
vino='#80001E'
blanco='#fffaf0'
gris='#bfc4cd'
campos=[]
for clave in claves:
    with np.load('resultados/'+clave+'.npz') as f:
        x,z=f['x'],f['z']
        xyz=np.stack(np.meshgrid(x,x,z,indexing='ij'),-1)
        campos.append((xyz+f['u'].reshape(16,*xyz.shape),f['mises'].reshape(16,11,11,4)))
maximo=max(d['mises_MPa'] for d in datos.values())

@lru_cache(None)
def fuente(tam,peso):
    """Devuelve la fuente de tamaño en píxeles y peso indicado. El peso cero selecciona código."""
    if not peso:
        return ImageFont.truetype('DejaVuSansMono.ttf',tam)
    ruta=Path.home()/'.fonts/Montserrat-Variable.ttf'
    if not ruta.exists():
        return ImageFont.truetype('DejaVuSans-Bold.ttf',tam)
    f=ImageFont.truetype(str(ruta),tam)
    f.set_variation_by_axes([peso])
    return f

def rotulo(d,y,s,tam,color=blanco,peso=700,cx=540,ancho=962):
    """Centra s en el lienzo d en (cx,y), ajustando tamaño, peso y color al ancho en px. No devuelve valor."""
    while fuente(tam,peso).getlength(s)>ancho:
        tam-=1
    d.text((cx,y),s,font=fuente(tam,peso),fill=color,anchor='mm')

def decimal(v,n=2):
    """Devuelve el valor v con coma y n decimales."""
    return f'{v:.{n}f}'.replace('.',',')

def color(v):
    """Transforma la tensión v en MPa en RGB con una escala común de raíz cuadrada."""
    a=np.sqrt(np.clip(v/maximo,0,1))*4
    pal=np.array([[44,65,86],[59,142,163],[245,194,92],[232,89,47],[158,9,49]])
    j=min(int(a),3)
    return tuple((pal[j]+(a-j)*(pal[j+1]-pal[j])).astype(int))

base=Image.new('RGB',(1080,1920),'#131315')
db=ImageDraw.Draw(base)
logo=Image.open('logo-reoxlab-v2.png').convert('RGB').crop((300,245,1300,1355)).resize((104,116))
base.paste(logo,(50,8))
db.text((175,65),'REOX LAB',font=fuente(54,800),fill=blanco,anchor='lm')
db.line((525,65,1010,65),oro,3)
db.rounded_rectangle((63,134,560,199),32,vino)
rotulo(db,166,'Modelado con JAX-FEM',34,blanco,650,312,470)
for yy in range(450,1550,45):
    for xx in range(45,1060,45):
        db.ellipse((xx,yy,xx+2,yy+2),'#343438')

@lru_cache(None)
def punzon(esc,h):
    """Construye y devuelve la punta de radio esférico 18 mm a esc px/mm y altura h px."""
    w=int(9*esc)
    im=Image.new('RGBA',(w+1,h+1))
    d=ImageDraw.Draw(im)
    for i in range(w+1):
        q=i/w
        luz=np.interp(q,[0,.05,.22,.32,.55,.81,.94,1],[.38,.67,1.2,1,.7,.36,.81,.48])
        fin=h-round(esc*(18-np.sqrt(324-(9*q-4.5)**2)))
        d.line((i,0,i,fin),tuple(np.minimum(255,luz*np.array([249,192,96])).astype(int)))
    for yy in [16,24,32]:
        d.line((0,yy,w,yy),'#6b401f',3)
    return im

def placa(im,m,paso,y,esc,alto=0,aire=0,cx=540,ancho=1000):
    """Dibuja en im el corte del material m interpolado en paso, centrado en cx,y. Escala en px/mm, aire en mm y alto y ancho en px. Sin retorno."""
    nodos,vm=campos[m]
    j=min(14,int(paso))
    q=paso-j
    u=nodos[j]*(1-q)+nodos[j+1]*q
    v=vm[j]*(1-q)+vm[j+1]*q
    panel=Image.new('RGB',(ancho,round(esc*12)+alto+100),'#191b20')
    d=ImageDraw.Draw(panel)
    cy=alto+round(esc*1.5)+30
    for k in range(0,panel.height,round(esc*1.5)):
        d.line((0,k,ancho,k),'#24272d')
    for k in range(0,ancho,round(esc*1.5)):
        d.line((k,0,k,panel.height),'#24272d')
    for lado in [-1,1]:
        a=ancho/2+lado*esc*u[...,0]+esc*.28*u[...,1]
        b=cy+esc*(6-u[...,2]-.32*u[...,1])
        pts=np.stack((a,b),-1).round().astype(int).tolist()
        for l in reversed(range(5)):
            for i in range(10):
                d.polygon([tuple(pts[ii][ll][4]) for ii,ll in [(i,l),(i+1,l),(i+1,l+1),(i,l+1)]],
                          fill=tuple(int(t*.65) for t in color(v[i,l,3])),outline='#263139',width=2)
        for i in range(10):
            for k in range(4):
                d.polygon([tuple(pts[ii][0][kk]) for ii,kk in [(i,k),(i+1,k),(i+1,k+1),(i,k+1)]],
                          color(v[i,0,k]),outline='#182531',width=2)
            d.line([tuple(pts[i][0][4]),tuple(pts[i+1][0][4])],blanco,3)
    for i in range(0,ancho,26):
        d.line((i,cy,i+13,cy),oro,2)
    centro=round(cy+esc*(6-u[0,0,4,2]))
    if alto:
        pieza=punzon(esc,alto)
        panel.paste(pieza,((ancho-pieza.width)//2,centro-alto-round(esc*aire)),pieza)
    elif centro>cy+3:
        d.line((ancho//2,cy,ancho//2,centro),blanco,4)
        d.ellipse((ancho//2-6,centro-6,ancho//2+6,centro+6),blanco)
    im.paste(panel,(cx-ancho//2,y-cy))

def cuadro(t):
    """Devuelve el fotograma RGB en el instante t en segundos. Los pasos intermedios son interpolaciones gráficas."""
    if t>=42:
        im=Image.new('RGB',base.size,vino)
        d=ImageDraw.Draw(im)
        rotulo(d,765,'¡Suscríbete!',140,oro,800)
        rotulo(d,937,'Ciencia y tecnología sin humo',53)
        rotulo(d,1130,'@reoxlab',78,oro)
        return im
    im=base.copy()
    d=ImageDraw.Draw(im)
    if t<3:
        rotulo(d,317,'¿El mismo punzón, tres placas?',65)
        rotulo(d,429,'¿Qué huella queda en cada una?',49,oro,550)
        for m in range(3):
            cx=195+345*m
            placa(im,m,max(0,(t-.32*m-.12)*3.45),945,23,290,max(0,.32*m+.12-t)*4,cx,326)
            rotulo(d,1320,nombres[m],42,blanco,700,cx,320)
        rotulo(d,1500,'Se mide la profundidad al retirar la carga.',40,gris,500,503,875)
    elif t<20:
        ref=t<10
        m=min(2,int((t-3)/ (7/3))) if ref else int((t-10)*.3)
        a=datos[claves[m]]
        fase=((t-3)*3/7 if ref else (t-10)*.3)-m
        paso=2*fase if ref else 10*fase
        rotulo(d,307,['Ti-6Al-4V','Al 6061-T6','Policarbonato'][m],84)
        if ref:
            dato=('Módulo elástico   '+decimal(a['E_MPa']/1000,1)+' GPa' if fase<.5 else 'Límite elástico   '+str(a['fluencia_MPa'])+' MPa')
            rotulo(d,424,dato,52,oro)
        else:
            rotulo(d,429,'Penetración   '+decimal(.3*paso)+' mm',65,oro)
        placa(im,m,paso,920,43,296)
        if ref:
            rotulo(d,1410,'Prueba lenta, no un disparo.',51)
            rotulo(d,1492,'Se impone el desplazamiento en la superficie.',38,gris,550,502,888)
            rotulo(d,1560,'Se sustituye así el contacto.',37,gris,550,502)
        else:
            rotulo(d,1425,'Corte central durante la carga',45)
            rotulo(d,1520,['Punzón de 9 mm de diámetro','Placa de 6 mm de espesor','Se aproxima el polímero con J2.'][m],44,gris,550,503,885)
    elif t<24:
        rotulo(d,314,'Perfil del punzón',81)
        rotulo(d,423,'Se prescribe un casquete esférico.',46,oro,550)
        placa(im,0,6+t-20,872,38,260)
        d.rounded_rectangle((58,1290,947,1572),25,'#28282d',outline=oro,width=2)
        for i,linea in enumerate(['# Casquete esférico (mm)','    R = 18.0','    return R - np.sqrt(R**2 - r**2)']):
            d.text((85,1320+i*67),linea,font=fuente(39,0),fill=oro if not i else blanco)
    else:
        fuerza=t>=36
        m=int((t-36)/2) if fuerza else int((t-24)/4)
        a=datos[claves[m]]
        local=(t-24)%4
        titulo='Fuerza máxima' if fuerza else ('¿Qué huella queda?' if t<25 else 'Huella permanente' if local<2.35 else 'Máximo de von Mises')
        valor=decimal(a['maxima_kN'])+' kN' if fuerza else decimal(a['permanente_mm'])+' mm' if local<2.35 else decimal(a['mises_MPa'],1)+' MPa'
        rotulo(d,289,titulo,68)
        rotulo(d,394,'Se retira la carga' if t<25 else nombres[m]+'   '+valor,66,oro)
        for i in range(3):
            y=595+311*i
            paso=min(15,10+5*(t-24))
            placa(im,i,paso,y,23,ancho=960)
            d.rounded_rectangle((60,y-65,1019,y+240),9,outline=oro if i==m else '#44464c',width=5 if i==m else 2)
            d.rounded_rectangle((72,y-57,372,y-4),10,vino if i==m else '#27292e')
            rotulo(d,y-32,nombres[i],36,blanco,650,222,285)
            if t>=25:
                campo='maxima_kN' if fuerza else 'permanente_mm' if local<2.35 else 'mises_MPa'
                fraccion=datos[claves[i]][campo]/max(b[campo] for b in datos.values())
                avance=min(1,((t-36)%2 if fuerza else local-2.35 if local>=2.35 else t-25 if m==0 else local)*2)
                d.line((88,y+211,990,y+211),'#42454a',10)
                d.line((88,y+211,88+902*fraccion*avance,y+211),oro if i==m else gris,10)
        frase=['El titanio tiene el mayor límite elástico.','El aluminio cede a menor tensión que el titanio.','El polímero recupera más su forma.'][m] if fuerza else 'El modelo no permite la perforación.'
        rotulo(d,1523,frase,43,blanco,600,501,880)
    if 3<=t<20:
        for i in range(400):
            d.line((435+i,1303,435+i,1320),color(maximo*(i/399)**2))
        rotulo(d,1311,'Von Mises',32,blanco,600,295,220)
        rotulo(d,1311,'MPa',29,gris,600,890)
    d.line((60,1600,940,1600),'#414146',4)
    d.line((60,1600,60+880*t/42,1600),oro,4)
    return im

if __name__=='__main__':
    portada=cuadro(30)
    portada.save(slug+'-portada.png')
    musica=Path.home()/f'musica-reoxlab/reoxlab-tema-{tema}-45s-norm.wav'
    with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x1920','-r','30','-i','-','-i',str(musica),'-t','45','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',slug+'-9x16-v100.mp4'],stdin=subprocess.PIPE) as proc:
        for i in range(1350):
            proc.stdin.write(cuadro(i/30).tobytes())
    assert proc.returncode==0
