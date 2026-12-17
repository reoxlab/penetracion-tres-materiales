"""Comprobaciones independientes del orden de respuesta entre materiales."""
import json
import subprocess
from pathlib import Path
import numpy as np
import pytest
from PIL import ImageChops
from scripts import video

@pytest.mark.parametrize('m',range(3))
def test_equilibrio(m):
    """Verifica los quince incrementos del material m y el equilibrio en N. No devuelve valor."""
    d=video.datos[video.claves[m]]
    u,v=video.campos[m]
    assert np.isfinite(u).all() and np.isfinite(v).all()
    assert d['residuo_N']<1e-5 and d['balance_kN']<1e-7
    x,f=np.array(d['curva_mm_kN']).T
    assert len(x)==16 and np.isfinite(f).all()
    assert np.allclose(x,6-u[:,0,0,-1,2])
    assert np.allclose(x[:11],np.linspace(0,3,11))
    assert np.all(np.diff(f[:11])>0)
    assert np.allclose(f[10:],np.linspace(f[10],0,6))
    assert 0<=d['permanente_mm']==x[-1]<=3
    assert 0<d['maxima_kN']==max(f)
    assert 0<d['mises_MPa']==v[:11].max()
    assert np.allclose(u[:, -1],u[0,-1]) and np.allclose(u[:,:, -1],u[0,:, -1])

def test_archivo():
    """Lee sin parámetros el contenedor y comprueba duración, formatos y muestreo. No devuelve valor."""
    streams=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',video.slug+'-9x16-v100.mp4']))['streams']
    v,a=streams
    assert (v['width'],v['height'],v['r_frame_rate'],v['nb_frames'])==(1080,1920,'30/1','1350')
    assert v['codec_name']=='h264' and a['codec_name']=='aac'
    assert float(v['duration'])==float(a['duration'])==45

def test_secuencia():
    """Sin entradas, comprueba descenso inicial, textos posibles y límites de tarjeta. No devuelve valor."""
    a,b=[np.array(video.cuadro(t)) for t in (0,1/30)]
    assert np.any(a[600:940,130:260]!=b[600:940,130:260])
    assert ImageChops.difference(video.cuadro(42),video.cuadro(44.99)).getbbox() is None
    assert video.cuadro(1259/30).getpixel((0,0))!=(128,0,30)
    assert video.cuadro(42).getpixel((0,0))==(128,0,30)
    assert 'inspirado en' not in (Path(video.__file__).read_text()+str(video.datos)).lower()

def test_publicacion():
    """Verifica la extensión del texto para X, incluidos fecha y crédito. Sin entradas ni retorno."""
    texto=Path(video.slug+'-texto-publicacion.md').read_text()
    assert len(texto.split('## X\n')[1].split('## ')[0].strip())<=280
