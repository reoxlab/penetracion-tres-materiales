"""Indentación por simetría en mm, N y MPa. Ejecutar desde la raíz."""
import json
from pathlib import Path
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from jax_fem.generate_mesh import Mesh
from applications.finite_plasticity.model import Plasticity
import inspect

# Se conserva el retorno original del clon, cambiando únicamente sus constantes.
fuente = inspect.getsource(Plasticity.get_maps)
import textwrap
import jax.numpy as jnp
inicio = fuente.index('K =')
fin = fuente.index('def get_partial')
codigo = textwrap.dedent(fuente[:inicio]+'K, G, H1, sig0 = self.parametros\n\n        '+fuente[fin:])
espacio = dict(np=jnp, jax=jax)
exec(codigo, espacio)

class Placa(Plasticity):
    # Sin argumentos externos, devuelve los mapas J2 del clon para los parámetros en MPa.
    get_maps = espacio['get_maps']

def perfil(r):
    """Devuelve la altura del casquete en mm para radios r dentro del disco, en mm."""
    # Casquete esférico (mm)
    R = 18.0
    return R - np.sqrt(R**2 - r**2)

def resolver(nombre,E,nu,sy):
    """Resuelve un material (nombre, E y fluencia sy en MPa, nu adimensional). Guarda campos y devuelve métricas."""
    x=np.array([0,1.5,3,4.5,6,8,11,15,21,29,39,50.])
    z=np.linspace(0,6,5)
    forma=(len(x),len(x),len(z))
    p=np.stack(np.meshgrid(x,x,z,indexing='ij'),-1).reshape(-1,3)
    indices=np.indices(np.subtract(forma,1)).reshape(3,-1).T
    c=np.ravel_multi_index((indices[:,None]+np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])).T,forma).T
    Placa.parametros=(E/(3*(1-2*nu)),E/(2*(1+nu)),0.01*E,sy)
    a=Placa(Mesh(p,c),vec=3,dim=3,ele_type='HEX8')
    _,actualiza,tension=a.get_maps()
    act=jax.jit(jax.vmap(jax.vmap(actualiza)))
    sig=jax.jit(jax.vmap(jax.vmap(tension)))
    fijo=np.repeat((p[:,:2]==50).any(1)[:,None],3,1)
    fijo[:,:2]|=p[:,:2]==0
    r=np.linalg.norm(p[:,:2],axis=1)
    disco=(r<=4.5)&(p[:,2]==6)
    u=np.zeros_like(p)
    ext=u.copy()
    historia=[u.copy()]
    vm=[np.zeros(len(c))]
    curva=[[0.,0.]]
    errores=[]
    for i in range(1,16):
        carga=i<=10
        fijo[disco,2]=carga
        if carga:
            u[disco,2]=-np.maximum(0.,0.3*i-perfil(r[disco]))
        else:
            ext[disco,2]=reaccion*(15-i)/5
        libres=np.flatnonzero(~fijo.ravel())
        for it in range(60):
            f=np.asarray(a.newton_update([jnp.asarray(u)])[0])
            b=(f-ext).ravel()[libres]
            error=np.linalg.norm(b)
            if error<1e-5:
                break
            A=coo_matrix((np.asarray(a.V).ravel(),(a.I,a.J)),shape=(u.size,u.size)).tocsr()
            du=np.zeros_like(u)
            du.flat[libres]=spsolve(A[libres][:,libres],-b)
            for k in range(16):
                prueba=u+du*0.5**k
                res=np.asarray(a.compute_residual([jnp.asarray(prueba)])[0])-ext
                if np.linalg.norm(res[~fijo])<error:
                    u=prueba
                    break
            else:
                raise RuntimeError((nombre,i,it,error))
        else:
            raise RuntimeError((i,error))
        if carga:
            reaccion=f[disco,2].copy()
        fuerza=-4*f[disco,2].sum()/1000
        apoyo=4*f[(p[:,:2]==50).any(1),2].sum()/1000
        g=np.einsum('cni,cqnj->cqij',u[c],a.fe.shape_grads)
        assert np.linalg.det(g+np.eye(3)).min()>0
        s=np.asarray(sig(g,*a.internal_vars))
        a.internal_vars=act(g,*a.internal_vars)
        dev=s-np.trace(s,axis1=-2,axis2=-1)[...,None,None]*np.eye(3)/3
        vm.append(np.sqrt(1.5*(dev**2).sum((-1,-2))).max(1))
        historia.append(u.copy())
        curva.append([-u[4,2],fuerza])
        errores.append([float(error),float(abs(apoyo-fuerza))])
        print(nombre,i,it,curva[-1],vm[-1].max(),flush=True)
    np.savez_compressed('resultados/'+nombre,x=x,z=z,u=historia,mises=vm)
    return dict(E_MPa=E,nu=nu,fluencia_MPa=sy,H_MPa=0.01*E,permanente_mm=curva[-1][0],
                maxima_kN=max(v[1] for v in curva),mises_MPa=np.max(vm[:11]),curva_mm_kN=curva,
                residuo_N=max(v[0] for v in errores),balance_kN=max(v[1] for v in errores))

if __name__=='__main__':
    datos={}
    for material in [('Ti',114000,.34,880),('Al',68900,.33,276),('PC',2300,.37,62)]:
        datos[material[0]]=resolver(*material)
        Path('resultados/medidas.json').write_text(json.dumps(datos,indent=2)+'\n')
