# SPDX-License-Identifier: Apache-2.0

"""Evaluate (dp|ps) the GENERATOR's way (accumulator table from
phmd_cse_prototype.build_accumulator_table) and compare with the
ladder-order computation shown in dpps_example.html."""
import os, sys, numpy as np
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_here))  # tools/ (phmd_cse_prototype)
from phmd_cse_prototype import build_accumulator_table, CART, NF
exec(open(os.path.join(_here, 'dpps.py')).read().split('# =============================================================== run')[0])

# --- same quartet as the page ---
A=np.array([0.0,0.0,0.0]); aA=1.8
B=np.array([0.5,-0.3,1.1]); aB=1.1
C=np.array([1.4,0.9,-0.4]); aC=1.2
D=np.array([2.1,-0.6,0.7]); aD=0.7
lA,lB,lC,lD=2,1,1,0
Rm=ph_frame(A,B,C,D); Ar,Br,Cr,Dr=(Rm@v for v in (A,B,C,D))
rot,_=eri_block(Ar,Br,Cr,Dr,aA,aB,aC,aD,lA,lB,lC,lD)   # ladder order (page)

# --- atoms in the PH frame ---
p=aA+aB; q=aC+aD; rho=p*q/(p+q)
P=(aA*Ar+aB*Br)/p; Q=(aC*Cr+aD*Dr)/q; PQ=P-Q
T=rho*(PQ@PQ)
vals={'PAz':(P-Ar)[2],'PBz':(P-Br)[2],'sigma_b':1/(2*p),
      'QCx':(Q-Cr)[0],'QDx':(Q-Dr)[0],'QCz':(Q-Cr)[2],'QDz':(Q-Dr)[2],
      'sigma_k':1/(2*q),'PQx':PQ[0],'PQy':PQ[1],'PQz':PQ[2],'rho':rho}
ATOMS=('PAz','PBz','sigma_b','QCx','QDx','QCz','QDz','sigma_k','PQx','PQy','PQz','rho')
KAB=exp(-aA*aB/p*((Ar-Br)@(Ar-Br))); KCD=exp(-aC*aD/q*((Cr-Dr)@(Cr-Dr)))
pref=2*pi**2.5/(p*q*sqrt(p+q))
scale=pref*KAB*KCD
F=[boys(m,T) for m in range(lA+lB+lC+lD+1)]

# --- generator's table ---
tab=build_accumulator_table(lA,lB,lC,lD)
acc_keys=tab['acc_keys']; groups=tab['groups']

# Stage-1: evaluate each shared accumulator h ONCE (this is what the bra loop does)
def bra_mono(bt): return vals['PAz']**bt[0]*vals['PBz']**bt[1]*vals['sigma_b']**bt[2]
h={}
for (m,j,bt) in acc_keys:
    h[(m,j,bt)] = (rho**m)*F[m]*(vals['PQz']**j)*bra_mono(bt)

# Stage-2: each component = sum over acc of h * (ket-only polynomial)
def ket_mono(kt):
    names=('QCx','QDx','QCz','QDz','sigma_k','PQx','PQy')
    v=1.0
    for nm,pw in zip(names,kt): v*=vals[nm]**pw
    return v

na,nb,nc,nd=len(CART[lA]),len(CART[lB]),len(CART[lC]),len(CART[lD])
gen=np.zeros((na,nb,nc,nd)); n_products=0
for ia in range(na):
 for ib in range(nb):
  for ic in range(nc):
   for id_ in range(nd):
    idx=((ia*nb+ib)*nc+ic)*nd+id_
    s=0.0
    for acc_key,km in groups[idx].items():
        kpoly=sum(cf*ket_mono(kt) for kt,cf in km.items())
        n_products+=len(km)
        s+=h[acc_key]*kpoly
    gen[ia,ib,ic,id_]=scale*s

err=np.abs(gen-rot).max()
print('=== 一致検証: ジェネレータ順 vs 梯子順（dpps_example.html） ===')
print(f'  max |diff| = {err:.3e}   (max|value| = {np.abs(rot).max():.3e}, 相対 {err/np.abs(rot).max():.1e})')
print()
print('=== 演算構造の比較 ===')
print(f'  共有アキュムレータ h の個数（Stage 1 で 1 回ずつ）: {len(acc_keys)}')
per_comp=[len(groups[i]) for i in range(54)]
print(f'  成分あたりの h 参照数: min {min(per_comp)} / max {max(per_comp)} / 合計 {sum(per_comp)}')
print(f'  もし h を共有しなければ: {sum(per_comp)} 回の (m,j,bra) 評価が必要 -> 共有で {len(acc_keys)} 回に')
print(f'  ket 係数積の総数（Stage 2）: {n_products}')
print()
print('  ページ B-5 の数え方（E積×E積×R の項数）: 250')
print('  ジェネレータの数え方: h', len(acc_keys), '個 + ket多項式の積', n_products, '個（さらに実カーネルは k 単項式を hoist して再利用）')
# sample: component (d_xx p_x | p_x s) idx=0
print()
print('=== 成分 0 (d_xx p_x|p_x s) の Stage-2 内訳 ===')
for acc_key,km in sorted(groups[0].items()):
    m,j,bt=acc_key
    terms=' + '.join(f'{cf}*{"*".join([n for n,pw in zip(("QCx","QDx","QCz","QDz","sk","PQx","PQy"),kt) for _ in range(pw)]) or "1"}' for kt,cf in sorted(km.items()))
    print(f'  h(m={m},PQz^{j},bra={bt}) * ({terms})')
