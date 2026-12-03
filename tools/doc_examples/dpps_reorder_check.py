# SPDX-License-Identifier: Apache-2.0

import os
import numpy as np
_here = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(_here, 'dpps.py')).read().split('# =============================================================== run')[0])
A=np.array([0.0,0.0,0.0]); aA=1.8
B=np.array([0.5,-0.3,1.1]); aB=1.1
C=np.array([1.4,0.9,-0.4]); aC=1.2
D=np.array([2.1,-0.6,0.7]); aD=0.7
Rm=ph_frame(A,B,C,D); Ar,Br,Cr,Dr=(Rm@v for v in (A,B,C,D))
p=aA+aB; q=aC+aD; rho=p*q/(p+q)
P=(aA*Ar+aB*Br)/p; Q=(aC*Cr+aD*Dr)/q; PQ=P-Q
sb=1/(2*p); sk=1/(2*q); QCx=(Q-Cr)[0]; PQx=PQ[0]
T=rho*(PQ@PQ); F=[boys(m,T) for m in range(5)]
KAB=exp(-aA*aB/p*((Ar-Br)@(Ar-Br))); KCD=exp(-aC*aD/q*((Cr-Dr)@(Cr-Dr)))
pref=2*pi**2.5/(p*q*sqrt(p+q)); scale=pref*KAB*KCD

print("=== STEP2: E を記号で（PH フレーム, 種=1 規約） ===")
print(f"  sb = 1/(2p) = {sb:.8f}")
print(f"  E21_1 = 3*sb^2 = {3*sb**2:.8f}   (B-3 の 0.08917955 と照合: K^x_AB=1 なので一致)")
print(f"  E21_3 = sb^3   = {sb**3:.8f}   (B-3 の 0.00512526)")
print(f"  ket: E10_0 = QCx = {QCx:.8f},  E10_1 = sk = {sk:.8f}")
print(f"  (B-3 の ket 値は種 K^x_CD={exp(-aC*aD/q*((Cr-Dr)[0])**2):.6f} 込み: QCx*K = {QCx*exp(-aC*aD/q*((Cr-Dr)[0])**2):.8f})")

print("\n=== STEP3: R を記号で（rho^m F_m と PQx の式） ===")
R100 = -2*rho*PQx*F[1]
R200 = 4*rho**2*PQx**2*F[2] - 2*rho*F[1]
R300 = -8*rho**3*PQx**3*F[3] + 12*rho**2*PQx*F[2]
R400 = 16*rho**4*PQx**4*F[4] - 48*rho**3*PQx**2*F[3] + 12*rho**2*F[2]
print(f"  R100 = -2rho*PQx*F1                          = {R100:+.8f}  (B-4: -0.04689463)")
print(f"  R200 = 4rho^2PQx^2*F2 - 2rho*F1              = {R200:+.8f}  (B-4: -0.16883471)")
print(f"  R300 = -8rho^3PQx^3*F3 + 12rho^2PQx*F2       = {R300:+.8f}  (B-4: +0.12418863)")
print(f"  R400 = 16rho^4PQx^4*F4 - 48rho^3PQx^2*F3 + 12rho^2*F2 = {R400:+.8f}  (B-4: +0.40685642)")

print("\n=== STEP4: 4 生存項に代入して展開 -> 7 単項式 ===")
monos = [
 ("-6 sb^2 QCx PQx * rhoF1",      -6*sb**2*QCx*PQx        * rho*F[1]),
 ("+6 sb^2 sk      * rhoF1",       6*sb**2*sk             * rho*F[1]),
 ("-12 sb^2 sk PQx^2 * rho2F2",  -12*sb**2*sk*PQx**2      * rho**2*F[2]),
 ("+12 sb^3 QCx PQx * rho2F2",    12*sb**3*QCx*PQx        * rho**2*F[2]),
 ("-12 sb^3 sk      * rho2F2",   -12*sb**3*sk             * rho**2*F[2]),
 ("-8 sb^3 QCx PQx^3 * rho3F3",   -8*sb**3*QCx*PQx**3     * rho**3*F[3]),
 ("+48 sb^3 sk PQx^2 * rho3F3",   48*sb**3*sk*PQx**2      * rho**3*F[3]),
 ("-16 sb^3 sk PQx^4 * rho4F4",  -16*sb**3*sk*PQx**4      * rho**4*F[4]),
]
tot=0
for nm,v in monos: tot+=v; print(f"  {nm:36s} = {v:+.10e}")
print(f"  8 単項式の和 = {tot:+.10e}")
# ladder check
lad = 3*sb**2*(QCx*R100 - sk*R200) + sb**3*(QCx*R300 - sk*R400)
print(f"  梯子順の和   = {lad:+.10e}   diff={abs(tot-lad):.2e}")

print("\n=== STEP5: (rho^m F_m, bra) でグルーピング -> 5 本の h x ket多項式 ===")
hs = [
 ("h1 = rho F1 * sb^2",   rho*F[1]*sb**2,    "6 sk - 6 QCx PQx",      6*sk-6*QCx*PQx),
 ("h2 = rho^2 F2 * sb^2", rho**2*F[2]*sb**2, "-12 sk PQx^2",          -12*sk*PQx**2),
 ("h3 = rho^2 F2 * sb^3", rho**2*F[2]*sb**3, "-12 sk + 12 QCx PQx",   -12*sk+12*QCx*PQx),
 ("h4 = rho^3 F3 * sb^3", rho**3*F[3]*sb**3, "48 sk PQx^2 - 8 QCx PQx^3", 48*sk*PQx**2-8*QCx*PQx**3),
 ("h5 = rho^4 F4 * sb^3", rho**4*F[4]*sb**3, "-16 sk PQx^4",          -16*sk*PQx**4),
]
tot2=0
for nm,h,knm,k in hs:
    tot2+=h*k
    print(f"  {nm:22s} = {h:+.8e}   x  ({knm}) = {k:+.8e}   -> {h*k:+.10e}")
print(f"  5 本の和 = {tot2:+.10e}   diff vs 展開 = {abs(tot2-tot):.2e}")

print(f"\n=== STEP6: スケールを掛けて B-5 と照合 ===")
print(f"  scale = pref*K_AB*K_CD = {pref:.8f} * {KAB:.8f} * {KCD:.8f} = {scale:.8f}")
print(f"  scale * 和 = {scale*tot2:.12e}")
print(f"  B-5 の値   = 3.332288276130e-04")
