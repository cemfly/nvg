"""Kaldirma ve kafa kontrolu: on birim ust mafsal etrafinda 0..110 derece; IPD uclarinda."""
import numpy as np
import asm as A
import p41 as P
import sdfk as S
import head as HD
import chk_static as CS
import gorsel as G


def head_gap(objs, face=True):
    r = {}
    for k, m in objs:
        v = np.asarray(m.to_mesh().vert_properties)[:, :3].astype(float)
        if len(v) > 9000:
            v = v[:: len(v) // 9000 + 1]
        r[k] = float(HD.head(v[:, 0], v[:, 1], v[:, 2], face=face).min())
    return r


if __name__ == "__main__":
    fixed_extra = [("tepe_kayisi", G.top_strap()[0])]
    for ipd in (58.0, 64.0, 70.0):
        mv, fx = CS.front_objs(ipd)
        g = head_gap(mv + fx)
        print(f"IPD {ipd:.0f} inik: kafaya en yakin ->", {k: round(v, 1) for k, v in sorted(g.items(), key=lambda t: t[1])[:6]})
    mv, fx = CS.front_objs(64.0)
    for ipd in (58.0, 70.0):
        mv, fx = CS.front_objs(ipd)
        mv = [(k, m) for k, m in mv if k != "catal_kapak"]
        fxs = fx + fixed_extra
        fb = [CS.bb(m) for _, m in fxs]
        for a in range(0, 121, 10):
            tot = []
            hg = 1e9
            hk = ""
            for k, m in mv:
                q = A.lifted(m, float(a))
                lo, hi = CS.bb(q)
                for (fk, fm), (l2, h2) in zip(fxs, fb):
                    if np.any(lo > h2) or np.any(l2 > hi):
                        continue
                    v = (q ^ fm).volume()
                    if v > 0.3 and not CS.allowed(k, fk, v)[0]:
                        tot.append((round(v, 1), k, fk))
                v = np.asarray(q.to_mesh().vert_properties)[:, :3].astype(float)
                v = v[:: max(1, len(v) // 1500)]
                d = float(HD.head(v[:, 0], v[:, 1], v[:, 2]).min())
                if d < hg:
                    hg, hk = d, k
            print(f"IPD {ipd:.0f} kaldirma {a:3d}: cakisma {len(tot)} {sorted(tot, reverse=True)[:3]}  kafaya min {hg:.1f} ({hk})")
