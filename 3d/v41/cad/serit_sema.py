"""Kamera seridinin katlama semasi: duz serit uzerinde kat cizgilerinin yeri ve yonu (kablo yolundan hesaplanir).
Serit, kamera ucu solda, KONTAKLI YUZU bakana donuk cizilir. Cikti: ../_work/klavuz/serit.json"""
import json
import os
import numpy as np
import p41 as P
import cables as CB
import kask as KK
import rear as RR

u_ = lambda a: np.asarray(a, float) / np.linalg.norm(a)


def parcalar(side, kask=False):
    seg = KK.ffc(side) if kask else CB.ffc(side)
    pt = KK._bay if kask else CB.bay_pt
    vy = u_(pt(0, 10, 0) - pt(0, 0, 0))
    xw = u_(pt(10, 0, 0) - pt(0, 0, 0))
    ad2 = [n for n, _ in CB.ffc(side)[:2]]
    out = []
    for n, p in seg:
        p = [np.asarray(q, float) for q in p]
        if n.startswith("modul"):
            boy = KK.cable_len(side)[0] if kask else CB.boy(side)
            out.append(("modul a", p[:5], lambda c: vy))
            out.append(("modul b", CB.ilmek_noktalari(side, CB.BOY - boy, pt), lambda c: xw))
        elif kask and n not in ad2:
            out.append((n, p, lambda c: np.array([0, 1.0, 0])))
        else:
            out.append((n, p, lambda c, n=n: u_(CB._wdir(n, side, 64.0, c))))
    return out


def kamera_kontak(side):
    """HQ kart: soket kartin arkasinda (-x), serit yukari cikar; kontaklar karta (+x, sahneye) bakar."""
    return np.array([1.0, 0, 0])


def sema(side, kask=False):
    s, W, T, kat, donus = 0.0, None, None, [], []
    L = parcalar(side, kask)
    for i, (n, p, wf) in enumerate(L):
        q = [p[0]] + [b for a, b in zip(p[:-1], p[1:]) if np.linalg.norm(b - a) > 0.05]
        d = [u_(b - a) for a, b in zip(q[:-1], q[1:])]
        for k, di in enumerate(d):
            w = wf((q[k] + q[k + 1]) / 2)
            w = u_(w - (w @ di) * di)
            if W is None:                                  # W: seridin kendi enine ekseni; N = d x W kontakli yuze baksin
                W = w if np.cross(di, w) @ kamera_kontak(side) > 0 else -w
            else:
                if i and k == 0:
                    da, db = L[i - 1][3], di
                    if abs(da @ db) < 0.25 and abs(W @ db) > 0.75:
                        sg = float(np.sign(W @ db))
                        # calisan kisinin baktigi yon: tupte ve koprude yukari, cekirdekte kafa tarafi, modulde disari
                        isci = np.array([0, 0, 1.0]) if len(kat) < 2 else np.array([-1.0, 0, 0]) if n.startswith("cekirdek") else u_((KK._bay if kask else CB.bay_pt)(0, 0, 10) - (KK._bay if kask else CB.bay_pt)(0, 0, 0))
                        kat.append((round(float(s), 1), int(sg), "ice" if float(np.cross(da, W) @ isci) > 0 else "disa", n))
                        W = sg * da
                W = w if W @ w > 0 else -w
            s0 = np.linalg.norm(q[k + 1] - q[k])
            s += s0
        s -= CB.bend_save(q) if not n.startswith("cekirdekte") else 0.0
        L[i] = (n, p, wf, d[-1])
        son = (np.cross(d[-1], W))
    return s, kat, son


if __name__ == "__main__":
    R = {}
    for kask in (False, True):
        for side, nm in ((1, "sol"), (-1, "sag")):
            s, kat, N = sema(side, kask)
            pt = KK._bay if kask else CB.bay_pt
            ev = u_(pt(0, 10, 0) - pt(0, 0, 0))
            # Pi soketinde kontakli yuzun yonu: Ethernet'e bakmali (bolmede -v; Ethernet jaki soketlerin altinda)
            print("kask" if kask else "kafa", nm, "toplam", round(s, 1), kat, " Pi ucunda kontak yonu v:", round(float(N @ ev), 2))
            R[("kask_" if kask else "kafa_") + nm] = {"boy": round(s, 1), "kat": kat}
    os.makedirs("../_work/klavuz", exist_ok=True)
    json.dump(R, open("../_work/klavuz/serit.json", "w"), indent=1)
