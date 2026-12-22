"""Tutma kontrolu: her tirnak / kanca / kilit gercekten tutuyor mu? Parca, kacacagi yone azicik itilir; engele carpmasi GEREKIR.
(Bir kancanin modelden sessizce kaybolmasini yalniz bu kontrol yakalar.)"""
import math
import numpy as np
import p41 as P
import sdfk as S
import asm as A
import komp as K
import rear as RR
import mount as M
import bant as BN
from chk_path import Tr, Rx, Ry


def push(name, m, obs, move, need=0.4):
    """move: [4x4]; ilk carpma adimini ve hacmi yaz."""
    o = obs[0]
    for q in obs[1:]:
        o = o + q
    v0 = (m ^ o).volume()
    best = 0.0
    for T in move:
        best = max(best, (m.transform(np.asarray(T)[:3]) ^ o).volume() - v0)
    ok = best > need
    print(f"{'TUTUYOR' if ok else 'TUTMUYOR':9s} {name:58s} carpma {best:7.2f} mm3")
    return ok


def main():
    p = lambda k: A.part(k)[0]
    r = []
    st = lambda v, d: [Tr(np.array(v, float) / np.linalg.norm(v) * d)]
    # tup
    r.append(push("kovan ust kancalari (1.0 mm geri cek)", p("kovan") ^ S.m_box(-10, 80, -30, 30, 5, 40), [p("orta")], st((-1, 0, 0), 1.0)))
    r.append(push("siperlik tirnaklari (0.8 mm one cek)", p("siperlik"), [p("orta")], st((1, 0, 0), 0.8), 2.0))
    r.append(push("siperlik tik kilidi (6 derece geri cevir)", p("siperlik"), [p("orta")], [Rx(6, (0, 0, 0)), Rx(-6, (0, 0, 0))], 0.15))
    r.append(push("goz lastigi (1.2 mm geri cek)", p("goz_lastigi"), [p("kovan")], st((-1, 0, 0), 1.2), 5.0))
    r.append(push("on lastik (1.0 mm one cek)", p("on_lastik"), [p("siperlik")], st((1, 0, 0), 1.0), 5.0))
    r.append(push("tup kapagi boncugu (0.6 mm kaldir)", p("tup_kapak"), [p("kovan"), p("orta")], st((0, 0, 1), 0.6), 1.0))
    # kopru
    r.append(push("kopru kapagi arka pimleri (arka ucu 1 mm kaldir)", p("kopru_kapak"), [p("kopru_govde")], [Ry(1.2, (78, 0, 43))], 0.4))
    r.append(push("kopru kapagi (vidasiz one cekme: pim olugu acik)", p("kopru_kapak"), [p("kopru_govde")], st((0, 0, 1), 1.6), 0.4))
    # catal kapagi, cekirdek yuvalari
    r.append(push("catal kapagi dilleri (0.8 mm kaldir)", p("catal_kapak") ^ S.m_box(-2, 30, -30, 30, 30, 80), [p("catal")], st((P.FORK_E2[0], 0, P.FORK_E2[1]), 0.8), 2.0))
    core = p("cekirdek")
    c1 = BN.path(1)
    t1 = c1["t"][8]
    near = S.m_box(-60, 30, -60, 60, 0, 110)
    r.append(push("kablo bandi T ucu (bant yonunde 1.5 mm cek)", p("kablo_bandi") ^ near, [core], st(t1, 1.5), 8.0))
    r.append(push("sag kanat T ucu (kayis yonunde 1.5 mm cek)", p("sag_kanat") ^ near, [core], st(t1 * [1, -1, 1], 1.5), 8.0))
    _, ss, tt, _, _ = BN._top_path()
    q = tt[int(np.argmin(np.abs(ss - 4)))]
    r.append(push("ust baglanti T ucu (tepeye 1.2 mm cek)", p("ust_baglanti"), [core], st((q[0], 0, q[1]), 1.2), 6.0))
    r.append(push("yuva tapasi (alt yuvadan asagi 1.2 mm cek)", p("yuva_tapa"), [core], st((0, 0, -1), 1.2), 4.0))
    for k, nm in (("kablo_bandi", "kablo bandi"), ("sag_kanat", "sag kanat"), ("ust_baglanti", "ust baglanti")):                      # yuva tapasini ped tutar, boncugu yok sayilir
        r.append(push(f"{nm} T boncugu (pedsiz, 1.2 mm geri cek)", p(k) ^ near, [core], [Tr((-d, 0, 0)) for d in (0.6, 0.9, 1.2, 1.5)], 0.15))
    r.append(push("ped boncugu (0.8 mm geri cek)", p("ped"), [core], st((-1, 0, 0), 0.8), 8.0))
    i = int(np.argmin(np.abs(c1["s"] - 100)))
    q = c1["p"][i]
    r.append(push("bandin ic kapagi (0.8 mm kafaya cek)", p("bant_ic_kapak") ^ S.m_box(q[0] - 10, q[0] + 10, q[1] - 10, q[1] + 10, 0, 90), [p("kablo_bandi")], st(-c1["n"][i], 0.8), 2.0))
    for s, nm in ((1, "sol"), (-1, "sag")):
        r.append(push(f"indirme dayamasi {nm} (on birim 1.5 derece daha asagi)", K_stop(s), [core], [Ry(1.5, (P.PU[0], 0, P.PU[1]))], 0.8))
    r.append(push("boyunlu kapak on dili (onunu 0.8 mm kaldir)", p("tup_kapak") ^ S.m_box(48, 60, -30, 30, 0, 40), [p("kovan"), p("orta")], st((0.0, 0, 1), 0.8), 1.0))
    # arka modul
    nR = np.array([P.RM_S, 0, P.RM_C])
    nL = np.array([-P.RM_S, 0, P.RM_C])
    r.append(push("batarya kapagi sag dilleri (1.2 mm kaldir)", p("batarya_kapagi"), [p("arka_taban")], st(nR, 1.2), 0.5))
    r.append(push("dis kabuk sag tirnaklari (1.0 mm disa cek)", p("arka_kabuk"), [p("arka_taban")], st((0, 0, 1), 1.0), 3.0))
    for n_ in ("yastik_sol_ust", "yastik_sol_alt"):
        r.append(push(f"{n_} rayi (1.0 mm cek)", p(n_), [p("arka_taban")], st(-nL, 1.0), 5.0))
    for n_ in ("yastik_sag_ust", "yastik_sag_alt"):
        r.append(push(f"{n_} rayi (1.0 mm cek)", p(n_), [p("arka_taban")], st(-nR, 1.0), 5.0))
    # kablo bandinin ayaklari pimlerde ve kabugun kaburgalari altinda
    loc = np.linalg.inv(np.vstack([RR._place(RR.origin_x()), [0, 0, 0, 1.0]]))[:3]
    b = p("kablo_bandi").transform(loc) ^ S.m_box(-90, -30, -60, 60, -40, 40)
    r.append(push("bant ayaklari pimlerde (1 mm disari cek)", b, [p("arka_taban")], st((-np.cos(P.RM_PHI), 0, -np.sin(P.RM_PHI)), 1.0), 4.0))
    r.append(push("bant ayaklari kabuk kaburgasinin altinda (0.8 mm kaldir)", b ^ S.m_box(-61, -50, -60, 60, -40, 40), [p("arka_kabuk")], st(nL, 0.8), 1.0))
    print("SONUC:", sum(r), "/", len(r), "tutuyor")


def K_stop(s):
    return {k: m for k, m, _ in K.fork_hw()[0]}[f"M3x12_dayama_{s}"]


if __name__ == "__main__":
    main()
