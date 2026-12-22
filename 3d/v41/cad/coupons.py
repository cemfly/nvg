"""Deneme kuponlari: gercek parcalardan kesilir (ayni olcu), once bunlar basilir."""
import math
import manifold3d as mf
import p41 as P
import sdfk as S
import asm as A


def holes():
    """delik kuponu: M3 insert 4.0/4.1/4.2, M2.5 insert 3.2/3.3/3.4, M2.5 kilavuz 2.1/2.2/2.3/2.4 (duseyde tablaya dik)."""
    m = S.m_prism(S.rrect_poly(33, 14, 3), "z", 0, 7.0)
    x = -28.0
    for i, d in enumerate((4.0, 4.1, 4.2)):
        m = m - S.m_cyl((x + i * 8.5, 7.5, 1.0), (x + i * 8.5, 7.5, 8), d / 2)
        for k in range(i + 1):
            m = m - S.m_cyl((x + i * 8.5 - 1.4 + k * 1.4, 1.8, 6.4), (x + i * 8.5 - 1.4 + k * 1.4, 1.8, 8), 0.45)
    for i, d in enumerate((3.2, 3.3, 3.4)):
        m = m - S.m_cyl((x + 30 + i * 8.0, 7.5, 1.0), (x + 30 + i * 8.0, 7.5, 8), d / 2)
        for k in range(i + 1):
            m = m - S.m_cyl((x + 30 + i * 8.0 - 1.4 + k * 1.4, 1.8, 6.4), (x + 30 + i * 8.0 - 1.4 + k * 1.4, 1.8, 8), 0.45)
    for i, d in enumerate((2.1, 2.2, 2.3, 2.4)):
        m = m - S.m_cyl((x + i * 8.0, -6.0, -1), (x + i * 8.0, -6.0, 8), d / 2)
        for k in range(i + 1):
            m = m - S.m_cyl((x + i * 8.0 - 2.1 + k * 1.4, -11.0, 6.4), (x + i * 8.0 - 2.1 + k * 1.4, -11.0, 8), 0.45)
    # gecis delikleri M2 / M2.5 / M3
    for i, d in enumerate((P.M2_CLR, P.M25_CLR, P.M3_CLR)):
        m = m - S.m_cyl((x + 36 + i * 7.0, -6.0, -1), (x + 36 + i * 7.0, -6.0, 8), d / 2)
    return m


def lens_seat():
    """kovanin goz ucu: mercek, ara halka, mercek halkasi ve goz lastigi bunda denenir."""
    return A.part("kovan")[0] ^ S.m_box(-10, 9.5, -30, 30, -30, 30)


def bayo_ring():
    """orta govdenin on halkasi: siperlik kupona takilip cevrilir."""
    m = A.part("orta")[0] ^ S.m_box(61.8, 80, -30, 30, -30, 24.6)
    return S.biggest(m ^ (S.m_cyl((60, 0, 0), (80, 0, 0), 26.5)))[0]


def bayo_neck():
    return A.part("siperlik")[0] ^ S.m_box(60, 75.0, -30, 30, -30, 30)


def crown_panel():
    """tac yuvasi: kodlayici, somun ve tac bunda denenir."""
    m = A.part("kopru_kapak")[0] ^ S.m_cyl((P.CROWN_X, 0, 34), (P.CROWN_X, 0, 60), 17.0)
    return S.biggest(m ^ S.m_box(0, 100, -30, 30, 36.5, P.CROWN_PAN_Z))[0]      # yalniz panel + nervurlar: ust yuzu tablada, desteksiz


def joint_arm():
    m = A.part("catal")[0] ^ S.m_cyl((P.PU[0], -30, P.PU[1]), (P.PU[0], -10, P.PU[1]), 13.0)
    return S.biggest(m)[0]


def joint_pylon():
    m = A.part("cekirdek")[0] ^ S.m_cyl((P.PU[0], -40, P.PU[1]), (P.PU[0], -(P.PYL_Y[0] + 0.03), P.PU[1]), 13.0)      # ic yuzu tablada; indirme rafinin cikintisi disarida kalir
    return S.biggest(m)[0]


def ffc_jig():
    """45 derece katlama mastari: serit iki kenar arasina yatirilir, egik kenardan katlanir."""
    w = 16.4
    m = S.m_prism([(0, -w / 2 - 4), (46, -w / 2 - 4), (46 + w + 8, w / 2 + 4), (0, w / 2 + 4)], "z", 0, 1.6)
    for s in (1, -1):
        y0, y1 = sorted((s * w / 2, s * (w / 2 + 4)))
        x1 = 46 + (0 if s < 0 else w + 4)
        m = m + S.m_prism([(0, y0), (x1 - 2, y0), (x1 - 2 + (4 if s > 0 else 4), y1), (0, y1)], "z", 0, 2.4)
    for i in range(1, 5):
        m = m - S.m_box(i * 10 - 0.25, i * 10 + 0.25, -w / 2, w / 2, 1.3, 2)
    # egik kenardan tasan fazlayi kirp
    return m ^ S.m_prism([(-1, -40), (46 - 27.8, -40), (46 + w + 8 + 28, 28 + w / 2), (-1, 28 + w / 2)], "z", -1, 5)


PARTS = {"D1_delik_insert": (holes, "metal", (0, 0, 1)), "D2_mercek_yuvasi": (lens_seat, "metal", (1, 0, 0)), "D3a_siperlik_yuvasi": (bayo_ring, "metal", (-1, 0, 0)),
         "D3b_siperlik_boynu": (bayo_neck, "metal", (-1, 0, 0)), "D4_tac_yuvasi": (crown_panel, "metal", (0, 0, -1)), "D5a_mafsal_kol": (joint_arm, "metal", (0, 1, 0)),
         "D5b_mafsal_pilon": (joint_pylon, "metal", (0, -1, 0)), "D6_serit_katlama_mastari": (ffc_jig, "metal", (0, 0, 1))}
