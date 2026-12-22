"""NVG v4.1 - merkezi olculer (tek dogru kaynak). Birim mm.

Eksenler: x ileri (gozden sahneye), y SOLA, z yukari. Orijin: iki goz merceginin ortasi.
Tup yerel cercevesi: ayni eksenler, orijin o tupun optik ekseninde. Sol tup modellenir, sag tup aynasidir:
yerelde ic yan (burun tarafi) = -y.
[DS] datasheet  [STEP] resmi 3D dosya  [TEYIT] kumpasla dogrula  [KARAR] docs/v41_KARARLAR.md
"""
import math

# ------------------------------------------------------------------ genel
WALL = 1.28                     # dis kabuk eti (3 cizgi x 0.42; agirlik icin 1.65'ten indirildi)
GAP = 0.4                       # parca birlesiminde golge boslugu
EDGE = 0.6                      # birlesim kenari yuvarlatmasi
CLR = 0.30                      # kayar gecme (tek yan)
M2_CLR, M25_CLR, M3_CLR, M5_CLR = 2.6, 3.1, 3.6, 5.6        # FDM kuculmesi dahil (v4 D26)
M2_PIL, M25_PIL = 1.8, 2.3                                  # kendinden kilavuz
INS_M3_D, INS_M3_L = 4.0, 4.8                               # kisa M3 insert (4.6 x 4.0)
INS_M25_D, INS_M25_L = 3.2, 4.5                             # M2.5 insert (3.5 x 4.0)
# vida baslari (cap, yukseklik) - cakisma kontrolu bunlari kullanir
HEAD = {"M2": (4.0, 1.7), "M2.5": (4.7, 2.6), "M3": (5.7, 3.1), "M3csk": (6.2, 1.8), "M2.5csk": (5.2, 1.5),
        "M5": (8.7, 5.0), "M5btn": (9.6, 2.8)}
M5_WASH_D, M5_WASH_T = 10.0, 1.0                            # DIN 125
M5_CONE_D, M5_CONE_T = 11.0, 1.6                            # DIN 6796 yayli konik pul (serbest boy)
M5_WIDE_D, M5_WIDE_T = 15.0, 1.2                            # DIN 9021 genis pul (catal ust mafsali)
M4_WIDE_D, M4_WIDE_T = 12.0, 1.0                            # DIN 9021 M4 (catal alt mafsali)
M5_NUT_AF, M5_NUT_H = 8.0, 4.7                              # DIN 934 (nyloc 5.0)
NUT_SEAT = 5.5                                              # mentese somununun oturma derinligi (arka kulagin arka yuzunden): kapak donerken etek somuna degmesin

# ------------------------------------------------------------------ satin alinan parcalar (v4 ile ayni kaynak)
HQ_W, HQ_T, HQ_HOLE = 38.0, 1.4, 15.0
HQ_HOUSING_D, HQ_HOUSING_L = 30.75, 10.35
HQ_RING_D, HQ_RING_X0, HQ_RING_X1 = 36.0, 12.95, 18.58
HQ_FFC_H, HQ_FFC_W, HQ_FFC_D = 2.75, 22.0, 5.71
HQ_LOCK_X0, HQ_LOCK_X1, HQ_LOCK_W, HQ_LOCK_Z = 6.6, 11.8, 10.2, 20.4
LENS_D, LENS_L, LENS_D_MAX, LENS_L_MAX = 30.0, 34.0, 32.0, 36.5
LCD_PCB_R, LCD_TAB, LCD_TAB_HW, LCD_TAB_MAXR = 18.75, 21.70, 11.1, 22.78
LCD_PCB_BACK, LCD_ST_END, LCD_DEPTH = 3.60, 6.10, 9.20
LCD_ST = [(9.3, 13.35), (-9.3, 13.35), (-9.3, -13.35), (9.3, -13.35)]       # (xm, ym) -> tup (y=ym, z=-xm)
LCD_CONN = (-11.2, -3.8, 10.0)
LCD_PLUG_BACK = 14.4
LCD_ACTIVE_R = 16.2

# --- goz mercegi: v3'ten kalan Cardboard mercegi [TEYIT: cap, kenar, merkez, odak]
EP_D, EP_EDGE_T, EP_CENTER_T, EP_F = 34.0, 3.0, 7.0, 40.0
EP_SCREEN = 39.3                # ekran cami - mercek merkezi (v3'te 39.6; Cardboard tasarimi 39.3)
EP_SPACER = 1.5                 # nominalde takili ara halka; 0..3 arasi degisir -> 37.8..40.8
EYE_RELIEF = 22.0               # kornea - mercek merkezi [KARAR]

# ------------------------------------------------------------------ IPD mentesesi (v4'te dogrulanan geometri)
IPD_NOM, IPD_MIN, IPD_MAX = 64.0, 58.0, 70.0
HY, HZ = 17.0, 33.5             # mentese ekseni |y|, z
ARM_R = math.hypot(IPD_NOM / 2 - HY, HZ)
ARM_PHI0 = math.degrees(math.atan2(IPD_NOM / 2 - HY, HZ))


def ipd_to_delta(ipd):
    """IPD -> tupun mentese etrafinda nominalden donusu (derece, + disa)."""
    return math.degrees(math.asin((ipd / 2 - HY) / ARM_R)) - ARM_PHI0


def pod_center(ipd, side):
    d = math.radians(ipd_to_delta(ipd) + ARM_PHI0)
    return side * (HY + ARM_R * math.sin(d)), HZ - ARM_R * math.cos(d)


# ------------------------------------------------------------------ tup istasyonlari (x, yerel)
X_CUP = -16.0                   # goz lastigi yuzu
X_B0 = -4.6                     # kovan arka ucu
X_LIP = -3.0                    # mercek dudagi (mercek onden dusurulur, buna dayanir)
X_GLASS = EP_SCREEN
X_LCD_PCB_B = X_GLASS + LCD_PCB_BACK        # 42.9
X_CARR0 = X_GLASS + LCD_ST_END              # 45.4
CARR_T = 2.0
X_P1 = X_CARR0 + CARR_T                     # 47.4 kovan / orta govde birlesimi
X_HQB = 52.0
X_HQF = X_HQB + HQ_T                        # 53.4
X_RING0 = 58.0                              # orta govdenin dolu on halkasi baslar (mentese boynu altinda)
X_RING1 = 60.4                              # halkanin geri kalaninda baslangic (agirlik)
X_P2 = 69.5                                 # orta govde / siperlik birlesimi (mentese gobegi on yuzu ile ayni)
X_LENS_FL = X_HQB + HQ_RING_X1              # 70.58
X_LENS_F = X_LENS_FL + LENS_L               # 104.58
X_HOOD1 = 93.0                              # siperlik kabugunun bittigi yer (onunde 14 mm tirtikli TPU halka)
X_SLV1 = 104.2                              # on lastigin gectigi bilezik
X_FRONT = 107.5
X_CHIN = 65.2                               # kovanin ceneesinin on ucu (altta)

# dis form: yari genislik a(x), ustel us n(x)
FORM_X = [-4.6, 4.0, 14.0, 22.0, 28.0, 33.0, 39.0, 46.0, 57.0, 64.0, 73.0, 85.0, 97.0]
FORM_A = [19.9, 19.95, 20.2, 21.3, 22.8, 23.7, 24.2, 24.4, 24.4, 24.1, 22.9, 21.6, 20.9]
FORM_N = [2.0, 2.0, 2.05, 2.3, 2.8, 3.3, 3.9, 4.4, 4.4, 4.0, 3.0, 2.3, 2.0]

R_TUN = 17.25                               # isik tuneli = mercek yuvasi
TRAY_Z = 18.6                               # ust kablo tepsisi tabani
TRAY_X0, TRAY_X1 = 26.4, X_P1               # tepsi (kovanda)
TRAY_HW = 9.0                               # 16 mm FFC + pay
FOLD_X0, FOLD_X1 = 28.5, 44.5               # FFC 45 derece katlama karesi
LID_X0, LID_X1, LID_HW = 24.4, 53.0, 10.6
NOTCH_X1 = 52.2                             # orta govdede kablo centigi (arkaya acik)
# boyun: kapagin ic kenarindan kopruye yukselen duvar; serit ve teller bunun icinde, mentese ekseninin yaninda yukari cikar.
# (y yerel; dunya = y + 32) Duvar mentese ekseniyle ayni yukseklikte biter: IPD donusunde yana hemen hic kaymaz.
NK_Y0, NK_Y1 = -7.6, -8.9                   # duvarin dis / ic yuzu
NK_YE = -12.1                               # uc duvarlarin bittigi yer
NK_X = (24.4, 27.6, 44.7, 45.65)            # arka uc blogu, gecit, on uc duvari
NK_Z, NK_ZM, NK_ZE = 35.0, 32.0, 30.6       # duvarin ust kenari: kapak eteginin icinde / uclarda etegin altinda / uc bloklar
# burun tarafi perdesi (kovanda): serit ile teller tupten kopruye cikarken goz ve burun tarafindan gorunmesin. Kablo onden yatirilir, delikten gecmez.
FIN_Y0, FIN_Y1 = -12.55, -13.8              # dis / ic yuz (yerel y)
FIN_X = (7.5, 45.4)                         # ustu koprunun altindan 0.9 mm asagida; arka ucu 45 derece yukselir, govdeye karisarak baslar (basamak yok)
CHIN_T = WALL
CHIN_SCREW = (61.0, 10.8)                   # x, |y| ; M3x6 havsa, alttan
STACK_L = 16.0                              # M2.5x16: tasiyici + ara boru + kamera karti -> orta govde (4 kose, tek vida takimi)
NECK_RI, NECK_RO = 18.6, 20.5               # siperlik boynu
SOCK_R, SOCK_X0 = 20.8, 64.4
BAYO_H, BAYO_W, BAYO_TW = 1.2, 13.0, 24.0   # tirnak yuksekligi, acisal genislik, cevirme

# ------------------------------------------------------------------ mentese yigini (x)
KN_X0, KN_X1, KN_R = 55.5, X_P2, 7.2        # tup gobegi
LUG_R = 7.6
LUG_AX0, LUG_AX1 = 46.0, KN_X0 - 1.2        # arka kulak (somun cebi arkadan); pul 1.0 + yuz basina 0.1
LUG_FX0, LUG_FX1 = KN_X1 + 1.2, KN_X1 + 6.1 # on kulak
BOLT_SEAT = LUG_FX1                         # M5x30 basi buraya oturur (on kapak gizler)
BOLT_L = 30.0

# ------------------------------------------------------------------ catal mafsallari (dunya x, z)
PL = (18.6, 38.5)                           # alt mafsal (kopru - catal): egim, iki yanda M4x12
PU = (-7.0, 63.0)                           # ust mafsal (catal - alin plakasi): kaldirma, M5x20
EYE_L, EYE_U = 7.5, 8.4                     # mafsal goz yaricaplari
LUGP_Y = (8.8, 16.3)                        # kopru kulagi |y| (kolla arasinda 1.0 pul + yuz basina 0.1)
ARM_Y = (17.5, 25.5)                        # catal kolu |y|
PYL_Y = (26.9, 32.9)                        # plaka pilonu |y| (arada DIN 9021 pul + yuz basina 0.1)
FORK_L = math.hypot(PU[0] - PL[0], PU[1] - PL[1])
FORK_E1 = ((PU[0] - PL[0]) / FORK_L, (PU[1] - PL[1]) / FORK_L)      # alttan uste
FORK_E2 = (FORK_E1[1], -FORK_E1[0])                                 # ust/on yuz yonu (+x, +z)
M4_CLR, M4_NUT_AF, M4_NUT_H = 4.6, 7.0, 3.2
M4_CONE_D, M4_CONE_T = 9.0, 1.3
M4_BTN_D, M4_BTN_H = 7.6, 2.2
ARM_REC_L = 5.0                             # alt mafsal vida cebi derinligi (kolun dis yuzunden)
ARM_HEX_U = 3.7                             # ust mafsal: kolun ic yuzunde M5 alti kose bas cebi
STACK_U = M5_WIDE_T + M5_CONE_T             # pilon ile topuz arasi: genis pul + konik yayli pul
# indirme dayamasi: catal gozunun arkasindaki kulakta YUKARI bakan M3 setskur, cekirdekteki rafin altina dayanir.
# Kuvvet hareket yonunde (yuzeye dik) gelir; kol ~11 mm; iki kolda da var. Konumlar ust mafsala gore, cekirdek cercevesinde (dx, dz).
STOP_A = math.radians(15.0)                 # vidanin egimi (alyan alttan, onden girer)
STOP_U = (-math.sin(STOP_A), math.cos(STOP_A))
STOP_Q = (-12.0, 3.3)                       # rafin alt yuzunde degme noktasi
STOP_GAP = 1.6                              # raf - kulak arasi (vida ucu buradan cikar): 0 = -7.5 derece, 4 mm = +11 derece
KNOB_Y0 = PYL_Y[1] + STACK_U                # topuzun ic yuzu
KNOB_R, KNOB_H = 12.5, 10.5
KNOB_PKT = 4.4                              # somun cebi: DIN 934 (4.7) 0.3, fiberli DIN 985 (5.0) 0.6 mm disarida kalir -> kuvvet somundan pula gecer

# ------------------------------------------------------------------ evrensel cekirdek (alin / kask)
# Kafa yuzeyinden d uzaklikla tanimli sig bir "tabak": dis yuz temiz metal, kablo tabagin ICINDEN gecer, arkasini TPU ped kapatir.
CO_D, CO_T = 10.8, 2.8                      # dis yuz (kafadan), kabuk kalinligi -> ic yuz 8.0 (2.2'den kalinlastirildi: katmanlara dik cekme %38 azalir)
CO_YK = 1.6                                 # kablo centiginin cevresindeki kabarik yaka (dis yuzde)
CO_RIM, CO_WR = 3.6, 2.0                    # cerceve kenari (kafadan), cerceve eti
CO_HW, CO_ZB, CO_ZT = 45.5, 31.4, 74.0      # yari genislik, alt (duz: tabla), ust
CO_RT, CO_RB = 14.0, 7.0                    # ust / alt kose: altta bantla ayni hizada akar, T uc duz yaslanir
CO_TAP = 0.042                              # yan kenarlarin egimi: kenar bandin yonune tam dik dursun
CO_NW, CO_NZ = 9.7, 58.4                    # ust centik: yari genislik, taban (kablo buradan icerir)
SO_HW = 10.7                                # yuva (soket) yari genisligi: sol, sag, ust, alt ayni
TE_HW, TE_L, TE_T0, TE_T1 = 14.2, 3.6, 1.0, 5.0         # T uc: yari genislik, boy, kalinlik (serit cercevesi e)
TE_K, TE_E0 = 0.46, 2.9                     # T'nin kaymasi: uc yuzleri takma yonune (x) paralel; dort yuvaya da ayni T girer
NE_HW, NE_L = 10.4, 6.5                     # boyun: govdenin cekirdek disinda basladigi yer
BND_W, BND_T = 15.0, 5.0                    # kablo bandi yari genislik, kalinlik
BND_EAR = (88.0, 138.0, 2.8)                # kulak payi: bandin alt kenari bu aralikta (s) 2.8 mm yukari cekilir
BND_SK, BND_CV = 1.2, 0.9                   # dis yuz eti, ic kapak kalinligi
BND_GW = 8.7                                # kablo olugu yari genisligi
BND_E0 = 2.65                               # yuvada bandin ic yuzu kafadan (d)
PAD_D = 0.4                                 # ped ile kafa arasi (cizimde)
GUIDE_Z0 = 49.0                             # seridin cekirdekte katlandigi yukseklik
GUIDE_A0 = 2.62                             # seridin cekirdekten cikis acisi (derece, yukari): bant module tam pimlerin hizasinda (Y = -20) varsin

# ------------------------------------------------------------------ kopru
BR_X0, BR_X1 = 12.0, 82.0                   # govde uclari (yuz maskesi haric)
BR_ZC = 35.6                                # kesitin en genis yeri
BR_X = [12.0, 18.0, 24.0, 29.0, 38.0, 47.0, 58.0, 70.0, 78.0, 82.0]
BR_W = [15.6, 18.0, 23.6, 25.9, 26.4, 26.6, 26.8, 26.7, 26.1, 25.2]    # yari genislik (catal gozunun yeri form() icinde oyulur: kollar govdenin devami)
BR_T = [43.4, 45.4, 46.4, 47.0, 48.0, 49.4, 50.5, 51.0, 50.8, 50.2]    # ust
BR_B = [32.5, 30.6, 28.8, 27.6, 26.4, 25.4, 25.2, 25.2, 25.2, 25.4]    # alt (x > 45'te BR_FLAT keser)
BR_FLAT = 25.95                             # alt duzluk = mentese kulaklarinin alti
CAB_X0, CAB_X1 = 28.2, 44.8                 # serit gecidi
CAB_Z0, CAB_Z1 = 31.0, 32.6                 # kablo yataginin tabani / kapagin yan duvarinin alt kenari
LIP_Y = 19.4                                # govde bu gecitte |y| < 19.4'te biter; disinda tupun boynu durur
CAPSPLIT_Z = 41.7                           # kapak / govde birlesimi (mentese kulaklarinin ustu)
CROWN_X, CROWN_PAN_Z, CROWN_PAN_T = 52.6, 43.3, 3.3      # tac ekseni, cukur tabani, kodlayici oturma yuzune kadar kalinlik
CROWN_R, CROWN_Z0, CROWN_TOP = 11.6, 45.0, 56.4          # tac: alt kenar, ust kenar (15 mm milli EC11'e gore); altinda 1.7 mm bosluk: basma stroku
CROWN_H = CROWN_TOP - CROWN_Z0
ENC_FLOOR = 29.3                                         # kodlayicinin altindaki bosluk tabani
ENC_W, ENC_L, ENC_H, ENC_PIN = 12.4, 13.4, 6.8, 3.6      # EC11 govdesi (y, x, z) + bacak [TEYIT]
ENC_BUSH_D, ENC_SHAFT_D, ENC_SHAFT_FLAT, ENC_SHAFT_L = 7.0, 6.0, 4.5, 15.0
IR_Z = 38.7
IR_OPT_D, IR_OPT_H, IR_STAR_T = 20.0, 12.0, 3.0
IR_RET_R = 8.1                              # IR takozu yaricapi (mentese yuvasina 1.2 mm et kalsin)
IR_BORE_X = 66.8                            # tam IR yuvasinin arka ucu
IR_X1 = 81.9                                # TIR lens on yuzu
CAP_X0 = 16.2                               # kapak dilinin arka ucu (kablo arkasindan yukari cikar)
PIN_X, PIN_Z = 20.0, 43.0                    # kapagin arka pimleri
CAPSCREW = (15.0, 43.6)                     # kapak vidalari |y|, z ; onden, yuz maskesinin arkasinda

HEAD_DX = 27.0 - EYE_RELIEF                 # v4 kafa cercevesine gore kafanin one gelisi

# ------------------------------------------------------------------ arka modul (yerel: X sag (arkadan bakista), Y yukari, Z disari)
RM_PHI = math.radians(15.0)                 # iki bolmenin acisi (V)
RM_C, RM_S = math.cos(RM_PHI), math.sin(RM_PHI)
RM_W, RM_H, RM_RC = 69.0, 58.0, 14.0        # yari genislik, yari yukseklik, kose
RM_RX = 115.0                               # dis yuz kavisi (yatay)
RM_HC, RM_UP = 23.0, 1.6                    # orta yukseklik (boost kartinin ustunde 0.9 mm pay); Pi panelinin kabarikligi
RM_WALL = 1.35
RM_FL = 1.35                                # taban kalinligi (vida ve ilmek yerleri kalin)
RM_PAD = 1.4                                # vida cevresinde tabanin kalinlasmasi
RM_TILT, RM_ZC = 7.0, 41.5
RM_YREF = -10.7                             # modulun kafaya oturma hesabindaki kusak
RM_YC = -20.0                               # kablo bandi ve sag kayis ekseni (Y): serit Pi'nin Ethernet ustunde katlanir
PI_U0, PI_VT, PI_SO = -1.0, 44.1, 3.2       # Pi: GPIO kenari, ust kenar, ayak yuksekligi (45.5'ten indirildi: disari tasan microSD ile kabuk vida ayagi arasi 0.2 -> 1.6)
PI_DV = PI_VT - 45.5
CELL_U, CELL_V, CELL_W = (1.2, 63.2), (-51.0, 53.0), 13.0    # hucre bolmesi: 60x100x11 + sunger payi
DECK_T = 1.0

PLA_RHO = 1.24e-3
TPU_RHO = 1.21e-3
