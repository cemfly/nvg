# Head-mounted digital night vision

[Türkçe](README.tr.md)

A Raspberry Pi, a camera with an F1.2 lens, and a small round display in front of the eye. There is no image intensifier tube. In the dark a single frame is mostly noise, so the software lines the frames up as the head moves and adds them together until there is something to see. The code, the 3D-printed body and the measurements are all here.

<p align="center">
  <img src="docs/gorsel/kafada_on.jpg" width="43%" alt="v4.1 on a head, from the front">
  <img src="docs/gorsel/on_unite.jpg" width="53%" alt="v4.1 front unit">
</p>

## Where it stands

| | |
|---|---|
| **Works** | On the bench: Pi 4, HQ camera, 6 mm F1.2 lens, 1.28" display. Version 0.5 runs at 15 fps in a dark room |
| **Measured on a PC** | Version 0.6, on raw recordings from the same camera. It hasn't run on the Pi yet |
| **Designed** | The v4.1 body: two tubes, head strap, helmet mount. Not printed yet |
| **Not tried** | Wearing it, going outdoors, 50 cm cables |

## The picture

![One frame, version 0.5 and version 0.6](docs/gorsel/picture_en.jpg)

The scenes and the noise are real raw recordings. The head motion and the walking person are simulated, so both versions see exactly the same frames. How this was measured, and where it is still weak: [image quality notes](docs/inceleme/2026-12-22-goruntu-kalitesi.md) (in Turkish).

A frame with nothing simulated, from the display of the Pi 4 running 0.5 (240×240):

<img src="docs/inceleme/v05_hafiza_pi.jpg" width="240" alt="A frame from the Pi 4 display">

How a frame gets to the display:

```mermaid
flowchart LR
    A["Camera<br/>12-bit raw"] --> B["6×6 binning<br/>240×240"] --> C["Tracker"] --> D["Memory"] --> E["Small network<br/>optional"] --> F["Tone"] --> G["Display"]
```

- **Tracker** measures how far the head has turned, in most scenes to better than a pixel, and lines the new frame up with the old ones. Still things keep building up even while the head turns.
- **Memory** lets go of the past wherever something moves, so a walking person is not erased and doesn't leave a trail. Erasing people is the easiest way to make a picture look clean, which is why the tests score the walking person separately.
- **Tone** fits a bright lamp and a dark corner on the same display.
- Every stage has a fallback, to keep the picture from freezing: if the network stalls the core runs without it, and if the core fails the classic modes take over.

## The body

| | | |
|---|---|---|
| ![](docs/gorsel/kafada_yan.jpg) | ![](docs/gorsel/kafada_arka.jpg) | ![](docs/gorsel/goz_tarafi.jpg) |
| From the side | The board and the battery sit at the back and balance the front | Eye side |
| ![](docs/gorsel/tup_ici.jpg) | ![](docs/gorsel/tup_patlak.jpg) | ![](docs/gorsel/arka_ici.jpg) |
| Inside a tube: lens, camera, display, eyepiece | The same tube, taken apart | Rear module: Pi 5 on the left, battery and power boards on the right |

- Two mirrored tubes, 58–70 mm between the eyes. The first build starts with one.
- The same forehead plate takes the head strap or the helmet hooks, with no holes in the helmet.
- No cable is threaded through a hole. They lie in channels and a cover closes over them.
- Three print projects for the Bambu Lab A1 are in `3d/v41/bambu`.
- By calculation it weighs about 940 g with two tubes and 770 g with one. That is not light.

## Hardware

| | On the bench | v4.1 |
|---|---|---|
| Board | Raspberry Pi 4B | Raspberry Pi 5 |
| Camera | HQ (IMX477), 6 mm F1.2 CS lens | the same, one per eye |
| Display | Waveshare 1.28" 240×240, SPI | the same, one per eye |
| Eyepiece | 34 mm | 34 mm |
| Power | 5 V adapter | 10 Ah LiPo in the rear module |
| Controls | none | rotary crown: brightness, battery, IR, power off |

One eye of v4.1 with every part bought new comes to roughly 25,600–39,400 TL (Türkiye, December 2026). Parts and wiring: [3d/v41/docs/v41_MALZEME_VE_KABLO.md](3d/v41/docs/v41_MALZEME_VE_KABLO.md).

## Running it

The tests don't need a camera or a display:

```sh
pip install numpy pillow onnxruntime pytest
python -m pytest tests -q
```

Code comments and the detailed documents are in Turkish: setting up a Pi ([docs/PI.md](docs/PI.md)), measuring on it ([docs/OLCUM.md](docs/OLCUM.md)), the v4.1 controls and second eye ([docs/V41_YAZILIM.md](docs/V41_YAZILIM.md)).

| Folder | |
|---|---|
| `nvg/` | the program that runs on the Pi, started by `nvg_v03.py` |
| `ai/` | training the network and scoring the picture |
| `tools/` | sending to the Pi, measuring, display cable test, comparing versions |
| `3d/v41/` | the body: the code that draws it, STLs, print projects, assembly guide |
| `docs/` | status, measurements, design notes |

## Next

1. Run 0.6 on the Pi 4 and measure it.
2. Try the camera and the display on 50 cm cables.
3. Print the test pieces, then wear it outdoors at night.

## Before you build one

- This is an experiment. Don't wear it while driving, riding or climbing: the picture lags, and it goes dark when the battery runs out.
- It is a viewing device only and is not meant to be attached to a weapon.
- The IR lamp does nothing until the IR filter inside the camera is removed, and that can't be undone.

The first body (v1, not in this repository) was adapted from aRych's [Modular Digital Night Vision](https://www.thingiverse.com/thing:5221673) (CC BY).
