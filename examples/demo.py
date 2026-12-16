"""Builds the before/after pictures shown in the README.

    python examples/demo.py

It uses a synthetic picture with artifacts added on purpose, so the result
can be measured against the clean original. Real examples are very welcome:
see CONTRIBUTING.md.
"""

from pathlib import Path

import cv2
import numpy as np

from deripple import analyze, clean
from deripple.synthetic import add_artifacts, psnr, scene

HERE = Path(__file__).parent / "output"


def zoom(img: np.ndarray, y: int, x: int, size: int = 96, scale: int = 4) -> np.ndarray:
    crop = img[y : y + size, x : x + size]
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def to_bgr8(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    HERE.mkdir(exist_ok=True)
    original = scene(640, 640, seed=7)
    dirty = add_artifacts(original, amount=3.0)
    fixed = clean(dirty)

    print(f"PSNR con artefactos: {psnr(dirty, original):.1f} dB")
    print(f"PSNR limpio:         {psnr(fixed, original):.1f} dB")
    for p in analyze(dirty).peaks[:6]:
        print(f"  patron de {p.period:.2f} px a {p.angle:.0f} grados")

    y, x = 300, 120
    row = np.hstack(
        [
            label(to_bgr8(zoom(dirty, y, x)), "antes"),
            np.full((384, 8, 3), 255, np.uint8),
            label(to_bgr8(zoom(fixed, y, x)), "despues"),
        ]
    )
    cv2.imwrite(str(HERE / "antes_despues.png"), row)
    cv2.imwrite(str(HERE / "antes.png"), to_bgr8(dirty))
    cv2.imwrite(str(HERE / "despues.png"), to_bgr8(fixed))
    print(f"Listo: {HERE}")


if __name__ == "__main__":
    main()
