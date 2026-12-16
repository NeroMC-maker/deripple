"""Command line: ``deripple clean`` and ``deripple analyze``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .imageio import SUPPORTED, load, save
from .periodic import PeriodicParams, analyze
from .pipeline import PRESETS, Settings, clean


def _inputs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in SUPPORTED)
        elif p.is_file():
            files.append(p)
        else:
            print(f"No existe: {p}", file=sys.stderr)
    return files


def _box(text: str) -> tuple[int, int, int, int]:
    try:
        x, y, w, h = (int(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("usa X,Y,ANCHO,ALTO en pixeles") from None
    return x, y, w, h


def _settings(args: argparse.Namespace) -> Settings:
    preset = dict(PRESETS[args.preset])
    for key in ("threshold", "strength", "passes", "demottle", "deworm", "flatten", "denoise", "sharpen"):
        if getattr(args, key) is not None:
            preset[key] = getattr(args, key)
    if args.restore and not args.reference:
        raise SystemExit("--restore necesita --reference con la primera version de la imagen")
    reference = None
    if args.reference:
        reference = load(args.reference).rgb
        if reference.ndim == 2:
            reference = np.stack([reference] * 3, axis=-1)
    return Settings(
        periodic=PeriodicParams(
            threshold=preset["threshold"],
            strength=preset["strength"],
            max_period=args.max_period,
        ),
        passes=preset["passes"],
        demottle=preset["demottle"],
        deworm=preset["deworm"],
        grain=args.grain,
        flatten=preset["flatten"],
        denoise=preset["denoise"],
        sharpen=preset["sharpen"],
        reference=reference,
        color_strength=args.color_strength,
        color_mode=args.color_mode,
        restore=args.restore,
        keep=args.keep,
    )


def _out_path(src: Path, args: argparse.Namespace, many: bool) -> Path:
    if args.output and not many and Path(args.output).suffix:
        return Path(args.output)
    folder = Path(args.output) if args.output else src.parent
    return folder / f"{src.stem}{args.suffix}{src.suffix}"


def cmd_clean(args: argparse.Namespace) -> int:
    files = _inputs(args.images)
    if not files:
        return 1
    settings = _settings(args)
    for f in files:
        loaded = load(f)
        out = clean(loaded.rgb, settings)
        dest = _out_path(f, args, many=len(files) > 1)
        save(dest, out, loaded, quality=args.quality)
        diff = float(np.abs(out - loaded.rgb).mean() * 255.0)
        print(f"{f} -> {dest}  (cambio medio {diff:.2f}/255)")
    return 0


def _spectrum_png(det, path: Path) -> None:
    ex = det.excess
    view = np.clip((ex + 1.0) / 6.0, 0.0, 1.0)
    view = cv2.cvtColor((view * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    m, n = ex.shape
    for p in det.peaks:
        for sy, sx in ((1, 1), (-1, -1)):
            cy = int(round(m // 2 + sy * p.fy * m))
            cx = int(round(n // 2 + sx * p.fx * n))
            cv2.circle(view, (cx, cy), max(6, min(m, n) // 120), (0, 0, 255), 2)
    cv2.imwrite(str(path), view)


def cmd_analyze(args: argparse.Namespace) -> int:
    files = _inputs(args.images)
    if not files:
        return 1
    params = PeriodicParams(threshold=args.threshold, max_period=args.max_period)
    for f in files:
        det = analyze(load(f).rgb, params)
        print(f"\n{f}: {len(det.peaks)} patron(es) periodico(s) detectado(s)")
        for p in det.peaks[: args.top]:
            print(
                f"  periodo {p.period:6.2f} px   angulo {p.angle:5.1f} grados   "
                f"intensidad {p.excess:4.1f}"
            )
        if args.spectrum:
            dest = Path(args.spectrum)
            if len(files) > 1 or dest.is_dir():
                dest = dest / f"{f.stem}_espectro.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            _spectrum_png(det, dest)
            print(f"  espectro guardado en {dest}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="deripple",
        description="Quita cuadriculas, ondulaciones y moire de imagenes generadas o "
        "editadas muchas veces con IA.",
    )
    ap.add_argument("--version", action="version", version=f"deripple {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("clean", help="limpiar una o varias imagenes (o carpetas)")
    c.add_argument("images", nargs="+")
    c.add_argument("-o", "--output", help="archivo o carpeta de salida")
    c.add_argument("--suffix", default="_deripple", help="sufijo del archivo limpio")
    c.add_argument("-p", "--preset", choices=PRESETS, default="normal")
    c.add_argument("--threshold", type=float, help="sensibilidad: mas bajo = detecta mas")
    c.add_argument("--strength", type=float, help="cuanto bajar cada pico (1 = al fondo)")
    c.add_argument("--passes", type=int, help="veces que se repite el filtro periodico")
    c.add_argument("--max-period", type=float, default=40.0, help="periodo maximo en px")
    c.add_argument(
        "--demottle",
        type=float,
        help="quita la textura moteada/granulosa que no se repite, 3 (suave) a 7 (fuerte)",
    )
    c.add_argument(
        "--deworm",
        type=float,
        help="fotos: cambia las lineas tipo gusano de la piel por grano normal, 0.7 (suave) a 1.5 (fuerte)",
    )
    c.add_argument(
        "--grain",
        type=float,
        default=1.0,
        help="grano que deja --deworm: 1 = igual que la textura quitada, 0 = piel lisa",
    )
    c.add_argument(
        "--flatten",
        type=float,
        help="alternativa anterior a --demottle (filtro guiado), 0 a 10",
    )
    c.add_argument("--denoise", type=float, help="reduccion de ruido, 0 a 10")
    c.add_argument("--sharpen", type=float, help="enfoque final, 0 a 1")
    c.add_argument("--reference", help="imagen original para corregir el tono de color")
    c.add_argument(
        "--restore",
        action="store_true",
        help="con --reference: recupera el detalle real de esa version donde la escena no cambio",
    )
    c.add_argument(
        "--keep",
        type=_box,
        action="append",
        metavar="X,Y,ANCHO,ALTO",
        help="zona que --restore no debe tocar; se puede repetir",
    )
    c.add_argument("--color-strength", type=float, default=1.0)
    c.add_argument(
        "--color-mode",
        choices=("auto", "scene", "global"),
        default="auto",
        help="scene: corrige solo lo que no cambio entre versiones; global: iguala toda la imagen",
    )
    c.add_argument("--quality", type=int, default=95, help="calidad JPEG/WebP")
    c.set_defaults(func=cmd_clean)

    a = sub.add_parser("analyze", help="mostrar los patrones periodicos que hay")
    a.add_argument("images", nargs="+")
    a.add_argument("--spectrum", help="guardar el espectro con los picos marcados")
    a.add_argument("--threshold", type=float, default=2.0)
    a.add_argument("--max-period", type=float, default=40.0)
    a.add_argument("--top", type=int, default=12)
    a.set_defaults(func=cmd_analyze)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
