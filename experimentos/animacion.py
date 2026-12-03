"""Animación lado a lado: secuencial vs. paralelo.

Uso:  python -m experimentos.animacion --procesos 4
Genera: resultados/brote_comparacion.gif y .mp4
"""
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from PIL import Image

from comun import io_util
from paralelo.sir_paralelo import cortes, simular as simular_par
from secuencial.sir_secuencial import simular as simular_seq

COLORES = ["#e8eef3", "#e4572e", "#2e86ab", "#111111"]   # S, I, R, D
NOMBRES = ["Susceptible", "Infectado", "Recuperado", "Fallecido"]


def buscar_ffmpeg():
    ruta = shutil.which("ffmpeg")
    if ruta:
        return ruta
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def main():
    a = io_util.parser_base("Animación comparativa")
    a.add_argument("--procesos", "-n", type=int, default=4)
    a.add_argument("--fps", type=int, default=12)
    a.set_defaults(cuadros_cada=3)
    args = a.parse_args()
    if args.cuadros_cada < 1:
        a.error("--cuadros-cada debe ser >= 1")
    p = io_util.parametros_de(args)

    print("Ejecutando secuencial y paralelo...")
    seq = simular_seq(p, args.cuadros_cada)
    par = simular_par(p, args.procesos, args.cuadros_cada)
    nf, nc = par["bloques"]
    total_distintas = int((seq["final"] != par["final"]).sum())
    dias = seq["dias_cuadros"]

    cmap = ListedColormap(COLORES)
    fig = plt.figure(figsize=(10, 7.6), dpi=100)
    rejilla = fig.add_gridspec(2, 2, height_ratios=[3.1, 1], hspace=0.28, wspace=0.05,
                               left=0.085, right=0.975, top=0.88, bottom=0.07)
    ax_s, ax_p = fig.add_subplot(rejilla[0, 0]), fig.add_subplot(rejilla[0, 1])
    ax_c = fig.add_subplot(rejilla[1, :])
    ext = [0, p.ancho, p.alto, 0]
    im_s = ax_s.imshow(seq["cuadros"][0], cmap=cmap, vmin=-0.5, vmax=3.5, extent=ext)
    im_p = ax_p.imshow(par["cuadros"][0], cmap=cmap, vmin=-0.5, vmax=3.5, extent=ext)
    ax_s.set_title("Secuencial (1 proceso)")
    ax_p.set_title(f"Paralelo ({args.procesos} procesos, bloques {nf}×{nc})")
    for y in cortes(p.alto, nf)[1:-1]:
        ax_p.axhline(y, color="black", lw=0.8, ls="--")
    for x in cortes(p.ancho, nc)[1:-1]:
        ax_p.axvline(x, color="black", lw=0.8, ls="--")
    for ax in (ax_s, ax_p):
        ax.set_xticks([])
        ax.set_yticks([])
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORES, NOMBRES)],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.955), frameon=False)
    titulo = fig.suptitle("", y=0.99, fontsize=12)

    ax_c.set(xlim=(0, p.dias), ylim=(0, max(1, seq["stats"][:, 1].max()) * 1.15),
             xlabel="día", ylabel="infectados")
    ax_c.grid(alpha=0.3)
    linea_s, = ax_c.plot([], [], color="#e4572e", lw=3.5, alpha=0.5, label="secuencial")
    linea_p, = ax_c.plot([], [], color="black", lw=1.2, ls="--", label="paralelo")
    ax_c.legend(loc="upper left")

    imagenes = []
    for i, dia in enumerate(dias):
        im_s.set_data(seq["cuadros"][i])
        im_p.set_data(par["cuadros"][i])
        linea_s.set_data(np.arange(dia + 1), seq["stats"][:dia + 1, 1])
        linea_p.set_data(np.arange(dia + 1), par["stats"][:dia + 1, 1])
        distintas = int((seq["cuadros"][i] != par["cuadros"][i]).sum())
        titulo.set_text(f"Día {dia:3d}  —  celdas distintas en el cuadro: {distintas}")
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        imagenes.append(Image.fromarray(rgb.copy()))
    plt.close(fig)

    io_util.RESULTADOS.mkdir(exist_ok=True)
    base = io_util.RESULTADOS / "brote_comparacion"
    paleta = imagenes[len(imagenes) // 2].quantize(colors=128)
    gif = [im.quantize(palette=paleta, dither=Image.Dither.NONE) for im in imagenes]
    gif[0].save(f"{base}.gif", save_all=True, append_images=gif[1:],
                duration=int(1000 / args.fps), loop=0, optimize=True)
    print(f"Guardado {base}.gif ({len(gif)} cuadros)")

    ffmpeg = buscar_ffmpeg()
    if ffmpeg:
        ancho, alto = imagenes[0].size
        proc = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{ancho}x{alto}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", f"{base}.mp4"], stdin=subprocess.PIPE)
        for im in imagenes:
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg falló al crear el mp4")
        print(f"Guardado {base}.mp4")
    else:
        print("No se encontró ffmpeg: solo se generó el GIF (pip install imageio-ffmpeg)")
    print(f"Celdas distintas al final (grilla completa): {total_distintas}")


if __name__ == "__main__":
    main()
