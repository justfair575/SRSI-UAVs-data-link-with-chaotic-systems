#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
avaliacao.py - Bateria de testes para uav_crypto.py (Parte 2 do projeto)

  python avaliacao.py all   --images ./imagens --size 512 --out resultados
  python avaliacao.py bench --size 256 512 1024 --reps 10 --out resultados      (correr em cada máquina)
  python avaliacao.py nist  --n 100 --out resultados                           (ficheiro p/ NIST STS)

Se --images não existir, usa uma imagem sintética (apenas para testar o script;
para o relatório use imagens reais: USC-SIPI, MAR20, VisDrone, ...).
Os números são guardados em JSON e as imagens/figuras (original, cifrada, decifrada, chave errada,
histogramas, ataques) em <out>/figuras.
"""
import argparse, glob, json, math, os, platform, sys, time
import numpy as np
from PIL import Image
import uav_crypto as u

RNG = np.random.default_rng(12345)
PAR = np.array([bin(i).count("1") & 1 for i in range(256)], dtype=np.int8)


# ------------------------------------------------------------------ métricas
def entropy(a):
    p = np.bincount(a.ravel(), minlength=256) / a.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def chi2(a):                       # limiar a 5 %: 293.2478 (255 g.l.)
    o = np.bincount(a.ravel(), minlength=256).astype(float)
    return float(((o - a.size / 256) ** 2 / (a.size / 256)).sum())


def corr(a, n=10000):
    """Correlação de pixéis adjacentes (H, V, D), 10 000 pares por direção e canal."""
    a = a if a.ndim == 3 else a[..., None]
    out = {}
    for name, (di, dj) in {"H": (0, 1), "V": (1, 0), "D": (1, 1)}.items():
        vals = []
        for ch in range(a.shape[2]):
            i = RNG.integers(0, a.shape[0] - di, n); j = RNG.integers(0, a.shape[1] - dj, n)
            vals.append(np.corrcoef(a[i, j, ch].astype(float), a[i + di, j + dj, ch].astype(float))[0, 1])
        out[name] = float(np.nanmean(vals))
    return out


def npcr_uaci(c1, c2):
    return (float((c1 != c2).mean() * 100),
            float(np.abs(c1.astype(int) - c2.astype(int)).mean() / 255 * 100))


def mse_psnr(a, b):
    mse = float(((a.astype(float) - b.astype(float)) ** 2).mean())
    return mse, (float("inf") if mse == 0 else float(10 * math.log10(255 ** 2 / mse)))


def avg(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}


# ------------------------------------------------------------------ dados
def load_set(folder, size, gray, crop=True, upscale=True):
    """Lê as imagens da pasta. crop: recorte central quadrado (evita deformar a proporção);
    upscale=False: imagens menores que --size mantêm a resolução original (sem interpolação)."""
    imgs = []
    files = sorted(sum([glob.glob(os.path.join(folder or "", e)) for e in
                        ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")], []))
    for f in files:
        im = Image.open(f).convert("L" if gray else "RGB")
        if crop:
            w, h = im.size; m = min(w, h); l, t = (w - m) // 2, (h - m) // 2
            im = im.crop((l, t, l + m, t + m))
        target = size if (upscale or im.size[0] >= size) else im.size[0]
        if im.size != (target, target):
            im = im.resize((target, target), Image.LANCZOS)
        imgs.append((os.path.basename(f), np.array(im, dtype=np.uint8)))
    if not imgs:
        print("AVISO: sem imagens em --images; a usar imagem sintética (só para teste).")
        yy, xx = np.mgrid[0:size, 0:size]
        g = ((np.sin(xx / 40) + np.cos(yy / 55)) * 60 + 128 + RNG.normal(0, 3, (size, size))).clip(0, 255)
        g = g.astype(np.uint8)
        imgs = [("sintetica", g if gray else np.stack([g, g[::-1], g[:, ::-1]], -1))]
    return imgs


# ------------------------------------------------------------------ testes
def t_stats(imgs, ks, reps=20):
    """Métricas do criptograma. Além de 1 criptograma por imagem, repete com `reps` nonces distintos
    para estimar a taxa de aprovação do chi2 (esperado ~95 % para dados verdadeiramente aleatórios)."""
    res = {}
    for name, img in imgs:
        c, h = u.encrypt_array(img, ks, os.urandom(16))
        m, p = mse_psnr(img, c)
        reps_c = [chi2(u.encrypt_array(img, ks, os.urandom(16))[0]) for _ in range(reps)]
        res[name] = dict(entropia_plain=entropy(img), entropia_cifra=entropy(c), chi2_cifra=chi2(c),
                         chi2_ok=chi2(c) < 293.2478, corr_plain=corr(img), corr_cifra=corr(c),
                         mse_plain_cifra=m, psnr_plain_cifra=p,
                         chi2_reps=dict(n=reps, media=float(np.mean(reps_c)),
                                        taxa_aprovacao_pct=float(np.mean(np.array(reps_c) < 293.2478) * 100)))
    return res


def t_roundtrip(imgs, ks):
    out = {}
    for name, img in imgs:
        pkt = u.build_packet(img, ks, 1, 1)
        rec, _ = u.open_packet(pkt, ks)
        out[name] = dict(identica=bool(np.array_equal(rec, img)), mse=mse_psnr(img, rec)[0])
    return out


def t_plaintext_sens(imgs, ks, trials):
    """Diferencial: altera 1 pixel (LSB). Modo A = protocolo real (H muda => S muda);
    Modo B = keystream fixa (mesmo S) - mostra o efeito isolado da cifra pixel-a-pixel."""
    res = {}
    for name, img in imgs:
        A, B = [], []
        nonce = os.urandom(16)
        for _ in range(trials):
            img2 = img.copy().reshape(-1)
            k = RNG.integers(0, img2.size); img2[k] ^= 1
            img2 = img2.reshape(img.shape)
            c1, _ = u.encrypt_array(img, ks, nonce); c2, _ = u.encrypt_array(img2, ks, nonce)
            A.append(dict(zip(("NPCR", "UACI"), npcr_uaci(c1, c2))))
            if len(B) < max(1, trials // 5):      # modo B: reutiliza material criptográfico
                h = __import__("hashlib").sha512(img.tobytes()).digest()
                seed = u.derive_enc_seed(ks, h, nonce)
                sb, _, pi, kd = u.crypto_material(seed, img.size)
                f1, f2 = img.reshape(-1), img2.reshape(-1)
                B.append(dict(zip(("NPCR", "UACI"), npcr_uaci(sb[f1[pi]] ^ kd, sb[f2[pi]] ^ kd))))
        res[name] = dict(modo_A_protocolo=avg(A), modo_B_keystream_fixa=avg(B))
    return res


def t_nonce_sens(imgs, ks, trials):
    res = {}
    for name, img in imgs:
        v = []
        for _ in range(trials):
            c1, _ = u.encrypt_array(img, ks, os.urandom(16)); c2, _ = u.encrypt_array(img, ks, os.urandom(16))
            v.append(dict(zip(("NPCR", "UACI"), npcr_uaci(c1, c2))))
        res[name] = avg(v)
    return res


def t_key_sens(imgs, ks, trials):
    res = {}
    for name, img in imgs:
        enc, dec = [], []
        for _ in range(trials):
            nonce = os.urandom(16)
            c, h = u.encrypt_array(img, ks, nonce)
            kb = bytearray(ks); kb[RNG.integers(0, len(kb))] ^= 1 << int(RNG.integers(0, 8)); kb = bytes(kb)
            c2, _ = u.encrypt_array(img, kb, nonce)
            enc.append(dict(zip(("NPCR", "UACI"), npcr_uaci(c, c2))))
            wrong = u.decrypt_array(c, kb, nonce, h)                    # sem HMAC (só para análise)
            dec.append(dict(psnr=mse_psnr(img, wrong)[1], entropia=entropy(wrong),
                            pixeis_corretos_pct=float((wrong == img).mean() * 100)))
        res[name] = dict(cifras_com_chave_1bit_diferente=avg(enc), decifra_com_chave_errada=avg(dec))
    return res


def t_special(size, gray, ks):
    chans = () if gray else (3,)
    cases = {"preta": np.zeros((size, size) + chans, np.uint8),
             "branca": np.full((size, size) + chans, 255, np.uint8),
             "cinza128": np.full((size, size) + chans, 128, np.uint8)}
    chk = (np.indices((size, size)).sum(0) % 2 * 255).astype(np.uint8)
    cases["xadrez"] = chk if gray else np.stack([chk] * 3, -1)
    out = {}
    for n, img in cases.items():
        c, _ = u.encrypt_array(img, ks, os.urandom(16))
        out[n] = dict(entropia=entropy(c), chi2=chi2(c), corr=corr(c), mse=mse_psnr(img, c)[0],
                      psnr=mse_psnr(img, c)[1])
    return out


def _decrypt_attacked(img, ks, tamper):
    nonce = os.urandom(16)
    c, h = u.encrypt_array(img, ks, nonce)
    return u.decrypt_array(tamper(c.copy()), ks, nonce, h)


def t_noise_occlusion(imgs, ks):
    """Ataques ao criptograma (ignorando o HMAC, que rejeitaria o pacote inteiro)."""
    res = {}
    for name, img in imgs[:3]:
        r = {}
        for d in (0.01, 0.05, 0.1, 0.2):
            def sp(c, d=d):
                m = RNG.random(c.shape) < d; c[m] = RNG.choice([0, 255], m.sum()); return c
            rec = _decrypt_attacked(img, ks, sp)
            r[f"sal_pimenta_{d}"] = dict(psnr=mse_psnr(img, rec)[1], pixeis_corretos_pct=float((rec == img).mean() * 100))
        for s in (5, 15, 30):
            def ga(c, s=s):
                return np.clip(c + RNG.normal(0, s, c.shape), 0, 255).round().astype(np.uint8)
            rec = _decrypt_attacked(img, ks, ga)
            r[f"gauss_sigma_{s}"] = dict(psnr=mse_psnr(img, rec)[1], pixeis_corretos_pct=float((rec == img).mean() * 100))
        for p in (6.25, 12.5, 25, 50):
            def oc(c, p=p):
                side = int(round(math.sqrt(p / 100) * c.shape[0])); a = (c.shape[0] - side) // 2
                c[a:a + side, a:a + side] = 0; return c
            rec = _decrypt_attacked(img, ks, oc)
            r[f"oclusao_{p}%"] = dict(psnr=mse_psnr(img, rec)[1], pixeis_corretos_pct=float((rec == img).mean() * 100))
        res[name] = r
    return res


def t_tamper(img, ks, n):
    """HMAC: inverte 1 bit aleatório do pacote; todos devem ser rejeitados."""
    pkt = u.build_packet(img, ks, 1, 10)
    rej = 0
    for _ in range(n):
        bad = bytearray(pkt); bad[RNG.integers(0, len(bad))] ^= 1 << int(RNG.integers(0, 8))
        try:
            u.open_packet(bytes(bad), ks)
        except u.PacketError:
            rej += 1
    replay = False
    try:
        u.open_packet(pkt, ks, min_seq=11)
    except u.PacketError:
        replay = True
    return dict(tentativas=n, rejeitados=rej, replay_rejeitado=replay)


# ------------------------------------------------------------------ S-box
def wht(a):
    a = a.astype(np.int32); n = a.shape[-1]; h = 1
    while h < n:
        a = a.reshape(a.shape[:-1] + (-1, 2, h))
        a = np.stack((a[..., 0, :] + a[..., 1, :], a[..., 0, :] - a[..., 1, :]), axis=-2)
        a = a.reshape(a.shape[:-3] + (n,)); h *= 2
    return a


def sbox_metrics(s):
    x = np.arange(256)
    masks = np.arange(1, 256)
    W = wht(1 - 2 * PAR[s[None, :] & masks[:, None]])                      # (255, 256)
    nl_b = 128 - np.abs(W).max(axis=1) / 2
    bits = lambda v: ((v[:, None] >> np.arange(8)) & 1)
    sac = np.mean([bits(s ^ s[x ^ (1 << i)]).mean() for i in range(8)])
    delta = max(np.bincount(s ^ s[x ^ dx], minlength=256).max() for dx in range(1, 256))
    two_bits = np.array([bin(m).count("1") == 2 for m in masks])
    return dict(bijetiva=bool(len(set(s.tolist())) == 256), pontos_fixos=int((s == x).sum()),
                NL=float(nl_b.min()), SAC=float(sac), BIC_NL=float(nl_b[two_bits].mean()),
                LAP=float(np.abs(W[:, 1:]).max() / 512), DAP=float(delta / 256))


def t_sbox(n, ks):
    rows = []
    for _ in range(n):
        seed = u.derive_enc_seed(ks, os.urandom(64), os.urandom(16))
        xs = u.trajectory(*u.seed_to_ic(seed), u.N_TRANSIENT, u.N_SBOX)[0]
        rows.append(sbox_metrics(u.build_sbox(xs)[0].astype(np.int64)))
    keys = [k for k in rows[0] if k != "bijetiva"]
    out = {k: dict(media=float(np.mean([r[k] for r in rows])), min=float(np.min([r[k] for r in rows])),
                   max=float(np.max([r[k] for r in rows]))) for k in keys}
    out["bijetiva_todas"] = all(r["bijetiva"] for r in rows); out["n_sboxes"] = n
    return out


# ------------------------------------------------------------------ benchmark
def machine_info():
    model = platform.processor()
    try:
        with open("/proc/cpuinfo") as fh:
            for l in fh:
                if l.startswith(("model name", "Model", "Hardware")):
                    model = l.split(":")[1].strip(); break
    except OSError:
        pass
    t0 = time.perf_counter(); u.trajectory(0.3, 0.4, 0.5, 0, 200000); dt = time.perf_counter() - t0
    return dict(plataforma=platform.platform(), cpu=model, nucleos=os.cpu_count(), python=platform.python_version(),
                iteracoes_3DMMHM_por_s=200000 / dt)      # índice de desempenho para escalar entre máquinas


def bench(sizes, reps, gray, ks):
    out = dict(maquina=machine_info(), tamanhos={})
    for s in sizes:
        shape = (s, s) if gray else (s, s, 3)
        img = RNG.integers(0, 256, shape, dtype=np.uint8)
        enc, dec = [], []
        pkt = u.build_packet(img, ks, 1, 1); u.open_packet(pkt, ks)          # aquecimento
        for _ in range(reps):
            te, td = {}, {}
            t0 = time.perf_counter(); pkt = u.build_packet(img, ks, 1, 1, timings=te); te["TOTAL"] = time.perf_counter() - t0
            t0 = time.perf_counter(); u.open_packet(pkt, ks, timings=td); td["TOTAL"] = time.perf_counter() - t0
            enc.append(te); dec.append(td)
        agg = lambda L: {k: dict(media_s=float(np.mean([d[k] for d in L])), dp_s=float(np.std([d[k] for d in L])))
                         for k in L[0]}
        kb = img.size / 1024
        out["tamanhos"][f"{s}x{s}{'' if gray else 'x3'}"] = dict(
            KB=kb, encriptacao=agg(enc), desencriptacao=agg(dec),
            throughput_KB_s=kb / float(np.mean([d["TOTAL"] for d in enc])),
            pacote_bytes=len(pkt), overhead_bytes=len(pkt) - img.size)
    return out


def nist_file(n, size, ks, path):
    img = RNG.integers(0, 256, (size, size), dtype=np.uint8)
    img = ((np.indices((size, size)).sum(0) // 2) % 256).astype(np.uint8)   # imagem muito estruturada (pior caso)
    with open(path, "wb") as fh:
        for _ in range(n):
            fh.write(u.encrypt_array(img, ks, os.urandom(16))[0].tobytes())
    print(f"{path}: {n} criptogramas = {n * size * size * 8} bits")


# ------------------------------------------------------------------ figuras / imagens
def save_figures(imgs, ks, out, n=3):
    """Guarda em <out>/figuras: original, cifrada, decifrada (via pacote completo), decifrada com
    chave errada, diferença entre dois nonces, imagens atacadas e recuperadas, e figuras
    (montagem, histogramas, dispersão de pixéis adjacentes) se o matplotlib estiver instalado."""
    fdir = os.path.join(out, "figuras"); os.makedirs(fdir, exist_ok=True)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        plt = None; print("AVISO: matplotlib em falta (pip install matplotlib); só se guardam os PNG das imagens.")
    S = lambda a, p: Image.fromarray(a).save(os.path.join(fdir, p))

    def show(ax, a, title):
        ax.imshow(a, cmap="gray" if a.ndim == 2 else None, vmin=0, vmax=255); ax.set_title(title, fontsize=9); ax.axis("off")

    def hist(ax, a, title):
        if a.ndim == 2:
            ax.hist(a.ravel(), bins=256, range=(0, 255), color="gray")
        else:
            for ch, col in enumerate("rgb"):
                ax.hist(a[..., ch].ravel(), bins=256, range=(0, 255), histtype="step", color=col)
        ax.set_title(title, fontsize=9); ax.set_xlim(0, 255)

    def sp(c, d=0.05):
        m = RNG.random(c.shape) < d; c[m] = RNG.choice([0, 255], m.sum()); return c
    def ga(c, s=5):
        return np.clip(c + RNG.normal(0, s, c.shape), 0, 255).round().astype(np.uint8)
    def oc(c, p=25):
        side = int(round(math.sqrt(p / 100) * c.shape[0])); a = (c.shape[0] - side) // 2
        c[a:a + side, a:a + side] = 0; return c
    attacks = {"sal_pimenta_0.05": sp, "gauss_sigma_5": ga, "oclusao_25pct": oc}

    for name, img in imgs[:n]:
        base = os.path.splitext(name)[0]
        nonce = os.urandom(16)
        pkt = u.build_packet(img, ks, 1, 1, nonce=nonce)
        f = u.parse_packet(pkt)
        cipher = np.frombuffer(f["c"], np.uint8).reshape(img.shape)
        rec, _ = u.open_packet(pkt, ks)                                  # caminho completo, com HMAC
        kb = bytearray(ks); kb[0] ^= 1                                   # chave com 1 bit diferente
        wrong = u.decrypt_array(cipher, bytes(kb), nonce, f["h"])
        c2, _ = u.encrypt_array(img, ks, os.urandom(16))                 # mesma imagem, outro nonce
        S(img, f"{base}_1_original.png"); S(cipher, f"{base}_2_cifrada.png")
        S(rec, f"{base}_3_decifrada.png"); S(wrong, f"{base}_4_chave_errada.png")
        S(np.abs(cipher.astype(int) - c2).astype(np.uint8), f"{base}_5_dif_nonce.png")
        att = {}
        for an, fn in attacks.items():
            ac = fn(cipher.copy()); ar = u.decrypt_array(ac, ks, nonce, f["h"])
            S(ac, f"{base}_6_{an}_cifra_atacada.png"); S(ar, f"{base}_6_{an}_recuperada.png"); att[an] = (ac, ar)
        if plt is None:
            continue
        fig, ax = plt.subplots(1, 4, figsize=(13, 3.5))
        for a_, arr, t in zip(ax, (img, cipher, rec, wrong), ("Original", "Cifrada", "Decifrada", "Decifrada (chave errada)")):
            show(a_, arr, t)
        fig.tight_layout(); fig.savefig(os.path.join(fdir, f"{base}_montagem.png"), dpi=200); plt.close(fig)
        fig, ax = plt.subplots(1, 3, figsize=(12, 3))
        for a_, arr, t in zip(ax, (img, cipher, rec), ("Histograma original", "Histograma cifrada", "Histograma decifrada")):
            hist(a_, arr, t)
        fig.tight_layout(); fig.savefig(os.path.join(fdir, f"{base}_histogramas.png"), dpi=200); plt.close(fig)
        g = lambda a: a if a.ndim == 2 else a[..., 0]
        fig, ax = plt.subplots(1, 2, figsize=(8, 4))
        for a_, arr, t in zip(ax, (img, cipher), ("Original", "Cifrada")):
            i = RNG.integers(0, arr.shape[0], 3000); j = RNG.integers(0, arr.shape[1] - 1, 3000)
            a_.scatter(g(arr)[i, j], g(arr)[i, j + 1], s=2); a_.set_title(f"Pixéis adjacentes (H) - {t}", fontsize=9)
            a_.set_xlim(0, 255); a_.set_ylim(0, 255)
        fig.tight_layout(); fig.savefig(os.path.join(fdir, f"{base}_correlacao_H.png"), dpi=200); plt.close(fig)
        fig, ax = plt.subplots(2, len(att), figsize=(4 * len(att), 7))
        for k, (an, (ac, ar)) in enumerate(att.items()):
            show(ax[0, k], ac, f"Cifra atacada: {an}"); show(ax[1, k], ar, "Recuperada")
        fig.tight_layout(); fig.savefig(os.path.join(fdir, f"{base}_ataques.png"), dpi=200); plt.close(fig)
    print(f"[guardado] {fdir}/ (imagens e figuras)")


# ------------------------------------------------------------------ main
def save(out, name, data):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    print(f"[guardado] {out}/{name}.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all", "bench", "nist"])
    ap.add_argument("--images", default=None); ap.add_argument("--size", type=int, nargs="+", default=[512])
    ap.add_argument("--gray", action="store_true"); ap.add_argument("--out", default="resultados")
    ap.add_argument("--trials", type=int, default=20); ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--sbox-n", type=int, default=200); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--fig-n", type=int, default=3, help="nº de imagens para as figuras")
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--stat-reps", type=int, default=20, help="nonces por imagem para a taxa de aprovação do chi2")
    ap.add_argument("--no-crop", action="store_true", help="não recortar para quadrado (redimensiona deformando)")
    ap.add_argument("--no-upscale", action="store_true", help="imagens menores que --size mantêm a resolução original")
    a = ap.parse_args()
    ks = os.urandom(32)

    if a.cmd == "bench":
        save(a.out, "benchmark_" + platform.node(), bench(a.size, a.reps, a.gray, ks))
    elif a.cmd == "nist":
        os.makedirs(a.out, exist_ok=True); nist_file(a.n, a.size[0], ks, os.path.join(a.out, "nist_cipher.bin"))
    else:
        imgs = load_set(a.images, a.size[0], a.gray, not a.no_crop, not a.no_upscale)
        save(a.out, "01_estatisticas", t_stats(imgs, ks, a.stat_reps))
        save(a.out, "02_reversibilidade", t_roundtrip(imgs, ks))
        save(a.out, "03_sensibilidade_texto_limpo", t_plaintext_sens(imgs, ks, a.trials))
        save(a.out, "04_sensibilidade_nonce", t_nonce_sens(imgs, ks, max(3, a.trials // 4)))
        save(a.out, "05_sensibilidade_chave", t_key_sens(imgs, ks, max(3, a.trials // 4)))
        save(a.out, "06_imagens_especiais", t_special(a.size[0], a.gray, ks))
        save(a.out, "07_ruido_oclusao", t_noise_occlusion(imgs, ks))
        save(a.out, "08_hmac_adulteracao", t_tamper(imgs[0][1], ks, 200))
        save(a.out, "09_sbox", t_sbox(a.sbox_n, ks))
        if not a.no_figs:
            save_figures(imgs, ks, a.out, a.fig_n)


if __name__ == "__main__":
    main()