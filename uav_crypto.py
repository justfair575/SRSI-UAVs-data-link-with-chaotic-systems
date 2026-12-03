#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
uav_crypto.py - Encriptação de imagens para UAVs
================================================
Implementação da arquitetura descrita no relatório (Parte 1):

  H  = SHA-512(imagem)                                  (Eq. 3)
  S  = KDF(Ks, H, N)            [HKDF-SHA-512]          (Eq. 2)
  (x0,y0,q0) <- S  ->  mapa 3D-MMHM  ->  sequência caótica (Eq. 1)
  pi = argsort(Xp)                                      (Eq. 14)
  C(i) = S_box( P(pi(i)) ) XOR Kd(i)                    (Eq. 24)
  Ka = KDF(Ks, L_auth)                                  (Eq. 10)
  T  = HMAC-SHA-512_Ka( C || N || H || P )              (Eq. 11)

Dependências: numpy, Pillow.  (hashlib/hmac/struct são da biblioteca padrão.)

Uso (linha de comandos):
  python uav_crypto.py selftest
  python uav_crypto.py genkey --out chave.hex
  python uav_crypto.py encrypt  imagem.png pacote.bin --keyfile chave.hex --seq 1 [--cipher-png cifrada.png]
  python uav_crypto.py decrypt  pacote.bin recuperada.png --keyfile chave.hex
"""
import argparse
import hashlib
import hmac
import math
import os
import struct
import sys
import time

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------
# Parâmetros públicos (não secretos)
# --------------------------------------------------------------------------
# Parâmetros do 3D-MMHM, valores usados por Liu et al. [12]
MAP_A, MAP_B, MAP_C, MAP_D, MAP_K1, MAP_K2 = 15.0, 10.0, 15.0, 10.0, 0.1, 0.1
N_TRANSIENT = 1000      # iterações descartadas (regime transitório)
N_SBOX = 4096           # iterações usadas para construir a S-box
MANTISSA_BYTE = 2       # byte (0..7, little-endian) do double usado na quantização

LABEL_ENC = b"UAV-IMAGE-ENC-3D-MMHM-v1"
LABEL_AUTH = b"UAV-IMAGE-AUTH-HMAC-SHA-512-v1"   # rótulo do relatório (Eq. 10)

MAGIC, VERSION = b"UAVI", 1
HDR_FMT = ">4sBIIQIIB"            # magic, versão, uav_id, seq, timestamp_ms, M, N, canais
HDR_LEN = struct.calcsize(HDR_FMT)  # 30 bytes  (= campos de controlo "P")
NONCE_LEN = 16
HASH_LEN = 64
TAG_LEN = 64


class PacketError(Exception):
    """Pacote inválido, adulterado ou repetido."""


# --------------------------------------------------------------------------
# 1. KDF (HKDF, RFC 5869)
# --------------------------------------------------------------------------
def hkdf(ikm: bytes, salt: bytes, info: bytes, length: int, hash_=hashlib.sha512) -> bytes:
    hlen = hash_().digest_size
    prk = hmac.new(salt if salt else b"\x00" * hlen, ikm, hash_).digest()   # extract
    okm, t = b"", b""
    for i in range(1, -(-length // hlen) + 1):                               # expand
        t = hmac.new(prk, t + info + bytes([i]), hash_).digest()
        okm += t
    return okm[:length]


def derive_enc_seed(ks: bytes, h: bytes, nonce: bytes) -> bytes:
    """S = KDF(Ks, H, N): 24 bytes = 3 x 64 bits para (x0, y0, q0)."""
    return hkdf(ikm=ks, salt=nonce, info=LABEL_ENC + h, length=24)


def derive_auth_key(ks: bytes) -> bytes:
    """Ka = KDF(Ks, L_auth): chave independente para o HMAC."""
    return hkdf(ikm=ks, salt=b"", info=LABEL_AUTH, length=64)


# --------------------------------------------------------------------------
# 2. Mapa hiperacaótico 3D-MMHM (Eq. 1)
# --------------------------------------------------------------------------
def seed_to_ic(seed: bytes):
    """24 bytes -> (x0, y0, q0) em [0,1) com 53 bits de precisão cada."""
    return tuple((int.from_bytes(seed[8 * i:8 * i + 8], "big") >> 11) * 2.0 ** -53
                 for i in range(3))


def trajectory(x0, y0, q0, n_discard, n_keep):
    """Itera o 3D-MMHM. Devolve arrays (x, y) com n_keep valores (q não é guardado: poupa memória).
    Apenas math.sin/cos/cosh (libm) para manter o comportamento determinista."""
    sin, cos, cosh, pi = math.sin, math.cos, math.cosh, math.pi
    a, b, c, d, k1, k2 = MAP_A, MAP_B, MAP_C, MAP_D, MAP_K1, MAP_K2
    x, y, q = x0, y0, q0
    for _ in range(n_discard):
        ch = cosh(pi * q)
        x, y, q = a * sin(b * x) + sin(y * ch), c * cos(x * ch + d * y), k1 * q + k2 * y
    xs, ys = [0.0] * n_keep, [0.0] * n_keep
    for i in range(n_keep):
        ch = cosh(pi * q)
        x, y, q = a * sin(b * x) + sin(y * ch), c * cos(x * ch + d * y), k1 * q + k2 * y
        xs[i], ys[i] = x, y
    return np.array(xs), np.array(ys)


def mantissa_byte(v: np.ndarray) -> np.ndarray:
    """Quantização: 1 byte da mantissa IEEE-754 (zona média-baixa) de cada double."""
    return np.ascontiguousarray(v, dtype="<f8").view(np.uint8).reshape(-1, 8)[:, MANTISSA_BYTE].copy()


# --------------------------------------------------------------------------
# 3. S-box dinâmica (Eq. 5-6) e material de encriptação
# --------------------------------------------------------------------------
def build_sbox(xs: np.ndarray):
    """Valores únicos (por ordem de aparição) da sequência de bytes caóticos.
    Garante bijetividade; se faltar algum valor, completa por ordem crescente."""
    b = mantissa_byte(xs)
    uniq, first = np.unique(b, return_index=True)
    sbox = uniq[np.argsort(first)]
    if sbox.size < 256:
        missing = np.setdiff1d(np.arange(256, dtype=np.uint8), sbox)
        sbox = np.concatenate([sbox, missing])
    sbox = sbox.astype(np.uint8)
    inv = np.empty(256, dtype=np.uint8)
    inv[sbox] = np.arange(256, dtype=np.uint8)
    return sbox, inv


class Timer:
    """Regista tempos por etapa (segundos) num dicionário opcional."""
    def __init__(self, store):
        self.store, self.t = store, time.perf_counter()

    def lap(self, name):
        now = time.perf_counter()
        if self.store is not None:
            self.store[name] = self.store.get(name, 0.0) + (now - self.t)
        self.t = now


def crypto_material(seed: bytes, length: int, timings=None):
    """A partir de S gera: S-box, S-box inversa, permutação pi e sequência Kd."""
    tm = Timer(timings)
    x0, y0, q0 = seed_to_ic(seed)
    xs, ys = trajectory(x0, y0, q0, N_TRANSIENT, N_SBOX + length)
    tm.lap("caos_3D-MMHM")
    sbox, inv = build_sbox(xs[:N_SBOX])
    pi = np.argsort(xs[N_SBOX:], kind="stable")          # desempate determinista
    kd = mantissa_byte(ys[N_SBOX:])
    tm.lap("sbox_permutacao_kd")
    return sbox, inv, pi, kd


# --------------------------------------------------------------------------
# 4. Núcleo: encriptar/desencriptar a partir de S (útil para avaliação)
# --------------------------------------------------------------------------
def encrypt_core(flat: np.ndarray, seed: bytes, timings=None) -> np.ndarray:
    sbox, _, pi, kd = crypto_material(seed, flat.size, timings)
    tm = Timer(timings)
    c = sbox[flat[pi]] ^ kd                              # Eq. 24
    tm.lap("permuta_substitui_xor")
    return c


def decrypt_core(cflat: np.ndarray, seed: bytes, timings=None) -> np.ndarray:
    _, inv, pi, kd = crypto_material(seed, cflat.size, timings)
    tm = Timer(timings)
    p = np.empty_like(cflat)
    p[pi] = inv[cflat ^ kd]                              # Eq. 9 + inversas
    tm.lap("xor_sbox_inv_perm_inv")
    return p


def encrypt_array(img: np.ndarray, ks: bytes, nonce: bytes, timings=None):
    """Imagem uint8 (M,N) ou (M,N,3) -> (cifra com a mesma forma, H)."""
    assert img.dtype == np.uint8
    tm = Timer(timings)
    h = hashlib.sha512(np.ascontiguousarray(img).tobytes()).digest()
    tm.lap("sha512")
    seed = derive_enc_seed(ks, h, nonce)
    tm.lap("kdf")
    c = encrypt_core(np.ascontiguousarray(img).reshape(-1), seed, timings)
    return c.reshape(img.shape), h


def decrypt_array(cipher: np.ndarray, ks: bytes, nonce: bytes, h: bytes, timings=None):
    tm = Timer(timings)
    seed = derive_enc_seed(ks, h, nonce)
    tm.lap("kdf")
    p = decrypt_core(np.ascontiguousarray(cipher).reshape(-1), seed, timings)
    return p.reshape(cipher.shape)


# --------------------------------------------------------------------------
# 5. Pacote [Header | Content] com HMAC-SHA-512
# --------------------------------------------------------------------------
# Formato:  P(30 B) | nonce(16 B) | C(L B) | H(64 B) | T(64 B)
def build_packet(img: np.ndarray, ks: bytes, uav_id: int, seq: int,
                 nonce: bytes = None, timestamp_ms: int = None, timings=None) -> bytes:
    nonce = nonce if nonce is not None else os.urandom(NONCE_LEN)
    ts = int(time.time() * 1000) if timestamp_ms is None else timestamp_ms
    m, n = img.shape[:2]
    ch = 1 if img.ndim == 2 else img.shape[2]
    cipher, h = encrypt_array(img, ks, nonce, timings)
    tm = Timer(timings)
    p = struct.pack(HDR_FMT, MAGIC, VERSION, uav_id, seq, ts, m, n, ch)
    c = cipher.tobytes()
    tag = hmac.new(derive_auth_key(ks), c + nonce + h + p, hashlib.sha512).digest()   # Eq. 11
    tm.lap("hmac")
    return p + nonce + c + h + tag


def parse_packet(data: bytes) -> dict:
    if len(data) < HDR_LEN + NONCE_LEN + HASH_LEN + TAG_LEN:
        raise PacketError("pacote demasiado curto")
    magic, ver, uav_id, seq, ts, m, n, ch = struct.unpack(HDR_FMT, data[:HDR_LEN])
    if magic != MAGIC or ver != VERSION:
        raise PacketError("cabeçalho inválido")
    length = m * n * ch
    if len(data) != HDR_LEN + NONCE_LEN + length + HASH_LEN + TAG_LEN:
        raise PacketError("tamanho incoerente com o cabeçalho")
    o = HDR_LEN
    return dict(p=data[:HDR_LEN], uav_id=uav_id, seq=seq, timestamp_ms=ts, m=m, n=n, ch=ch,
                nonce=data[o:o + NONCE_LEN], c=data[o + NONCE_LEN:o + NONCE_LEN + length],
                h=data[-HASH_LEN - TAG_LEN:-TAG_LEN], tag=data[-TAG_LEN:])


def open_packet(data: bytes, ks: bytes, min_seq: int = None, max_age_ms: int = None, timings=None):
    """Estação terrestre: 1) HMAC, 2) anti-replay, 3) desencriptar, 4) verificar SHA-512.
    Devolve (imagem uint8, metadados). Levanta PacketError se algo falhar."""
    f = parse_packet(data)
    tm = Timer(timings)
    expected = hmac.new(derive_auth_key(ks), f["c"] + f["nonce"] + f["h"] + f["p"],
                        hashlib.sha512).digest()
    ok = hmac.compare_digest(expected, f["tag"])         # comparação em tempo constante
    tm.lap("hmac_verify")
    if not ok:
        raise PacketError("HMAC inválido: pacote adulterado ou chave errada")
    if min_seq is not None and f["seq"] < min_seq:
        raise PacketError(f"número de sequência {f['seq']} < {min_seq} (replay?)")
    if max_age_ms is not None and abs(time.time() * 1000 - f["timestamp_ms"]) > max_age_ms:
        raise PacketError("timestamp fora da janela permitida")
    shape = (f["m"], f["n"]) if f["ch"] == 1 else (f["m"], f["n"], f["ch"])
    cipher = np.frombuffer(f["c"], dtype=np.uint8).reshape(shape)
    img = decrypt_array(cipher, ks, f["nonce"], f["h"], timings)
    tm = Timer(timings)
    if not hmac.compare_digest(hashlib.sha512(img.tobytes()).digest(), f["h"]):
        raise PacketError("SHA-512 da imagem recuperada difere do recebido")
    tm.lap("sha512_verify")
    return img, dict(uav_id=f["uav_id"], seq=f["seq"], timestamp_ms=f["timestamp_ms"])


# --------------------------------------------------------------------------
# 6. Utilitários de E/S e CLI
# --------------------------------------------------------------------------
def load_image(path, gray=False) -> np.ndarray:
    im = Image.open(path).convert("L" if gray else "RGB")
    return np.array(im, dtype=np.uint8)


def save_image(arr: np.ndarray, path):
    Image.fromarray(arr).save(path)


def read_key(args) -> bytes:
    hexkey = args.key
    if args.keyfile:
        with open(args.keyfile) as fh:
            hexkey = fh.read().strip()
    if not hexkey:
        sys.exit("Indique --key HEX ou --keyfile ficheiro")
    k = bytes.fromhex(hexkey)
    if len(k) < 16:
        sys.exit("A chave deve ter pelo menos 128 bits (recomendado: 256 bits)")
    return k


def selftest():
    # 1) HKDF contra o vetor de teste 1 da RFC 5869 (SHA-256)
    okm = hkdf(bytes([0x0b] * 22), bytes(range(13)), bytes(range(0xf0, 0xfa)), 42, hashlib.sha256)
    assert okm.hex() == ("3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf"
                         "34007208d5b887185865"), "HKDF falhou"
    print("[ok] HKDF (RFC 5869)")
    rng = np.random.default_rng(1)
    ks = os.urandom(32)
    # 2) ida-e-volta em cinzentos e RGB, dimensões ímpares
    for shape in [(64, 64), (37, 51), (40, 30, 3)]:
        img = rng.integers(0, 256, shape, dtype=np.uint8)
        pkt = build_packet(img, ks, uav_id=7, seq=1)
        out, meta = open_packet(pkt, ks)
        assert np.array_equal(img, out) and meta["seq"] == 1
    print("[ok] ida-e-volta (cinzentos, RGB, dimensões arbitrárias)")
    # 3) determinismo
    nonce = os.urandom(16)
    c1, _ = encrypt_array(img, ks, nonce)
    c2, _ = encrypt_array(img, ks, nonce)
    assert np.array_equal(c1, c2)
    c3, _ = encrypt_array(img, ks, os.urandom(16))
    assert not np.array_equal(c1, c3)
    print("[ok] determinismo e dependência do nonce")
    # 4) S-box bijetiva
    sbox, inv = build_sbox(trajectory(*seed_to_ic(os.urandom(24)), N_TRANSIENT, N_SBOX)[0])
    assert sorted(sbox.tolist()) == list(range(256)) and (inv[sbox] == np.arange(256)).all()
    print("[ok] S-box bijetiva")
    # 5) adulteração: qualquer byte alterado deve ser rejeitado
    pkt = build_packet(img, ks, uav_id=7, seq=5)
    for pos in [0, 5, HDR_LEN, HDR_LEN + NONCE_LEN + 3, len(pkt) - 70, len(pkt) - 1]:
        bad = bytearray(pkt); bad[pos] ^= 0x01
        try:
            open_packet(bytes(bad), ks); raise SystemExit(f"adulteração em {pos} não detetada!")
        except PacketError:
            pass
    try:
        open_packet(pkt, os.urandom(32)); raise SystemExit("chave errada aceite!")
    except PacketError:
        pass
    try:
        open_packet(pkt, ks, min_seq=6); raise SystemExit("replay aceite!")
    except PacketError:
        pass
    print("[ok] HMAC: adulteração, chave errada e replay rejeitados")
    print("Todos os testes passaram.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    g = sub.add_parser("genkey"); g.add_argument("--out", default=None)
    for name in ("encrypt", "decrypt"):
        s = sub.add_parser(name)
        s.add_argument("inp"); s.add_argument("out")
        s.add_argument("--key"); s.add_argument("--keyfile")
        if name == "encrypt":
            s.add_argument("--uav-id", type=int, default=1)
            s.add_argument("--seq", type=int, default=0)
            s.add_argument("--gray", action="store_true", help="converter para tons de cinzento")
            s.add_argument("--cipher-png", default=None, help="guardar também a imagem cifrada")
        else:
            s.add_argument("--min-seq", type=int, default=None)
    a = ap.parse_args()

    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "genkey":
        k = os.urandom(32).hex()
        if a.out:
            with open(a.out, "w") as fh: fh.write(k)
            print(f"Chave de 256 bits guardada em {a.out}")
        else:
            print(k)
    elif a.cmd == "encrypt":
        ks, t = read_key(a), {}
        img = load_image(a.inp, a.gray)
        t0 = time.perf_counter()
        pkt = build_packet(img, ks, a.uav_id, a.seq, timings=t)
        total = time.perf_counter() - t0
        with open(a.out, "wb") as fh: fh.write(pkt)
        if a.cipher_png:
            f = parse_packet(pkt)
            shape = (f["m"], f["n"]) if f["ch"] == 1 else (f["m"], f["n"], f["ch"])
            save_image(np.frombuffer(f["c"], np.uint8).reshape(shape), a.cipher_png)
        print(f"Encriptado {img.shape} em {total:.4f} s  |  etapas:",
              {k: round(v, 4) for k, v in t.items()})
    elif a.cmd == "decrypt":
        ks, t = read_key(a), {}
        with open(a.inp, "rb") as fh: data = fh.read()
        t0 = time.perf_counter()
        try:
            img, meta = open_packet(data, ks, min_seq=a.min_seq, timings=t)
        except PacketError as e:
            sys.exit(f"REJEITADO: {e}")
        total = time.perf_counter() - t0
        save_image(img, a.out)
        print(f"Desencriptado {img.shape} em {total:.4f} s | UAV {meta['uav_id']} seq {meta['seq']}")


if __name__ == "__main__":
    main()
