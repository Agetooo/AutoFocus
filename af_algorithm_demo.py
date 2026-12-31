#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
af_algorithm_demo.py
====================
Cong cu hoc/huan luyen thuat toan Auto Focus theo dung cach H3A-AF cua
VPAC (AM68A / J721S2) tinh Focus Value (FV), va dieu khien VCM de chay
tim diem net (hill climbing).

Chi dung thu vien chuan Python 3 -> chay duoc tren board Yocto (khong can numpy).

3 che do:
  1) selftest : sinh anh Bayer tong hop voi do mo (blur) khac nhau, tinh FV,
                kiem tra FV dat cuc dai o anh net nhat. (chay tren PC duoc)
  2) fv       : tinh FV cho 1 file raw Bayer chup tu sensor.
  3) sweep    : quet vi tri lens (VCM), moi vi tri chup 1 frame -> tinh FV,
                ghi CSV, tim dinh (co noi suy parabolic) va in lenh dat lens.

Vi du:
  python3 af_algorithm_demo.py selftest

  python3 af_algorithm_demo.py fv --raw /tmp/frame.raw --width 1920 --height 1080 \
      --bayer rggb --bitdepth 10 --roi 960x540+480+270

  python3 af_algorithm_demo.py sweep \
      --focus-cmd "v4l2-ctl -d /dev/v4l-subdev2 --set-ctrl focus_absolute={pos}" \
      --capture-cmd "v4l2-ctl -d /dev/video-cam0 --stream-mmap=4 \
                     --stream-count=2 --stream-to=/tmp/af.raw" \
      --raw /tmp/af.raw --width 1920 --height 1080 --bayer rggb --bitdepth 10 \
      --roi 960x540+480+270 --min 0 --max 1023 --steps 13 --passes 2 \
      --csv /tmp/af_sweep.csv

Ghi chu ve "FV" (theo TRM SPRUJ28F muc 6.7.3.2.4.6.5):
  - H3A tach pixel GREEN (Gr/Gb) -> tru offset (128 voi A-law, 512 khi khong A-law)
  - dua qua 2 bo loc IIR song song (dual-biquad, 11 he so moi bo)
  - FV = |IIR output|; neu FV >= threshold thi HFV = FV - threshold
  - che do peak: moi dong lay max, roi cong don trong paxel
  - che do sum : cong don tat ca
Script nay lam y het vay (chi khac: tinh bang phan mem tren CPU).
"""

import argparse
import csv
import math
import os
import subprocess
import sys
import time
from array import array

# ---------------------------------------------------------------------------
# 1. Biquad + bo loc IIR kieu H3A
# ---------------------------------------------------------------------------


def biquad_highpass(fc=0.20, q=0.7071):
    """He so biquad high-pass 2nd order (RBJ audio EQ cookbook), Fs = 1.

    fc : tan so cat chuan hoa (cycles/sample), 0 < fc < 0.5
         fc cang cao -> chi giu lai chi tiet rat min (nhay voi net, de nhieu)
    Tra ve (b0, b1, b2, a1, a2) voi a0 da chuan hoa = 1.
    """
    if not (0.0 < fc < 0.5):
        raise ValueError("fc phai trong khoang (0, 0.5)")
    w0 = 2.0 * math.pi * fc
    alpha = math.sin(w0) / (2.0 * q)
    cosw0 = math.cos(w0)

    b0 = (1.0 + cosw0) / 2.0
    b1 = -(1.0 + cosw0)
    b2 = (1.0 + cosw0) / 2.0
    a0 = 1.0 + alpha
    a1 = -2.0 * cosw0
    a2 = 1.0 - alpha

    return (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


class Biquad(object):
    """Mot biquad chay mau (Direct Form I), co the reset tung dong anh."""

    __slots__ = ("b0", "b1", "b2", "a1", "a2", "x1", "x2", "y1", "y2")

    def __init__(self, coeffs):
        self.b0, self.b1, self.b2, self.a1, self.a2 = coeffs
        self.x1 = self.x2 = 0.0
        self.y1 = self.y2 = 0.0

    def reset(self):
        self.x1 = self.x2 = 0.0
        self.y1 = self.y2 = 0.0

    def run(self, x):
        y = (self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
             - self.a1 * self.y1 - self.a2 * self.y2)
        self.x2 = self.x1
        self.x1 = x
        self.y2 = self.y1
        self.y1 = y
        return y


class H3AFilter(object):
    """2 biquad noi tiep = 'dual biquad' giong H3A (11 he so/set).

    11 he so = 5 (biquad 1) + 5 (biquad 2) + 1 (he so dich/gain, mac dinh 1.0).
    He so that cua H3A nam trong tuning/DCC va co dinh dang S12Q6 (12 bit, 6 bit
    phan le). Script nay dung so thuc de de hieu; khi lam firmware phai luong tu
    hoa ve S12Q6.
    """

    def __init__(self, coeffs=None, shift=1.0):
        if coeffs is None:
            coeffs = biquad_highpass() + biquad_highpass()
        self.stage1 = Biquad(coeffs[0:5])
        self.stage2 = Biquad(coeffs[5:10])
        self.shift = float(coeffs[10]) if len(coeffs) > 10 else shift

    def reset(self):
        self.stage1.reset()
        self.stage2.reset()

    def run(self, x):
        return self.stage2.run(self.stage1.run(x)) * self.shift


# ---------------------------------------------------------------------------
# 2. "Engine" AF: chia paxel, tinh FV  (mo phong H3A-AF)
# ---------------------------------------------------------------------------


def green_positions(bayer):
    """Tra ve cac (x_parity, y_parity) cua pixel green trong moi 2x2.

    RGGB: R G / G B   -> (1,0) va (0,1)
    BGGR: B G / G R   -> (1,0) va (0,1)
    GRBG: G R / B G   -> (0,0) va (1,1)
    GBRG: G B / R G   -> (0,0) va (1,1)
    """
    bayer = bayer.lower()
    if bayer in ("rggb", "bggr"):
        return ((1, 0), (0, 1))
    if bayer in ("grbg", "gbrg", "mono"):
        return ((0, 0), (1, 1))
    raise ValueError("bayer khong hop le: %s" % bayer)


class H3AAF(object):
    """Tinh HFV (peak hoac sum) cho tung paxel tu mot frame Bayer.

    Tham so mo phong sat TRM:
      pax_w, pax_h  : kich thuoc paxel (pixel), nen la so chan
      pax_hc, pax_vc: so paxel ngang/doc
      afinch        : buoc nhay cot trong paxel (>=2, chan)
      afincv        : buoc nhay dong trong paxel (>=2, chan)
      offset        : gia tri tru truoc khi loc (128 cho 8-bit, 512 cho 10-bit raw)
      hthr          : nguong HTHR1/HTHR2 (loc nhieu, FV < nguong -> 0)
      peak          : True = peak mode (FVMODE=1), False = sum mode
    """

    def __init__(self, pax_w=64, pax_h=32, pax_hc=8, pax_vc=4,
                 roi=(0, 0), afinch=2, afincv=2, offset=128,
                 hthr=0, peak=True, metric="iir", bayer="rggb",
                 fc=0.20, q=0.7071):
        self.pax_w = int(pax_w)
        self.pax_h = int(pax_h)
        self.pax_hc = int(pax_hc)
        self.pax_vc = int(pax_vc)
        self.roi_x, self.roi_y = roi
        self.afinch = max(2, int(afinch))
        self.afincv = max(2, int(afincv))
        self.offset = float(offset)
        self.hthr = float(hthr)
        self.peak = peak
        self.metric = metric
        self.bayer = bayer
        self._greens = green_positions(bayer)
        self.filter = H3AFilter(biquad_highpass(fc, q) + biquad_highpass(fc, q))

    # -- FV cua 1 paxel tren 1 dong -------------------------------------
    def _row_paxel(self, row, x0, x1):
        """Loc IIR tren 1 doan green cua 1 dong.

        Tra ve (hfv_sum, hfv_peak, raw_sum) giong cac accumulator cua H3A.
        """
        filt = self.filter
        filt.reset()
        s = 0.0
        pk = 0.0
        raw = 0.0
        prev2 = None      # cho metric "grad"
        prev2_ok = False
        for x in range(x0, x1, self.afinch):
            v = float(row[x])
            raw += v
            if self.metric == "grad":
                if prev2_ok:
                    fv = abs(v - prev2)
                else:
                    fv = 0.0
                prev2 = v
                prev2_ok = True
            else:
                fv = abs(filt.run(v - self.offset))
            hfval = (fv - self.hthr) if fv >= self.hthr else 0.0
            s += hfval
            if hfval > pk:
                pk = hfval
        return s, pk, raw

    # -- FV toan frame ---------------------------------------------------
    def compute(self, rows, width, height):
        """rows: list cac dong (moi dong la list/array so nguyen).

        Tra ve (per_paxel, pix_sum) voi per_paxel[y][x].
        """
        px0, py0 = self.roi_x, self.roi_y
        per = [[0.0] * self.pax_hc for _ in range(self.pax_vc)]
        pix_sum = 0.0

        for py in range(self.pax_vc):
            ys = py0 + py * self.pax_h
            if ys >= height:
                break
            y_stop = min(ys + self.pax_h, height)
            for y in range(ys, y_stop, self.afincv):
                row = rows[y]
                gx0s = [g[0] for g in self._greens if (y & 1) == g[1]]
                if not gx0s:
                    continue
                gx0 = gx0s[0]
                for px in range(self.pax_hc):
                    xs = px0 + px * self.pax_w
                    if xs >= width:
                        break
                    xe = min(xs + self.pax_w, width)
                    start = xs if ((xs & 1) == gx0) else xs + 1
                    s, pk, raw = self._row_paxel(row, start, xe)
                    per[py][px] += pk if self.peak else s
                    pix_sum += raw
        return per, pix_sum


def total_fv(per, center_weight=1.0):
    """Tong hop FV cua luoi paxel, uu tien vung giua (center weighted).

    center_weight = 1.0 -> trong so giua gap doi vien; 0 -> khong uu tien.
    """
    ny = len(per)
    nx = len(per[0]) if ny else 0
    if nx == 0:
        return 0.0
    cx = (nx - 1) / 2.0
    cy = (ny - 1) / 2.0
    rmax = math.hypot(cx, cy) or 1.0
    tot = 0.0
    for y in range(ny):
        for x in range(nx):
            d = math.hypot(x - cx, y - cy) / rmax
            w = 1.0 + center_weight * (1.0 - d)
            tot += w * per[y][x]
    return tot



def normalized_fv(fv, pix_sum):
    """Chuan hoa FV theo tong do sang (chong anh huong AE) -> FV/pixel."""
    return fv / (pix_sum + 1.0)


# ---------------------------------------------------------------------------
# 3. Doc frame raw / chup frame
# ---------------------------------------------------------------------------


def parse_roi(text):
    """Parse 'WxH+X+Y' hoac 'WxH'. Tra ve (x, y, w, h) hoac None."""
    if not text:
        return None
    try:
        size, _, off = text.partition("+")
        w, h = [int(v) for v in size.lower().split("x")]
        if off:
            parts = text.split("+")
            x, y = int(parts[-2]), int(parts[-1])
        else:
            x = y = 0
    except ValueError:
        raise argparse.ArgumentTypeError(
            "ROI phai co dang WxH+X+Y, vi du 960x540+480+270 (ban nhap: %r)" % text)
    return (x, y, w, h)


def load_raw(path, width, height, bitdepth, container=2, shift=0):
    """Doc frame cuoi cung trong file raw, tra ve list cac dong (list int).

    container = 2 : moi pixel nam trong 1 word 16-bit little-endian (dinh dang
                    'rggb10' cua TI, du lieu nam o cac bit thap)
    container = 1 : 8-bit
    shift         : so bit dich phai (dung khi du lieu nam o MSB, vd format-msb)
    """
    frame_bytes = width * height * container
    if not os.path.exists(path):
        raise SystemExit(
            "[loi] khong thay file raw: %s\n"
            "Goi y: --capture-cmd phai ghi ra dung duong dan nay va chay thanh cong.\n"
            "Thu chay rieng lenh chup 1 lan de kiem tra." % path)
    size = os.path.getsize(path)
    if size < frame_bytes:
        raise SystemExit("File %s chi co %d bytes, can it nhat %d bytes cho %dx%d"
                         % (path, size, frame_bytes, width, height))
    n_frames = size // frame_bytes
    with open(path, "rb") as f:
        f.seek((n_frames - 1) * frame_bytes)
        buf = f.read(frame_bytes)

    rows = []
    if container == 2:
        a = array("H")
        a.frombytes(buf)
        if sys.byteorder == "big":
            a.byteswap()
        for y in range(height):
            base = y * width
            rows.append([int(v) >> shift for v in a[base:base + width]])
    else:
        for y in range(height):
            base = y * width
            rows.append(list(buf[base:base + width]))

    mx = max(max(r) if r else 0 for r in rows[::max(1, height // 16)])
    if mx >= (1 << bitdepth) and shift == 0:
        sys.stderr.write(
            "[canh bao] gia tri lon nhat = %d >= 2^%d. Neu format la MSB-aligned, "
            "hay dung --shift (vi du --shift %d).\n"
            % (mx, bitdepth, max(0, 16 - bitdepth)))
    return rows


def compute_fv(rows, width, height, args):
    """Tinh FV tren 1 frame theo cau hinh trong args."""
    roi = parse_roi(args.roi) if isinstance(args.roi, str) else args.roi
    if roi:
        rx, ry, rw, rh = roi
        rows = [r[rx:rx + rw] for r in rows[ry:ry + rh]]
        width, height = rw, rh

    pax_w = args.pax_w or max(2, (width // args.pax_hc) & ~1)
    pax_h = args.pax_h or max(2, (height // args.pax_vc) & ~1)

    eng = H3AAF(pax_w=pax_w, pax_h=pax_h, pax_hc=args.pax_hc, pax_vc=args.pax_vc,
                roi=(0, 0), afinch=args.afinch, afincv=args.afincv,
                offset=args.offset, hthr=args.hthr, peak=(args.mode == "peak"),
                metric=args.metric, bayer=args.bayer, fc=args.fc)
    per, pix_sum = eng.compute(rows, width, height)
    fv = total_fv(per, args.center_weight)
    return fv, per, pix_sum


# ---------------------------------------------------------------------------
# 4. Sinh anh Bayer tong hop de selftest
# ---------------------------------------------------------------------------


def _box_blur(img, w, h, radius):
    if radius <= 0:
        return img
    tmp = [[0.0] * w for _ in range(h)]
    k = 2 * radius + 1
    for y in range(h):
        row = img[y]
        acc = 0.0
        for x in range(-radius, radius + 1):
            acc += row[min(max(x, 0), w - 1)]
        for x in range(w):
            tmp[y][x] = acc / k
            acc += row[min(x + radius + 1, w - 1)] - row[max(x - radius, 0)]
    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            acc = 0.0
            for yy in range(-radius, radius + 1):
                acc += tmp[min(max(y + yy, 0), h - 1)][x]
            out[y][x] = acc / k
    return out


def synth_frame(w, h, blur, bayer="rggb"):
    """Anh test co nhieu chi tiet tan so cao (o ban co, vach, chu nhat)."""
    base = []
    for y in range(h):
        row = []
        for x in range(w):
            cell = ((x // 4) + (y // 4)) & 1
            v = 190 if cell else 60
            if (x // 40 + y // 40) & 1:
                v = 255 - v
            if (x - w // 2) ** 2 + (y - h // 2) ** 2 < (min(w, h) // 6) ** 2:
                v = 230
            row.append(float(v))
        base.append(row)
    blurred = _box_blur(base, w, h, blur)
    return [[int(min(255, max(0, round(v)))) for v in row] for row in blurred]


# ---------------------------------------------------------------------------
# 5. Quet lens (hill climbing 2 vong) + noi suy dinh
# ---------------------------------------------------------------------------


def parabolic_peak(x0, y0, x1, y1, x2, y2):
    """Noi suy parabol qua 3 diem, tra ve hoanh do dinh (float)."""
    d = (y0 - 2.0 * y1 + y2)
    if abs(d) < 1e-12:
        return float(x1)
    delta = 0.5 * (y0 - y2) / d
    if abs(delta) > 1.0:      # dinh nam ngoai khoang -> khong tin cay
        return float(x1)
    return x1 + delta * (x2 - x0) / 2.0 if (x2 - x0) else x1 + delta


def run_shell(cmd, dry_run=False):
    if dry_run:
        print("      $ %s" % cmd)
        return
    try:
        subprocess.check_call(cmd, shell=True)
    except subprocess.CalledProcessError as e:
        raise SystemExit(
            "[loi] lenh that bai (exit %d):\n    %s\n"
            "Goi y: copy lenh tren chay bang tay de xem thong bao loi day du."
            % (e.returncode, cmd))


def measure_at(pos, args):
    """Dat lens -> cho on dinh -> chup -> tinh FV."""
    t0 = time.time()
    if args.focus_cmd:
        run_shell(args.focus_cmd.format(pos=int(pos)), args.dry_run)
    if args.settle > 0:
        time.sleep(args.settle)
    if args.capture_cmd:
        run_shell(args.capture_cmd, args.dry_run)
    if args.dry_run:
        return 0.0, 0.0
    rows = load_raw(args.raw, args.width, args.height, args.bitdepth,
                    args.container, args.shift)
    fv, per, pix_sum = compute_fv(rows, args.width, args.height, args)
    nfv = normalized_fv(fv, pix_sum)
    print("    pos=%5d  FV=%12.1f  FV/pix=%.4f  (%.2fs)"
          % (pos, fv, nfv, time.time() - t0))
    return fv, nfv


def cmd_sweep(args):
    samples = {}          # pos -> fv
    csv_f = None
    csv_w = None
    if args.csv:
        csv_f = open(args.csv, "w", newline="")
        csv_w = csv.writer(csv_f)
        csv_w.writerow(["pass", "pos", "fv", "fv_per_pixel"])

    lo, hi = args.min, args.max
    n = max(2, args.steps)
    step = max(1, (hi - lo) // (n - 1))

    print("[pass 1] quet tho %d..%d, buoc %d" % (lo, hi, step))
    rng = list(range(lo, hi + 1, step))
    if rng[-1] != hi:
        rng.append(hi)
    for pos in rng:
        fv, nfv = measure_at(pos, args)
        samples[pos] = fv
        if csv_w:
            csv_w.writerow([1, pos, "%.3f" % fv, "%.6f" % nfv])
            csv_f.flush()

    best = max(samples, key=lambda p: samples[p])
    cur_step = step

    for pas in range(2, args.passes + 1):
        if cur_step <= 1:
            break
        sub = max(1, cur_step // 4)
        lo2 = max(lo, best - cur_step)
        hi2 = min(hi, best + cur_step)
        print("[pass %d] quet tinh %d..%d, buoc %d (dinh tam thoi %d)"
              % (pas, lo2, hi2, sub, best))
        pos = lo2
        while pos <= hi2:
            if pos not in samples:
                fv, nfv = measure_at(pos, args)
                samples[pos] = fv
                if csv_w:
                    csv_w.writerow([pas, pos, "%.3f" % fv, "%.6f" % nfv])
                    csv_f.flush()
            pos += sub
        best = max(samples, key=lambda p: samples[p])
        cur_step = sub

    if csv_f:
        csv_f.close()

    # --- ket luan -------------------------------------------------------
    pts = sorted(samples.items())
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    i = ys.index(max(ys))
    fv_max = ys[i]
    est = float(xs[i])
    plateau = [x for x, y in pts if y >= 0.995 * fv_max] if fv_max > 0 else []
    if len(plateau) > 1:
        # nhieu vi tri cho FV gan bang nhau (lens/step bi luong tu hoa)
        est = (min(plateau) + max(plateau)) / 2.0
        note = "dinh bang phang (%d diem), lay trung diem" % len(plateau)
    else:
        note = "noi suy parabol"
        if 0 < i < len(ys) - 1:
            est = parabolic_peak(xs[i - 1], ys[i - 1], xs[i], ys[i],
                                 xs[i + 1], ys[i + 1])
    ys_sorted = sorted(ys)
    med = ys_sorted[len(ys_sorted) // 2] or 1.0
    print("")
    print("================ KET QUA QUET LENS ================")
    print("So diem do        : %d" % len(pts))
    print("Vi tri FV cao nhat: %d" % xs[i])
    print("Vi tri de nghi    : %.1f  (%s)" % (est, note))
    print("FV max            : %.1f" % fv_max)
    print("Do noi dinh       : %.2f x median (cang cao cang ro dinh)"
          % (fv_max / med))
    if args.focus_cmd:
        print("Lenh dat lens    : " + args.focus_cmd.format(pos=int(round(est))))
    print("Bang top 5:")
    for p, v in sorted(samples.items(), key=lambda kv: -kv[1])[:5]:
        print("   pos=%5d  FV=%12.1f" % (p, v))
    print("==================================================")
    if fv_max / med < 1.2 and len(plateau) <= 1:
        print("[canh bao] dinh khong ro: kiem tra lai ROI, do sang, hoac lens "
              "co the dang di chuyen khong dung huong.")
    return 0


def cmd_fv(args):
    rows = load_raw(args.raw, args.width, args.height, args.bitdepth,
                    args.container, args.shift)
    fv, per, pix_sum = compute_fv(rows, args.width, args.height, args)
    print("FV            = %.1f" % fv)
    print("FV/pixel      = %.4f" % normalized_fv(fv, pix_sum))
    print("Luoi paxel (%dx%d):" % (len(per[0]), len(per)))
    for row in per:
        print("  " + " ".join("%10.1f" % v for v in row))
    return 0


def cmd_selftest(args):
    w, h = 320, 240
    print("Selftest: anh tong hop %dx%d, blur tang dan (0 = net nhat)" % (w, h))
    res = []
    for blur in (0, 1, 2, 3, 4):
        rows = synth_frame(w, h, blur, args.bayer)
        fv, per, pix_sum = compute_fv(rows, w, h, args)
        res.append((blur, fv))
        print("  blur=%d  FV=%10.1f  FV/pixel=%.4f" % (blur, fv,
                                                       normalized_fv(fv, pix_sum)))
    fvs = [r[1] for r in res]
    if fvs[0] <= fvs[-1]:
        print("[FAIL] FV khong giam khi blur tang -> thuat toan sai")
        return 1
    if fvs[0] < fvs[1]:
        print("[FAIL] FV tai blur=0 khong phai cao nhat")
        return 1
    ratio = fvs[0] / (fvs[-1] + 1e-9)
    print("[OK] FV giam don dieu khi mat net. Do nho dinh = %.1fx" % ratio)
    return 0


# ---------------------------------------------------------------------------
# 6. CLI
# ---------------------------------------------------------------------------


def add_fv_args(p):
    g = p.add_argument_group("tham so H3A-AF (gia tri mac dinh giong cau hinh thuong dung)")
    g.add_argument("--bayer", default="rggb",
                   choices=["rggb", "bggr", "grbg", "gbrg", "mono"],
                   help="mau Bayer cua sensor (mac dinh rggb)")
    g.add_argument("--bitdepth", type=int, default=10, help="do sau bit (8/10/12)")
    g.add_argument("--container", type=int, default=2, choices=[1, 2],
                   help="1 = 8-bit, 2 = 16-bit container (mac dinh)")
    g.add_argument("--shift", type=int, default=0,
                   help="dich phai truoc khi tinh (MSB-aligned thi = 16-bitdepth)")
    g.add_argument("--roi", default=None,
                   help="vung lay net: WxH+X+Y (mac dinh ca frame)")
    g.add_argument("--pax-w", type=int, default=0, help="rong paxel (0 = tu chia)")
    g.add_argument("--pax-h", type=int, default=0, help="cao paxel (0 = tu chia)")
    g.add_argument("--pax-hc", type=int, default=8, help="so paxel ngang")
    g.add_argument("--pax-vc", type=int, default=4, help="so paxel doc")
    g.add_argument("--afinch", type=int, default=2, help="buoc nhay cot (chan, >=2)")
    g.add_argument("--afincv", type=int, default=2, help="buoc nhay dong (chan, >=2)")
    g.add_argument("--offset", type=float, default=128.0,
                   help="offset tru truoc khi loc (128 = 8-bit, 512 = 10-bit)")
    g.add_argument("--hthr", type=float, default=0.0, help="nguong HTHR (loc nhieu)")
    g.add_argument("--mode", default="peak", choices=["peak", "sum"],
                   help="FVMODE: peak (mac dinh) hoac sum")
    g.add_argument("--metric", default="iir", choices=["iir", "grad"],
                   help="iir = giong H3A, grad = |x[n]-x[n-2]| don gian")
    g.add_argument("--fc", type=float, default=0.20,
                   help="tan so cat high-pass (cycles/sample, 0..0.5)")
    g.add_argument("--center-weight", type=float, default=1.0,
                   help="trong so vung giua (0 = tat)")


def build_parser():
    ap = argparse.ArgumentParser(
        description="Mo phong H3A-AF + dieu khien lens de hoc thuat toan AF tren AM68A",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd")

    s = sub.add_parser("selftest", help="kiem tra thuat toan bang anh tong hop")
    add_fv_args(s)
    s.set_defaults(func=cmd_selftest)

    s = sub.add_parser("fv", help="tinh FV cho 1 file raw")
    s.add_argument("--raw", required=True)
    s.add_argument("--width", type=int, required=True)
    s.add_argument("--height", type=int, required=True)
    add_fv_args(s)
    s.set_defaults(func=cmd_fv)

    s = sub.add_parser("sweep", help="quet lens va tim diem net")
    s.add_argument("--raw", required=True, help="file raw do --capture-cmd ghi ra")
    s.add_argument("--width", type=int, required=True)
    s.add_argument("--height", type=int, required=True)
    s.add_argument("--focus-cmd", default=None,
                   help='lenh dat lens, dung {pos}; vd "v4l2-ctl -d /dev/v4l-subdev2 '
                        '--set-ctrl focus_absolute={pos}"')
    s.add_argument("--capture-cmd", default=None,
                   help="lenh chup 1..N frame ra --raw")
    s.add_argument("--min", type=int, default=0)
    s.add_argument("--max", type=int, default=1023)
    s.add_argument("--steps", type=int, default=13, help="so diem quet tho")
    s.add_argument("--passes", type=int, default=2, help="so vong quet")
    s.add_argument("--settle", type=float, default=0.15,
                   help="thoi gian cho lens on dinh (giay)")
    s.add_argument("--csv", default=None)
    s.add_argument("--dry-run", action="store_true",
                   help="chi in lenh, khong chay (de kiem tra)")
    add_fv_args(s)
    s.set_defaults(func=cmd_sweep)
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "cmd", None):
        ap.print_help()
        return 2
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
