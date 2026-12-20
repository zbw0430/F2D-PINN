"""Shared command-line options and input checks for the F2D-PINN experiments."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch


MODEL_SHA256 = "7f2741efe73551a6bd7c8da6fc4d77ef3bd7e06df770165d0fb3ffefc598852a"


def configure(default_wells=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="OpenFWI Style-A model10.npy")
    parser.add_argument("--quick", action="store_true",
                        help="Run short CPU test on a generated model (or --model).")
    if default_wells == 8:
        parser.add_argument("--wells", type=int, choices=(0, 2, 8), default=8,
                            help="Number of boreholes. Use sur+4well.py for four wells.")
    else:
        parser.set_defaults(wells=default_wells)
    args = parser.parse_args()
    args.device = torch.device("cpu" if args.quick or not torch.cuda.is_available() else "cuda")
    if args.quick:
        torch.set_num_threads(1)
    args.forward_steps = 2 if args.quick else 2001
    args.inverse_steps = 3 if args.quick else 8001
    args.batch = 32 if args.quick else 1000
    args.pool = 96 if args.quick else 20000
    args.collocation = 32 if args.quick else 1500
    args.refresh = 2 if args.quick else 200
    if args.model is None and args.quick:
        x, z = np.meshgrid(np.linspace(0, 1, 70), np.linspace(0, 1, 70))
        field = 1.8 + 1.5 * z
        field[25:45, 15:55] += 0.7
        field = field.T.astype(np.float32)
        print("Input: generated test field, 70 x 70")
    else:
        path = args.model or Path("model10.npy")
        if not path.is_file():
            parser.error(f"Missing {path}. See README for the data or use --quick.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
            parser.error("Input differs from Style-A model10.npy. Check the README.")
        raw = np.load(path, allow_pickle=False)
        field = raw[0, 0].T / 1000.0
        print("Input: verified OpenFWI Style-A model10.npy, sample [0, 0]")
    if args.quick:
        print("QUICK MODE: functionality check only. Do not interpret the errors as results.")
    return args, field


def check_inversion(args, receivers, loss, prediction, truth, errors):
    """Verify the actual training output before saving it."""
    if receivers.shape != (100 + 50 * args.wells, 2):
        raise ValueError("Receiver count or coordinate shape is incorrect")
    if prediction.shape != truth.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid velocity prediction")
    if not torch.isfinite(loss).all() or not np.isfinite(errors).all():
        raise ValueError("Non-finite loss or inversion metric")
    total, shallow, deep, similarity = errors
    if not np.isclose(total, (4 * shallow + 66 * deep) / 70, atol=1e-6):
        raise ValueError("Inconsistent depth partition")
    print(f"wells={args.wells} channels={len(receivers)} MAE={total:.6f} "
          f"shallow={shallow:.6f} deep={deep:.6f} km/s SSIM={similarity:.6f}")
    if args.quick:
        print(f"PASS inversion wells={args.wells}")
    else:
        np.savez(f"inversion_{args.wells}w.npz", velocity_xz=prediction,
                 reference_xz=truth, receivers_xz=receivers, mae=total,
                 shallow_mae=shallow, deep_mae=deep, ssim=similarity)
