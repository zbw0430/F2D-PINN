"""
Forward modeling and fast marching comparison
====================================================
Generates Figure 5:
  Col 1: PINN-computed traveltime contours over Velocity model (jet cmap)
  Col 2: FMM reference solution contours over Velocity model (jet cmap)
  Col 3: Absolute error |T_PINN - T_FMM| (Reds cmap, reverted to original)

Also prints per-source metrics: MAE, RMSE, Max-AE, Relative-L2

Dependencies:
    pip install torch numpy matplotlib scipy scikit-fmm
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import BoundaryNorm
from scipy.interpolate import griddata
import skfmm                          # pip install scikit-fmm

# ─── reproducibility ──────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)
from experiment import configure

args, true_velocity_field = configure(None)
device = args.device
print(f"Using device: {device}")

NX, NZ = true_velocity_field.shape           # (70, 70)
DX, DZ = 0.1, 0.1                            # km
X_axis = np.arange(0, NX * DX, DX)
Z_axis = np.arange(0, NZ * DZ, DZ)
V_MIN  = float(true_velocity_field.min())
V_MAX  = float(true_velocity_field.max())
S_MIN  = 1.0 / V_MAX
S_MAX  = 1.0 / V_MIN
print(f"  Grid: {NX}×{NZ}, v ∈ [{V_MIN:.3f}, {V_MAX:.3f}] km/s")

norm_tensor = torch.tensor([X_axis.max(), Z_axis.max()],
                            device=device, dtype=torch.float32)
epsilon     = torch.tensor(1e-8, device=device, dtype=torch.float32)

grid_x, grid_z = np.meshgrid(X_axis, Z_axis, indexing='ij')
grid_pts    = np.vstack([grid_x.ravel(), grid_z.ravel()]).T
all_coords  = torch.from_numpy(grid_pts.astype(np.float32)).to(device)

# ─── observation system ───────────────────────────────────────────────────────
N_SOURCES    = 5
src_x_coords = np.linspace(0.1, X_axis.max() - 0.1, N_SOURCES).astype(np.float32)
sources_np   = np.stack([src_x_coords,
                          np.zeros(N_SOURCES, dtype=np.float32)], axis=1)
sources_t    = [torch.from_numpy(sources_np[i]).to(device)
                for i in range(N_SOURCES)]

N_WELLS      = 8
well_x_locs  = np.linspace(0, X_axis.max(), N_WELLS)
z_pts        = np.linspace(0, Z_axis.max(), 50)
surf_rec     = np.stack([np.linspace(0, X_axis.max(), 100),
                          np.zeros(100)], axis=1)
wells_list   = [np.stack([np.full(50, wx), z_pts], axis=1)
                for wx in well_x_locs]
receivers_np = np.concatenate([surf_rec] + wells_list, axis=0).astype(np.float32)
rec_coords   = torch.from_numpy(receivers_np).to(device)

# ─── network definition ───────────────────────────────────────────────────────
class MultiScaleFourierMapping(nn.Module):
    def __init__(self, input_dim=2, map_size=64,
                 scales=(1.0, 5.0, 10.0, 20.0)):
        super().__init__()
        self.scales = scales
        for i, s in enumerate(scales):
            B = torch.randn(input_dim, map_size) * s
            self.register_buffer(f'B_{i}', B)

    def forward(self, x):
        feats = []
        for i in range(len(self.scales)):
            B   = getattr(self, f'B_{i}')
            xp  = x @ B
            feats.extend([torch.sin(xp), torch.cos(xp)])
        return torch.cat(feats, dim=-1)

    @property
    def out_dim(self):
        return 64 * 2 * len(self.scales)

class ResBlock(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(h, h), nn.Tanh(),
                                  nn.Linear(h, h))
        self.act = nn.Tanh()

    def forward(self, x):
        return self.act(x + self.net(x))

class MultiScalePINN(nn.Module):
    def __init__(self, out_dim=1, hidden=256, n_res=4):
        super().__init__()
        self.ff   = MultiScaleFourierMapping()
        self.stem = nn.Sequential(nn.Linear(self.ff.out_dim, hidden),
                                   nn.Tanh())
        self.res  = nn.ModuleList([ResBlock(hidden) for _ in range(n_res)])
        self.head = nn.Sequential(nn.Linear(hidden, out_dim), nn.Sigmoid())

    def forward(self, x):
        x_norm = x / norm_tensor
        h = self.stem(self.ff(x_norm))
        for blk in self.res:
            h = blk(h)
        return self.head(h)

# ─── FMM reference solver ─────────────────────────────────────────────────────
def compute_fmm(velocity_field, src_x, src_z, dx, dz):
    NX, NZ = velocity_field.shape

    phi = -np.ones((NZ, NX))
    # Source positions are specified to 0.001 km. Remove float32 storage
    # noise before rounding to the nearest grid node, with ties to even.
    ix = int(np.rint(round(float(src_x), 3) / dx))
    iz = int(np.rint(round(float(src_z), 3) / dz))
    ix  = np.clip(ix, 0, NX - 1)
    iz  = np.clip(iz, 0, NZ - 1)
    print(f"    FMM grid node (x, z): ({ix}, {iz})")
    phi[iz, ix] = 1.0

    T_fmm = skfmm.travel_time(phi, velocity_field.T, dx=[dz, dx])
    return T_fmm.T

# ─── PINN forward modeling + FMM comparison ───────────────────────────────────
print("\nForward modeling (PINN + FMM reference)...")

pinn_trav   = []
fmm_trav    = []
abs_errors  = []

metrics_rows = []

for s_idx, s_pos in enumerate(sources_t):
    sx, sz = sources_np[s_idx]
    print(f"  Source {s_idx+1}/{N_SOURCES}  (x={sx:.2f}, z={sz:.2f} km)")

    # ── PINN forward solve ────────────────────────────────────────────────
    net = MultiScalePINN(1).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    for step in range(args.forward_steps):
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(0, len(all_coords), (args.batch,))
        p   = all_coords[idx].clone().requires_grad_(True)
        r   = p - s_pos
        d   = torch.sqrt((r**2).sum(1, keepdim=True)) + epsilon
        tau = S_MIN + net(p) * (S_MAX - S_MIN)
        g   = torch.autograd.grad(tau, p, torch.ones_like(tau),
                                   create_graph=True)[0]
        rdg  = (r * g).sum(1, keepdim=True)
        gtsq = tau**2 + 2*tau*rdg + d**2*(g**2).sum(1, keepdim=True)
        v_p  = torch.from_numpy(
            griddata(grid_pts,
                     true_velocity_field.ravel(),
                     p.detach().cpu().numpy(),
                     method='nearest').astype(np.float32)
        ).unsqueeze(1).to(device)
        loss = torch.mean((gtsq * v_p**2 - 1.0)**2)
        loss.backward()
        opt.step()

    with torch.no_grad():
        r_all   = all_coords - s_pos
        d_all   = torch.sqrt((r_all**2).sum(1, keepdim=True)) + epsilon
        tau_all = S_MIN + net(all_coords) * (S_MAX - S_MIN)
        T_pinn  = (d_all * tau_all).cpu().numpy().reshape(NX, NZ)

    # ── FMM reference ─────────────────────────────────────────────────────
    T_fmm_grid = compute_fmm(true_velocity_field, sx, sz, DX, DZ)

    # ── metrics ───────────────────────────────────────────────────────────
    err   = np.abs(T_pinn - T_fmm_grid)
    mae   = err.mean()
    rmse  = np.sqrt((err**2).mean())
    maxae = err.max()
    rel   = np.linalg.norm(T_pinn - T_fmm_grid) / np.linalg.norm(T_fmm_grid) * 100

    metrics_rows.append((s_idx+1, sx, mae, rmse, maxae, rel))
    pinn_trav.append(T_pinn)
    fmm_trav.append(T_fmm_grid)
    abs_errors.append(err)
    print(f"    MAE={mae*1000:.3f} ms  RMSE={rmse*1000:.3f} ms  "
          f"MaxAE={maxae*1000:.3f} ms  Rel-L2={rel:.3f}%")

# ─── print metrics table ──────────────────────────────────────────────────────
print("\n" + "="*70)
print(f"{'Src':>3}  {'x (km)':>7}  {'MAE (ms)':>10}  "
      f"{'RMSE (ms)':>10}  {'MaxAE (ms)':>11}  {'Rel-L2 (%)':>11}")
print("-"*70)
for row in metrics_rows:
    s, x, mae, rmse, maxae, rel = row
    print(f"{s:>3}  {x:>7.3f}  {mae*1000:>10.3f}  "
          f"{rmse*1000:>10.3f}  {maxae*1000:>11.3f}  {rel:>11.4f}")
print("="*70)
all_mae  = np.mean([r[2] for r in metrics_rows])
all_rmse = np.mean([r[3] for r in metrics_rows])
all_rel  = np.mean([r[5] for r in metrics_rows])
print(f"{'Mean':>12}  {all_mae*1000:>10.3f}  "
      f"{all_rmse*1000:>10.3f}  {'':>11}  {all_rel:>11.4f}")
print("="*70)

if len(metrics_rows) != 5 or not np.isfinite(metrics_rows).all():
    raise ValueError("Missing source or non-finite forward metric")
if np.shape(pinn_trav) != (5, 70, 70) or np.shape(fmm_trav) != (5, 70, 70):
    raise ValueError("Unexpected traveltime grid")
if args.quick:
    print("PASS forward and FMM")
    raise SystemExit(0)

np.savez("forward.npz", pinn_sxz=np.asarray(pinn_trav), fmm_sxz=np.asarray(fmm_trav),
         sources_xz=sources_np, metrics=np.asarray(metrics_rows))

# ─── figure ───────────────────────────────────────────────────────────────────
print("\nGenerating Figure 5...")

N_SHOW = N_SOURCES
extent = [0, X_axis.max(), Z_axis.max(), 0]

err_max = max(e.max() for e in abs_errors) * 1000

fig, axes = plt.subplots(
    N_SHOW, 3,
    figsize=(10, 2.8 * N_SHOW),
    gridspec_kw={'wspace': 0.35, 'hspace': 0.45}
)
if N_SHOW == 1:
    axes = axes[np.newaxis, :]

# Velocity and error color maps.
cmap_V   = plt.cm.jet
cmap_err = plt.cm.Reds

for row in range(N_SHOW):
    s_idx = row
    sx, sz = sources_np[s_idx]
    T_p = pinn_trav[s_idx]
    T_f = fmm_trav[s_idx]
    E   = abs_errors[s_idx] * 1000   # ms

    # ── col 0: PINN traveltime contours ───────────────────────────────────
    ax = axes[row, 0]
    im = ax.imshow(true_velocity_field.T, extent=extent, origin='upper',
                   cmap=cmap_V, vmin=V_MIN, vmax=V_MAX, aspect='auto')

    # White traveltime contours.
    ax.contour(X_axis, Z_axis, T_p.T, levels=15, colors='white', linewidths=0.8)

    ax.scatter(sx, sz, c='yellow', s=80, marker='*',
               edgecolors='k', linewidths=0.4, zorder=5)

    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label('Velocity (km/s)', fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax.set_title(f'PINN  (Src {s_idx+1}, x={sx:.2f} km)', fontsize=9, pad=4)
    ax.set_xlabel('Position (km)')
    ax.set_ylabel('Depth (km)')

    # ── col 1: FMM reference contours ─────────────────────────────────────
    ax = axes[row, 1]
    im = ax.imshow(true_velocity_field.T, extent=extent, origin='upper',
                   cmap=cmap_V, vmin=V_MIN, vmax=V_MAX, aspect='auto')

    # White traveltime contours.
    ax.contour(X_axis, Z_axis, T_f.T, levels=15, colors='white', linewidths=0.8)

    ax.scatter(sx, sz, c='yellow', s=80, marker='*',
               edgecolors='k', linewidths=0.4, zorder=5)

    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label('Velocity (km/s)', fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax.set_title(f'FMM Reference  (Src {s_idx+1})', fontsize=9, pad=4)
    ax.set_xlabel('Position (km)')
    ax.set_ylabel('Depth (km)')

    # Column 3: absolute error in milliseconds.
    ax = axes[row, 2]
    im = ax.imshow(E.T, extent=extent, origin='upper',
                   cmap=cmap_err, vmin=0, vmax=err_max, aspect='auto')

    ax.scatter(sx, sz, c='blue', s=80, marker='*',
               edgecolors='w', linewidths=0.4, zorder=5)

    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label('|Error| (ms)', fontsize=7)
    cb.ax.tick_params(labelsize=7)

    mae_ms  = metrics_rows[s_idx][2] * 1000
    rmse_ms = metrics_rows[s_idx][3] * 1000
    ax.set_title(
        f'|T_PINN − T_FMM|  (Src {s_idx+1})\n'
        f'MAE={mae_ms:.3f} ms   RMSE={rmse_ms:.3f} ms',
        fontsize=8.5, pad=4
    )
    ax.set_xlabel('Position (km)')
    ax.set_ylabel('Depth (km)')

# ── overall title ─────────────────────────────────────────────────────────────
fig.suptitle(
    'Figure 5 — Forward Modeling Accuracy: PINN vs. FMM Reference\n'
    'OpenFWI Style-A model  |  5 surface sources  |  '
    'Col 1-2 Background: Velocity Field',
    fontsize=9.5, y=1.01
)

# ── shared legend ─────────────────────────────────────────────────────────────
from matplotlib.lines import Line2D
legend_els = [
    Line2D([0], [0], marker='*', color='w', markerfacecolor='yellow',
           markeredgecolor='k', markersize=8, label='Source'),
    Line2D([0], [0], color='white', lw=1, label='Traveltime Contours'),
]
axes[0, 0].legend(handles=legend_els, loc='lower right',
                   fontsize=7, framealpha=0.6)

plt.savefig('fig5_forward_modeling.pdf', bbox_inches='tight', dpi=300)
plt.savefig('fig5_forward_modeling.png', bbox_inches='tight', dpi=300)
print("Saved: fig5_forward_modeling.pdf / .png")
plt.close(fig)
