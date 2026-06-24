import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
# 引入计算 SSIM 的库
from skimage.metrics import structural_similarity as ssim

# ========== 1. 环境设置 ==========
torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ========== 2. 数据加载 ==========
print("Step 1: Preparing model and domain...")
try:
    fwi_data = np.load('./model10.npy')
except FileNotFoundError:
    print("  model10.npy not found, generating dummy model...")
    xx, zz = np.meshgrid(np.linspace(0, 1, 70), np.linspace(0, 1, 70))
    dummy_vel = 1.8 + 1.5 * zz
    dummy_vel[25:45, 15:55] += 0.7
    fwi_data = dummy_vel.reshape(1, 1, 70, 70)

raw_field = fwi_data[0, 0, :, :].T
true_velocity_field = raw_field if np.max(raw_field) < 10 else raw_field / 1000.0
true_velocity_field = true_velocity_field.astype(np.float32)

NX, NZ  = true_velocity_field.shape
DX, DZ  = 0.1, 0.1
X_axis  = np.arange(0, NX * DX, DX, dtype=np.float32)
Z_axis  = np.arange(0, NZ * DZ, DZ, dtype=np.float32)
V_MIN, V_MAX = float(true_velocity_field.min()), float(true_velocity_field.max())
S_MIN, S_MAX = 1.0 / V_MAX, 1.0 / V_MIN

norm_tensor = torch.tensor([X_axis.max(), Z_axis.max()], device=device, dtype=torch.float32)
epsilon     = torch.tensor(1e-8, device=device, dtype=torch.float32)

# 全局网格
grid_x, grid_z = np.meshgrid(X_axis, Z_axis, indexing='ij')
grid_pts   = np.vstack([grid_x.ravel(), grid_z.ravel()]).T.astype(np.float32)
all_coords = torch.from_numpy(grid_pts).to(device)
print(f"  Domain: {NX}x{NZ} grid, V=[{V_MIN:.3f}, {V_MAX:.3f}] km/s")


# ========== 3. 观测系统：地表 + 4 口井 ==========
print("Step 2: Setting up observation system (Surface + 4 Wells)...")

N_SOURCES = 5
src_x = np.linspace(0.1, X_axis.max() - 0.1, N_SOURCES, dtype=np.float32)
sources_np     = np.stack([src_x, np.zeros(N_SOURCES, dtype=np.float32)], axis=1)
sources_t_list = [torch.from_numpy(sources_np[i]).to(device) for i in range(N_SOURCES)]

# 4 口井：左边界、1/3处、2/3处、右边界
N_WELLS          = 4
well_x_locations = np.array([
    0.0,
    X_axis.max() / 3.0,
    2.0 * X_axis.max() / 3.0,
    X_axis.max()
], dtype=np.float32)
N_WELL_REC = 50
z_pts = np.linspace(0, Z_axis.max(), N_WELL_REC, dtype=np.float32)

# 地表接收器
N_SURF_REC   = 100
surf_rec     = np.stack([
    np.linspace(0, X_axis.max(), N_SURF_REC, dtype=np.float32),
    np.zeros(N_SURF_REC, dtype=np.float32)
], axis=1)

# 4 口井接收器
wells_list = [
    np.stack([np.full(N_WELL_REC, wx, dtype=np.float32), z_pts], axis=1)
    for wx in well_x_locations
]

receivers_np = np.concatenate([surf_rec] + wells_list, axis=0)
rec_coords   = torch.from_numpy(receivers_np).to(device)
N_REC        = len(receivers_np)

print(f"  {N_SOURCES} sources | {N_WELLS} wells (x={well_x_locations.round(2)}) | "
      f"{N_SURF_REC} surface + {N_WELLS*N_WELL_REC} well = {N_REC} total receivers")


# ========== 4. 网络架构：多尺度 Fourier + 残差块 ==========
class MultiScaleFourierMapping(nn.Module):
    def __init__(self, input_dim=2, map_size=64, scales=(1.0, 5.0, 10.0, 20.0)):
        super().__init__()
        self.scales = scales
        for i, s in enumerate(scales):
            self.register_buffer(f'B_{i}', torch.randn(input_dim, map_size) * s)

    def forward(self, x):
        x_norm = x / norm_tensor
        feats  = []
        for i in range(len(self.scales)):
            B  = getattr(self, f'B_{i}').to(x.device)
            xp = x_norm @ B
            feats += [torch.sin(xp), torch.cos(xp)]
        return torch.cat(feats, dim=-1)

    @property
    def out_dim(self):
        return 64 * 2 * len(self.scales)


class ResBlock(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, h))
        self.act = nn.Tanh()

    def forward(self, x):
        return self.act(x + self.net(x))


class MultiScalePINN(nn.Module):
    def __init__(self, out_dim=1, hidden=256, n_res=4):
        super().__init__()
        self.ff   = MultiScaleFourierMapping(scales=(1.0, 5.0, 10.0, 20.0))
        self.stem = nn.Sequential(nn.Linear(self.ff.out_dim, hidden), nn.Tanh())
        self.res  = nn.ModuleList([ResBlock(hidden) for _ in range(n_res)])
        self.head = nn.Sequential(nn.Linear(hidden, out_dim), nn.Sigmoid())

    def forward(self, x):
        h = self.stem(self.ff(x))
        for blk in self.res:
            h = blk(h)
        return self.head(h)


# ========== 5. 自适应配点采样器（RAR）==========
class AdaptiveCollocationSampler:
    def __init__(self, N_pool=20000, N_sample=1500, refresh_every=200):
        self.N_pool        = N_pool
        self.N_sample      = N_sample
        self.refresh_every = refresh_every
        pool_np      = (np.random.rand(N_pool, 2).astype(np.float32) *
                        np.array([X_axis.max(), Z_axis.max()], dtype=np.float32))
        self.pool    = torch.from_numpy(pool_np).to(device)
        self.weights = torch.ones(N_pool, device=device)

    @torch.no_grad()
    def update_weights(self, vel_model, tau_nets, sources_list, epoch):
        if epoch % self.refresh_every != 0:
            return
        p          = self.pool.clone().requires_grad_(True)
        total_res  = torch.zeros(self.N_pool, device=device)

        for si, s_pos in enumerate(sources_list):
            r_vec  = p - s_pos
            r_dist = torch.sqrt((r_vec**2).sum(1, keepdim=True)) + epsilon
            with torch.enable_grad():
                tau   = S_MIN + tau_nets[si](p) * (S_MAX - S_MIN)
                g_tau = torch.autograd.grad(
                    tau, p, torch.ones_like(tau), create_graph=False)[0]
            v_p   = V_MIN + vel_model(p) * (V_MAX - V_MIN)
            rdg   = (r_vec * g_tau).sum(1, keepdim=True)
            gtsq  = (tau**2 + 2*tau*rdg +
                     r_dist**2 * (g_tau**2).sum(1, keepdim=True))
            res   = ((gtsq * v_p**2 - 1.0)**2).squeeze().detach()
            total_res += res

        self.weights = total_res / N_SOURCES + 1.0

    def sample(self):
        idx = torch.multinomial(self.weights, self.N_sample, replacement=True)
        return self.pool[idx].clone()


# ========== 6. 自适应损失权重（SA-PINN）==========
class SelfAdaptiveWeights(nn.Module):
    def __init__(self, N):
        super().__init__()
        self.log_w = nn.Parameter(torch.zeros(N, device=device))

    def forward(self):
        w = torch.nn.functional.softplus(self.log_w)
        return w / (w.mean() + 1e-8)


# ========== 7. 互易性正则化 ==========
def reciprocity_loss(tau_nets, sources_list):
    loss  = torch.tensor(0.0, device=device)
    count = 0
    n     = len(sources_list)
    for i in range(n):
        for j in range(i + 1, n):
            si = sources_list[i].unsqueeze(0)
            sj = sources_list[j].unsqueeze(0)

            dist_ij   = torch.sqrt(((sj - sources_list[i])**2).sum() + epsilon)
            tau_i_j   = S_MIN + tau_nets[i](sj) * (S_MAX - S_MIN)
            T_i_at_j  = dist_ij * tau_i_j

            dist_ji   = torch.sqrt(((si - sources_list[j])**2).sum() + epsilon)
            tau_j_i   = S_MIN + tau_nets[j](si) * (S_MAX - S_MIN)
            T_j_at_i  = dist_ji * tau_j_i

            loss  = loss + (T_i_at_j - T_j_at_i)**2
            count += 1
    return loss / max(count, 1)


# ========== 8. 正演（生成观测走时）==========
print(f"\nStep 3: Forward modeling for {N_SOURCES} sources...")
all_obs_times = []

for s_idx, s_pos in enumerate(sources_t_list):
    if device.type == 'cuda':
        torch.cuda.synchronize(); torch.cuda.empty_cache()

    fwd_net = MultiScalePINN(1).to(device)
    opt_fwd = torch.optim.Adam(fwd_net.parameters(), lr=1e-3)
    sch_fwd = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fwd, T_max=2000, eta_min=1e-5)

    for i in range(2001):
        opt_fwd.zero_grad(set_to_none=True)
        idx   = torch.randint(0, len(all_coords), (1000,))
        p     = all_coords[idx].clone().requires_grad_(True)
        r     = p - s_pos
        dist  = torch.sqrt((r**2).sum(1, keepdim=True)) + epsilon
        tau   = S_MIN + fwd_net(p) * (S_MAX - S_MIN)
        g_tau = torch.autograd.grad(tau, p, torch.ones_like(tau), create_graph=True)[0]
        gtsq  = (tau**2 + 2*tau*(r*g_tau).sum(1, keepdim=True) +
                 dist**2 * (g_tau**2).sum(1, keepdim=True))
        v_p   = torch.from_numpy(
            griddata(grid_pts, true_velocity_field.ravel(),
                     p.detach().cpu().numpy(), method='nearest').astype(np.float32)
        ).unsqueeze(1).to(device)
        torch.mean((gtsq * v_p**2 - 1.0)**2).backward()
        opt_fwd.step(); sch_fwd.step()

    with torch.no_grad():
        dr = torch.sqrt(((rec_coords - s_pos)**2).sum(1, keepdim=True)) + epsilon
        all_obs_times.append(dr * (S_MIN + fwd_net(rec_coords) * (S_MAX - S_MIN)))
    print(f"  Source {s_idx+1}/{N_SOURCES} done.")


# ========== 9. 反演（融合4项改进）==========
print(f"\nStep 4: Inversion (MultiScale-FF + RAR + SA-PINN + Reciprocity)...")
if device.type == 'cuda':
    torch.cuda.synchronize(); torch.cuda.empty_cache()

vel_model = MultiScalePINN(1, hidden=256, n_res=4).to(device)
tau_nets  = [MultiScalePINN(1, hidden=256, n_res=4).to(device) for _ in range(N_SOURCES)]

N_COLL      = 1500
rar_sampler = AdaptiveCollocationSampler(N_pool=20000, N_sample=N_COLL, refresh_every=200)
sa_weights  = SelfAdaptiveWeights(N_COLL).to(device)

all_params  = (list(vel_model.parameters()) +
               [p for tn in tau_nets for p in tn.parameters()] +
               list(sa_weights.parameters()))
optimizer   = torch.optim.Adam(all_params, lr=4e-4, weight_decay=1e-5)
scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8001, eta_min=1e-5)

EPOCHS = 8001
for epoch in range(EPOCHS):
    optimizer.zero_grad(set_to_none=True)

    rar_sampler.update_weights(vel_model, tau_nets, sources_t_list, epoch)
    p_c = rar_sampler.sample().requires_grad_(True)
    w = sa_weights()

    loss_data  = torch.zeros(1, device=device)
    loss_phys  = torch.zeros(1, device=device)

    v_pred = V_MIN + vel_model(p_c) * (V_MAX - V_MIN)

    for s_idx, s_pos in enumerate(sources_t_list):
        # --- 数据损失 ---
        r_obs  = rec_coords - s_pos
        d_obs  = torch.sqrt((r_obs**2).sum(1, keepdim=True)) + epsilon
        t_pred = d_obs * (S_MIN + tau_nets[s_idx](rec_coords) * (S_MAX - S_MIN))
        loss_data = loss_data + torch.mean((t_pred - all_obs_times[s_idx])**2)

        # --- 物理损失 ---
        r_c   = p_c - s_pos
        d_c   = torch.sqrt((r_c**2).sum(1, keepdim=True)) + epsilon
        tau_c = S_MIN + tau_nets[s_idx](p_c) * (S_MAX - S_MIN)
        g_tau = torch.autograd.grad(
            tau_c, p_c, torch.ones_like(tau_c), create_graph=True)[0]
        rdg   = (r_c * g_tau).sum(1, keepdim=True)
        gtsq  = tau_c**2 + 2*tau_c*rdg + d_c**2*(g_tau**2).sum(1, keepdim=True)
        per_point = (gtsq * v_pred**2 - 1.0)**2 * w.unsqueeze(1)
        loss_phys = loss_phys + per_point.mean()

    loss_recip = reciprocity_loss(tau_nets, sources_t_list)

    p_tv        = (torch.rand(500, 2, device=device) * norm_tensor).requires_grad_(True)
    v_tv        = V_MIN + vel_model(p_tv) * (V_MAX - V_MIN)
    g_tv        = torch.autograd.grad(v_tv, p_tv,
                                      torch.ones_like(v_tv),
                                      create_graph=False)[0]
    loss_smooth = torch.mean(g_tv**2)

    phys_w  = 1e-2 * min(1.0, epoch / 2000.0)
    recip_w = 5.0  * min(1.0, epoch / 1000.0)

    total_loss = (30.0   * loss_data  +
                  phys_w * loss_phys  +
                  recip_w* loss_recip +
                  1e-5   * loss_smooth)
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
    optimizer.step()
    scheduler.step()

    if epoch % 1000 == 0:
        print(f"Epoch {epoch:5d} | Data={loss_data.item():.3e} "
              f"Phys={loss_phys.item():.3e} "
              f"Recip={loss_recip.item():.3e} "
              f"Smooth={loss_smooth.item():.3e}")


# ========== 10. 可视化与指标计算 ==========
print("\nStep 5: Visualizing results and calculating metrics...")
with torch.no_grad():
    v_inv = (V_MIN + vel_model(all_coords) * (V_MAX - V_MIN)).cpu().numpy().reshape(NX, NZ)

# ─── 核心指标计算 ───
mae_total = np.mean(np.abs(v_inv - true_velocity_field))
shallow_mask = Z_axis < 0.4
deep_mask = Z_axis >= 0.4
mae_shallow = np.mean(np.abs(v_inv[:, shallow_mask] - true_velocity_field[:, shallow_mask]))
mae_deep = np.mean(np.abs(v_inv[:, deep_mask] - true_velocity_field[:, deep_mask]))
ssim_val = ssim(true_velocity_field, v_inv, data_range=V_MAX - V_MIN)

# ─── 打印控制台表格 ───
print("\n" + "="*85)
print(f"{'观测系统 (Observation System)':<25} | {'总 MAE (km/s)':<13} | {'浅部 MAE (z<0.4km)':<18} | {'深部 MAE (z>=0.4km)':<18} | {'SSIM':<8}")
print("-"*85)
print(f"{'Surface + 4-Well Receivers':<25} | {mae_total:<13.5f} | {mae_shallow:<18.5f} | {mae_deep:<18.5f} | {ssim_val:<8.4f}")
print("="*85 + "\n")

# ─── 可视化对齐 ───
err      = np.abs(v_inv - true_velocity_field)
plot_ext = [0, X_axis.max(), Z_axis.max(), 0]

fig, axes = plt.subplots(1, 3, figsize=(20, 6), dpi=100)

im0 = axes[0].imshow(true_velocity_field.T, extent=plot_ext, cmap='jet', aspect='equal', vmin=V_MIN, vmax=V_MAX)
for sp in sources_np:
    axes[0].scatter(sp[0], sp[1], c='yellow', s=120, marker='*', edgecolors='k', zorder=5)
axes[0].set_title("True Velocity Model")
fig.colorbar(im0, ax=axes[0])

im1 = axes[1].imshow(v_inv.T, extent=plot_ext, cmap='jet', aspect='equal', vmin=V_MIN, vmax=V_MAX)
# 【修改1】所有接收器（包含4口井）的颜色都统一改为白色
axes[1].scatter(receivers_np[:,0], receivers_np[:,1], c='white', s=2, alpha=0.4)
axes[1].set_title(f"Inverted Velocity")
fig.colorbar(im1, ax=axes[1])

# 【修改2】强制固定同一误差刻度（vmin=0, vmax=0.4），使得不同观测系统之间的误差深度直接可比
im2 = axes[2].imshow(err.T, extent=plot_ext, cmap='Reds', aspect='equal', vmin=0, vmax=0.4)
axes[2].set_title(f"Absolute Error")
fig.colorbar(im2, ax=axes[2])

for ax in axes:
    ax.set_xlabel("Position (km)")
    ax.set_ylabel("Depth (km)")

plt.tight_layout()
plt.savefig("sur_4well_improved.png", dpi=300)
print("Saved: sur_4well_improved.png")
plt.show()