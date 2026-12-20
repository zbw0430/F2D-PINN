# Experiment notes

## Model and geometry

Use the first velocity field of OpenFWI Style-A `model/model10.npy`. The expected file has shape (500, 1, 70, 70) and SHA-256
`7f2741efe73551a6bd7c8da6fc4d77ef3bd7e06df770165d0fb3ffefc598852a`.
The scripts read element [0, 0], transpose the spatial axes to (x, z) and convert m/s to km/s. The numerical experiments assign 0.1 km spacing along each axis, giving a 6.9 km square. They use the velocity extrema as bounds for network outputs. No seismic waveforms are needed.

Five sources lie at the surface, evenly spaced from x = 0.1 to 6.8 km. There are 100 surface channels and 50 channels along each vertical well. The well array includes the two lateral boundaries. The acquisition lists include the wellheads even where they coincide with surface channels.

| Wells | Channels per source | Time samples over five sources |
| ---: | ---: | ---: |
| 0 | 100 | 500 |
| 2 | 200 | 1000 |
| 4 | 300 | 1500 |
| 8 | 500 | 2500 |

## Numerical protocol

The scripts seed NumPy and PyTorch with 42. Each network has a fixed four-scale Fourier map (1, 5, 10, 20), 256 hidden units, four residual blocks and a bounded scalar output. The five forward networks train separately for 2,001 Adam updates each, starting at 0.001 with 1,000 sampled grid points. The fast marching reference initializes a sign change at the nearest grid node for each source. The source coordinates are specified to 0.001 km. Before selecting a grid node we round the stored coordinates to that precision and use nearest-even rounding on ties. The five zero-based horizontal indices are 1, 18, 34, 51 and 68. In particular, x = 3.45 km is halfway between indices 34 and 35. Removing float32 storage noise prevents a different tie decision across NumPy versions. This convention is consistent with the tabulated reference errors. The FMM reference is used only for evaluation.

The inverse problem uses 8,001 Adam updates starting at 0.0004. Every 200 updates, the sampler recomputes probabilities proportional to one plus the mean squared residual across sources. Each step draws 1,500 entries with replacement from 20,000 candidates. Positive normalized weights are learned by batch position and shared across sources. The data and physics terms sum over sources. The physics coefficient increases linearly to 0.01 over 2,000 updates. Gradient norms are clipped at 1.

The original four- and eight-well runs use different optimizer settings. The four-well script uses cosine learning-rate schedules, weight decay of 1e-5 in inversion and a 1,000-step reciprocity ramp. Its velocity-gradient diagnostic is computed on 500 separate points with `create_graph=False`, so this term does not backpropagate. The eight-well script uses constant learning rates, a fixed reciprocity coefficient of 5 and a differentiable squared-gradient penalty. These differences matter when interpreting the comparison.

The zero- and two-well options extend the eight-well script by changing the receiver list. They provide a common training protocol for these geometries. The historical zero- and two-well training files, trained checkpoints and independent baseline implementations are outside this release. Exact recovery of historical metrics is unverified. Floating-point results can also vary with hardware and package versions.

## Reading results

- `forward.npz` stores PINN and fast marching fields in seconds ordered by (source, x, z), the source coordinates in km and rows of source number, source x, MAE, RMSE, maximum absolute error and relative L2 error. The three time errors are stored in seconds and printed in milliseconds. Relative L2 is a percentage.
- Inversion NPZ files store `velocity_xz`, `reference_xz`, `receivers_xz`, `mae`, `shallow_mae`, `deep_mae` and `ssim`. Velocities and errors are in km/s. The shallow mask includes the first four depth levels (z < 0.4 km). The remaining 66 levels include z = 0.4 km. SSIM uses the reference velocity range.
- Each inversion image displays the reference field, the estimate and absolute error. The display saturates at 0.4 km/s. The numerical metrics use uncapped values.
