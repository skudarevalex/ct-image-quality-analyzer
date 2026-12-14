"""One-page visual report from the measured data."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle


def render(images, rows, output, repeats):
    navy, teal, grey = '#102b43', '#006f69', '#455f72'
    fig = plt.figure(figsize=(8.27, 11.69), facecolor='white')

    def label(x, y, text, size=10, color=navy, bold=False):
        fig.text(x, y, text, size=size, color=color, weight='bold' if bold else 'normal')

    def rule(y):
        fig.add_artist(Rectangle((.07, y), .86, .001, color='#ccdce0'))

    label(.07, .945, 'ALEXEY SKUDAREV     /     CT IMAGE QUALITY', 10, teal, True)
    label(.73, .945, 'SYNTHETIC STUDY', 9, grey, True)
    rule(.925)
    label(.07, .873, 'What does smoothing cost?', 24, navy, True)
    label(.07, .835, 'Lower noise can hide a loss of contrast in a small target.', 13, grey)
    for i, (image, name) in enumerate(zip(images, ['Unfiltered', 'Gaussian  σ = 0.8 px', 'Gaussian  σ = 1.6 px'])):
        left = .07 + i * .296
        label(left, .785, name, 10, navy, True)
        ax = fig.add_axes([left, .58, .268, .19])
        ax.imshow(image, cmap='gray', vmin=-60, vmax=100, interpolation='nearest')
        ax.add_patch(Circle((80, 64), 7, fill=False, color='#ffbc50', lw=1.1))
        ax.add_patch(Rectangle((53.5, 27.5), 20, 20, fill=False, ec='#43e3da', lw=1.1))
        ax.set_axis_off()
        label(left, .546, f"{rows[i]['noise_hu']:.1f} HU", 16, teal, True)
        label(left, .525, 'Background noise', 9, grey)
        label(left, .485, f"{rows[i]['recovery_pct']:.1f}%", 16, navy, True)
        label(left, .464, 'Small-target contrast recovery', 8.8, grey)
    label(.07, .424, 'First trial, fixed display range (−60 to 100 HU).  Circle = target.  Square = background.', 9, grey)
    rule(.4)
    label(.07, .363, f'Paired differences across {repeats} trials', 14, navy, True)
    label(.07, .331, 'Filter width', 10, grey, True)
    label(.3, .331, 'Noise change (HU)', 10, grey, True)
    label(.61, .331, 'Recovery change (pp)', 10, grey, True)
    for i, row in enumerate(rows[1:]):
        y = .3 - i * .03
        label(.07, y, f"σ = {row['sigma_px']} px")
        for x, key in zip([.3, .61], ['noise_hu', 'recovery_pct']):
            low, high = row[key + '_change_ci95']
            label(x, y, f"{row[key + '_change']:.1f}  [{low:.1f}, {high:.1f}]")
    label(.07, .236, 'Versus unfiltered. Brackets show 95% paired bootstrap intervals. pp = percentage points.', 9, grey)
    rule(.21)
    label(.07, .177, 'How to read this experiment', 12, teal, True)
    label(.07, .146, 'Each trial uses the same noisy input for all three conditions. Recovery compares the', 10)
    label(.07, .124, 'measured contrast of a 2 px radius insert with its known 60 HU contrast. Random noise', 10)
    label(.07, .102, 'can push the estimate above 100%. The larger insert provides visual context only.', 10)
    label(.07, .054, 'Simulation only. These measurements do not establish clinical detectability or dose reduction.', 9, grey)
    fig.savefig(output / 'report.pdf')
    fig.savefig(output / 'preview.png', dpi=110)
    plt.close(fig)
