from magpy import frob
import torch
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as ticker

data = torch.load("data.pt")

diff = data["result"] - data["reference"]

errors = torch.linalg.norm(diff, ord="fro", dim=(1,2))[:6]

dt_values = 0.5**data["range"].numpy()[:6]

slope, intercept = np.polyfit(np.log(dt_values), np.log(errors), 1)
print(slope)


plt.figure(figsize=(6, 5))
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})

plt.loglog(dt_values, errors.numpy(), 'o-', markersize=8)
ax = plt.gca()

ax.xaxis.set_major_locator(ticker.LogLocator(base=2.0, numticks=12))

ax.xaxis.set_major_formatter(ticker.LogFormatterMathtext(base=2.0))

# ax.set_xlim(dt_values.min() * 0.5, dt_values.max() * 2.0)

# Optional: Add minor ticks (the small lines) between the powers of 10
ax.xaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs='auto', numticks=12))

plt.xlabel(r'Step Size $h$', fontsize=12)
# plt.xticks(dt_values, labels=[f'{x:.3f}' for x in dt_values])
plt.ylabel(r'Global Error $E(h)$', fontsize=12)
plt.title(r'Convergence Analysis', fontsize=14)
plt.grid(True, which='both', ls='-', alpha=0.5)
plt.savefig("convergence_plot.pdf", bbox_inches='tight')
plt.show()
