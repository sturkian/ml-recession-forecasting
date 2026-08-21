"""
Part 4: Asset Performance Across Recession Phases
Run directly: python run_part4.py
Generates: recession_asset_heatmap_etf.png, recession_asset_heatmap_preETF.png,
           late_recession_equity_effect.png, ml_prob_vs_spy_returns.png
"""
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pickle
import warnings
warnings.filterwarnings('ignore')

BASE = r'C:/Users/shahp/AA/ML4/Jupyter Notebook Module 5 - April2021'

# ── 1. Recession definitions (ASCII only) ─────────────────────────────────────
RECESSIONS = [
    ("1973-11-01", "1975-03-01", "1973-75 Oil Crisis"),
    ("1980-01-01", "1980-07-01", "1980 Recession"),
    ("1981-07-01", "1982-11-01", "1981-82 Recession"),
    ("1990-07-01", "1991-03-01", "1990-91 Recession"),
    ("2001-03-01", "2001-11-01", "2001 Dot-com"),
    ("2007-12-01", "2009-06-01", "2007-09 GFC"),
    ("2020-02-01", "2020-04-01", "2020 COVID-19"),
]

def split_recession(start, end):
    months = pd.date_range(start, end, freq='MS')
    mid = len(months) // 2
    return (months[0], months[mid - 1]), (months[mid], months[-1])

print("Recession phases:")
print(f"{'Name':<25} {'Months':>7}  {'Early':>16}  {'Late':>16}")
print("-" * 70)
for s, e, name in RECESSIONS:
    months = pd.date_range(s, e, freq='MS')
    early, late = split_recession(s, e)
    print(f"{name:<25} {len(months):>7}  "
          f"{early[0].strftime('%b %Y')}-{early[1].strftime('%b %Y'):>9}  "
          f"{late[0].strftime('%b %Y')}-{late[1].strftime('%b %Y'):>9}")

# ── 2. Asset universe ─────────────────────────────────────────────────────────
ASSETS = {
    'SPY':  ('S&P 500',           'Equity'),
    'XLY':  ('Cons. Discret.',    'Sector'),
    'XLP':  ('Cons. Staples',     'Sector'),
    'XLE':  ('Energy',            'Sector'),
    'XLF':  ('Financials',        'Sector'),
    'XLV':  ('Health Care',       'Sector'),
    'XLI':  ('Industrials',       'Sector'),
    'XLB':  ('Materials',         'Sector'),
    'XLK':  ('Technology',        'Sector'),
    'XLU':  ('Utilities',         'Sector'),
    'SHY':  ('Tsy 1-3yr',        'Fixed Income'),
    'IEF':  ('Tsy 7-10yr',       'Fixed Income'),
    'TLT':  ('Tsy 20yr+',        'Fixed Income'),
    'TIP':  ('TIPS',              'Fixed Income'),
    'HYG':  ('High Yield',        'Fixed Income'),
    'LQD':  ('Corp IG',           'Fixed Income'),
    'GLD':  ('Gold',              'Commodity'),
    'USO':  ('WTI Oil',           'Commodity'),
    'GDX':  ('Gold Miners',       'Commodity'),
    'DBB':  ('Base Metals',       'Commodity'),
}

# ── 3. Download data ──────────────────────────────────────────────────────────
print("\nDownloading ETF prices...")
tickers = list(ASSETS.keys())
raw = yf.download(tickers, start="1972-01-01", end="2025-12-31",
                  auto_adjust=True, progress=False)
prices_etf = raw['Close'].resample('MS').last()
print(f"  ETFs: {prices_etf.index[0].date()} to {prices_etf.index[-1].date()}")

print("Downloading proxies (^GSPC, GC=F, CL=F, ^TNX)...")
raw_proxy = yf.download(['^GSPC','GC=F','CL=F','^TNX'],
                        start="1972-01-01", end="2025-12-31",
                        auto_adjust=True, progress=False)
prices_proxy = raw_proxy['Close'].resample('MS').last()
prices_proxy.columns = ['CLF','GCF','GSPC','TNX']

# 10yr Treasury total return proxy (duration approx.)
tny = prices_proxy['TNX'] / 100
duration = 8.0
tny_ret = tny.shift(1) / 12 - duration * tny.diff()
tny_ret.name = 'TNX_TR'
print("  Proxies done.")

# ── 4. Compute phase returns ──────────────────────────────────────────────────
def phase_return(series, start, end):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    sub = series.dropna()
    sub = sub[(sub.index >= s) & (sub.index <= e)]
    if len(sub) < 2:
        return np.nan
    return float(sub.iloc[-1] / sub.iloc[0]) - 1

KEY_PHASES = ['Pre (-6m)', 'Early', 'Late', 'Post (+6m)']

records = []
for rs, re, name in RECESSIONS:
    early, late = split_recession(rs, re)
    months = pd.date_range(rs, re, freq='MS')
    pre_s  = (pd.Timestamp(rs) - pd.DateOffset(months=6)).strftime('%Y-%m-%d')
    post_e = (pd.Timestamp(re) + pd.DateOffset(months=6)).strftime('%Y-%m-%d')

    phases = {
        'Pre (-6m)':  (pre_s, rs),
        'Early':      (early[0].strftime('%Y-%m-%d'), early[1].strftime('%Y-%m-%d')),
        'Late':       (late[0].strftime('%Y-%m-%d'),  late[1].strftime('%Y-%m-%d')),
        'Post (+6m)': (re, post_e),
    }

    for ph, (ps, pe) in phases.items():
        row = {'Recession': name, 'Phase': ph, 'Months': len(months)}
        for tk in ASSETS:
            if tk in prices_etf.columns:
                row[tk] = phase_return(prices_etf[tk], ps, pe)
        for tk in ['GSPC','GCF','CLF']:
            if tk in prices_proxy.columns:
                row[tk] = phase_return(prices_proxy[tk], ps, pe)
        row['TNX_TR'] = phase_return(tny_ret, ps, pe)
        records.append(row)

df = pd.DataFrame(records)
print(f"\nReturn table: {df.shape[0]} rows x {df.shape[1]} cols")

# ── 5. ETF-era heatmap ────────────────────────────────────────────────────────
ETF_RECS = ['2001 Dot-com', '2007-09 GFC', '2020 COVID-19']

display_assets = [
    ('SPY', 'S&P 500'),
    ('XLY', 'Cons. Disc.'),
    ('XLK', 'Technology'),
    ('XLF', 'Financials'),
    ('XLI', 'Industrials'),
    ('XLB', 'Materials'),
    ('XLE', 'Energy'),
    ('XLV', 'Health Care'),
    ('XLP', 'Cons. Staples'),
    ('XLU', 'Utilities'),
    ('LQD', 'Corp IG'),
    ('HYG', 'High Yield'),
    ('SHY', 'Tsy 1-3yr'),
    ('IEF', 'Tsy 7-10yr'),
    ('TLT', 'Tsy 20yr+'),
    ('TIP', 'TIPS'),
    ('GLD', 'Gold'),
    ('GDX', 'Gold Miners'),
    ('USO', 'WTI Oil'),
    ('DBB', 'Base Metals'),
]
tickers_plot = [t for t, _ in display_assets]
labels_plot  = [l for _, l in display_assets]

fig, axes = plt.subplots(len(ETF_RECS), 1, figsize=(16, 4.5 * len(ETF_RECS)))
norm = mcolors.TwoSlopeNorm(vmin=-25, vcenter=0, vmax=25)

for ax, rec in zip(axes, ETF_RECS):
    sub = df[df['Recession'] == rec].set_index('Phase').reindex(KEY_PHASES)
    mat = np.full((len(KEY_PHASES), len(tickers_plot)), np.nan)
    for i, ph in enumerate(KEY_PHASES):
        for j, tk in enumerate(tickers_plot):
            if tk in sub.columns and ph in sub.index:
                v = sub.loc[ph, tk]
                if pd.notna(v):
                    mat[i, j] = v * 100

    im = ax.imshow(mat, cmap=plt.cm.RdYlGn, norm=norm, aspect='auto')
    for i in range(len(KEY_PHASES)):
        for j in range(len(tickers_plot)):
            v = mat[i, j]
            if not np.isnan(v):
                tc = 'white' if abs(v) > 14 else 'black'
                ax.text(j, i, f'{v:+.1f}%', ha='center', va='center',
                        fontsize=7.5, color=tc, fontweight='bold')
            else:
                ax.text(j, i, 'n/a', ha='center', va='center',
                        fontsize=7, color='#AAAAAA')

    ax.set_xticks(range(len(labels_plot)))
    ax.set_xticklabels(labels_plot, rotation=35, ha='right', fontsize=9)
    ax.set_yticks(range(len(KEY_PHASES)))
    ax.set_yticklabels(KEY_PHASES, fontsize=10)
    for sep in [10, 16]:
        ax.axvline(sep - 0.5, color='#555', lw=1.5, ls='--', alpha=0.5)
    for idx, lbl in {0: 'Equity/Sector', 10: 'Fixed Income', 16: 'Commodity'}.items():
        ax.text(idx + 0.1, -0.85, lbl, fontsize=8, color='#333',
                transform=ax.get_xaxis_transform(), fontweight='bold')
    ax.set_title(rec, fontsize=13, fontweight='bold', pad=10)

plt.colorbar(im, ax=axes, orientation='vertical', fraction=0.015, pad=0.01,
             label='Cumulative Return (%)')
fig.suptitle('Asset Performance Across Recession Phases -- ETF Era (2001-2020)\n'
             'Red = negative  |  Green = positive  |  n/a = not yet trading',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(BASE + '/recession_asset_heatmap_etf.png', dpi=140, bbox_inches='tight')
plt.close()
print("Saved: recession_asset_heatmap_etf.png")

# ── 6. Pre-ETF heatmap ────────────────────────────────────────────────────────
PRE_ETF_RECS = ['1973-75 Oil Crisis', '1980 Recession', '1981-82 Recession', '1990-91 Recession']
proxy_display = [('GSPC','S&P 500'), ('TNX_TR','10yr Tsy TR'), ('GCF','Gold'), ('CLF','WTI Oil')]
p_tickers = [t for t, _ in proxy_display]
p_labels  = [l for _, l in proxy_display]

fig2, axes2 = plt.subplots(2, 2, figsize=(14, 9))
axes2_flat = axes2.flatten()
norm2 = mcolors.TwoSlopeNorm(vmin=-40, vcenter=0, vmax=40)

for ax, rec in zip(axes2_flat, PRE_ETF_RECS):
    sub = df[df['Recession'] == rec].set_index('Phase').reindex(KEY_PHASES)
    mat2 = np.full((len(KEY_PHASES), len(p_tickers)), np.nan)
    for i, ph in enumerate(KEY_PHASES):
        for j, tk in enumerate(p_tickers):
            if tk in sub.columns and ph in sub.index:
                v = sub.loc[ph, tk]
                if pd.notna(v):
                    mat2[i, j] = v * 100

    im2 = ax.imshow(mat2, cmap=plt.cm.RdYlGn, norm=norm2, aspect='auto')
    for i in range(len(KEY_PHASES)):
        for j in range(len(p_tickers)):
            v = mat2[i, j]
            if not np.isnan(v):
                tc = 'white' if abs(v) > 22 else 'black'
                ax.text(j, i, f'{v:+.1f}%', ha='center', va='center',
                        fontsize=10, color=tc, fontweight='bold')
            else:
                ax.text(j, i, 'n/a', ha='center', va='center',
                        fontsize=9, color='#AAAAAA')

    ax.set_xticks(range(len(p_labels)))
    ax.set_xticklabels(p_labels, fontsize=10)
    ax.set_yticks(range(len(KEY_PHASES)))
    ax.set_yticklabels(KEY_PHASES, fontsize=10)
    ax.set_title(rec, fontsize=11, fontweight='bold', pad=8)

plt.colorbar(im2, ax=axes2_flat, orientation='vertical', fraction=0.015, pad=0.01,
             label='Cumulative Return (%)')
fig2.suptitle('Asset Performance Across Recession Phases -- Pre-ETF Era (1973-1991)\n'
              'S&P 500, 10yr Treasury TR (approx.), Gold, WTI Oil',
              fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(BASE + '/recession_asset_heatmap_preETF.png', dpi=140, bbox_inches='tight')
plt.close()
print("Saved: recession_asset_heatmap_preETF.png")

# ── 7. Late-recession equity effect bar chart ─────────────────────────────────
groups = {
    'Risky (SPY+Cyclicals+HY)': ['SPY','XLY','XLK','XLF','XLI','XLB','XLE','HYG'],
    'Defensives':               ['XLV','XLP','XLU'],
    'Long Bonds (IEF+TLT)':    ['IEF','TLT'],
    'Gold':                     ['GLD'],
}
colors_g = ['#E53935','#43A047','#1565C0','#FFD600']

def avg_phase(phase, tks):
    sub = df[df['Phase'] == phase]
    vals = [v for tk in tks if tk in sub.columns
            for v in sub[tk].dropna().tolist()]
    return np.mean(vals) * 100 if vals else np.nan

fig3, ax3 = plt.subplots(figsize=(12, 6))
x = np.arange(len(KEY_PHASES))
w = 0.2

for i, (gname, gtks) in enumerate(groups.items()):
    avgs = [avg_phase(ph, gtks) for ph in KEY_PHASES]
    bars = ax3.bar(x + (i - 1.5) * w, avgs, w, label=gname,
                   color=colors_g[i], alpha=0.87, edgecolor='white', lw=0.8)
    for bar, val in zip(bars, avgs):
        if not np.isnan(val):
            yoff = 0.4 if val >= 0 else -1.8
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + yoff,
                     f'{val:+.1f}%', ha='center', fontsize=8,
                     color=colors_g[i], fontweight='bold')

ax3.axhline(0, color='black', lw=0.8)
ax3.set_xticks(x)
ax3.set_xticklabels(KEY_PHASES, fontsize=12)
ax3.set_ylabel('Avg Cumulative Return (%)', fontsize=11)
ax3.set_title('Average Asset Group Returns by Recession Phase\n'
              '(2001 Dot-com, 2007-09 GFC, 2020 COVID -- ETF era)',
              fontsize=12, fontweight='bold')
ax3.legend(fontsize=9, loc='lower right')
ax3.spines[['top','right']].set_visible(False)
ax3.grid(axis='y', alpha=0.3)

# Annotate late-recession effect
late_risky = avg_phase('Late', groups['Risky (SPY+Cyclicals+HY)'])
ax3.annotate('Late-recession\nforward-looking\neffect',
             xy=(-1.5*w + x[KEY_PHASES.index('Late')], late_risky),
             xytext=(-1.5*w + x[KEY_PHASES.index('Late')] - 0.6, late_risky + 8),
             fontsize=9, color='#E53935', fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='#E53935', lw=1.5))

plt.tight_layout()
plt.savefig(BASE + '/late_recession_equity_effect.png', dpi=140, bbox_inches='tight')
plt.close()
print("Saved: late_recession_equity_effect.png")

# ── 8. ML prob vs SPY returns ─────────────────────────────────────────────────
with open(BASE + '/oos_results.pkl', 'rb') as f:
    res = pickle.load(f)

dates_ml = pd.Series(pd.to_datetime(res['dates']))
rf_prob  = pd.Series(np.array(res['results']['RF']['y_prob'], dtype=float),
                     index=dates_ml)
spy_ret  = prices_etf['SPY'].pct_change()

NBER_SHADING = [
    (pd.Timestamp("2001-03-01"), pd.Timestamp("2001-11-01")),
    (pd.Timestamp("2007-12-01"), pd.Timestamp("2009-06-01")),
    (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-01")),
]

fig4, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
plot_start = pd.Timestamp('1998-01-01')

rf_plot = rf_prob[rf_prob.index >= plot_start]
# Plot first so axis unit is datetime before axvspan
ax_top.plot(rf_plot.index, rf_plot.values * 100, color='#1565C0', lw=1.8,
            label='RF Recession Probability (h=0)')
for s, e in NBER_SHADING:
    ax_top.axvspan(s, e, color='#FFCDD2', alpha=0.5, zorder=0)
    ax_bot.axvspan(s, e, color='#FFCDD2', alpha=0.5, zorder=0)
ax_top.axhline(30, color='#C62828', lw=1, ls=':', alpha=0.7)
ax_top.set_ylabel('Recession Probability (%)', fontsize=11)
ax_top.set_ylim(-2, 105)
ax_top.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0f}%'))
ax_top.legend(fontsize=10)
ax_top.spines[['top','right']].set_visible(False)
ax_top.grid(axis='y', alpha=0.25)

spy_12m = spy_ret.rolling(12).apply(lambda x: (1+x).prod() - 1, raw=True)
spy_plot = spy_12m[spy_12m.index >= plot_start].dropna()
ax_bot.fill_between(spy_plot.index, spy_plot.values*100, 0,
                    where=spy_plot.values >= 0, color='#43A047', alpha=0.6,
                    label='SPY 12m return (positive)')
ax_bot.fill_between(spy_plot.index, spy_plot.values*100, 0,
                    where=spy_plot.values < 0, color='#E53935', alpha=0.6,
                    label='SPY 12m return (negative)')
ax_bot.axhline(0, color='black', lw=0.8)
ax_bot.set_ylabel('SPY 12m Rolling Return (%)', fontsize=11)
ax_bot.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0f}%'))
ax_bot.legend(fontsize=10)
ax_bot.spines[['top','right']].set_visible(False)
ax_bot.grid(axis='y', alpha=0.25)

fig4.suptitle('RF Recession Probability vs S&P 500 12m Rolling Return\n'
              'Market recovers before recession probability falls -- the forward-looking effect',
              fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(BASE + '/ml_prob_vs_spy_returns.png', dpi=140, bbox_inches='tight')
plt.close()
print("Saved: ml_prob_vs_spy_returns.png")

# ── 9. Late-recession rankings ────────────────────────────────────────────────
print("\n=== LATE-RECESSION PERFORMANCE RANKING (ETF era) ===\n")
late_df = df[df['Phase'] == 'Late']
rows = []
for tk, (lbl, cat) in ASSETS.items():
    if tk in late_df.columns:
        row = {'Ticker': tk, 'Asset': lbl, 'Category': cat}
        for rec in ETF_RECS:
            sub = late_df[late_df['Recession'] == rec]
            row[rec] = round(sub[tk].values[0]*100, 1) if len(sub) and pd.notna(sub[tk].values[0]) else float('nan')
        vals = [row[r] for r in ETF_RECS if not np.isnan(row.get(r, float('nan')))]
        row['Avg'] = round(np.mean(vals), 1) if vals else float('nan')
        rows.append(row)

rank_df = pd.DataFrame(rows).sort_values('Avg', ascending=False).reset_index(drop=True)
print(f"{'#':<4} {'Ticker':<6} {'Asset':<18} {'Category':<14} {'2001':>7} {'GFC':>7} {'COVID':>7} {'Avg':>7}")
print("-"*68)
for i, r in rank_df.iterrows():
    def fmt(v): return f'{v:+.1f}%' if not np.isnan(v) else '  n/a'
    print(f"{i+1:<4} {r['Ticker']:<6} {r['Asset']:<18} {r['Category']:<14} "
          f"{fmt(r.get('2001 Dot-com',float('nan'))):>7} "
          f"{fmt(r.get('2007-09 GFC',float('nan'))):>7} "
          f"{fmt(r.get('2020 COVID-19',float('nan'))):>7} "
          f"{fmt(r.get('Avg',float('nan'))):>7}")

print("\nAll figures saved. Done.")
