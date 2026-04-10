import matplotlib.pyplot as plt
import matplotlib.dates as mdates


class RegimePlot:
    """
    Plots a time series with recession (or any binary regime) shaded in grey.

    Parameters
    ----------
    df         : pd.DataFrame  — must contain a 'Date' column and a regime column
    regime_col : str           — column name that holds 0/1 regime labels (1 = recession)
    """

    def __init__(self, df, regime_col):
        self.df = df.copy().reset_index(drop=True)
        self.regime = regime_col
        self.regime_dates = self._get_regime_dates()

    # ── private helpers ───────────────────────────────────────────────────────
    def _get_regime_dates(self):
        regime_dates = []
        in_recession = False
        start = None

        for idx, row in self.df.iterrows():
            val  = row[self.regime]
            date = row['Date']
            if val == 1 and not in_recession:
                in_recession = True
                start = date
            elif val == 0 and in_recession:
                in_recession = False
                regime_dates.append([start, self.df['Date'].iloc[idx - 1]])
        if in_recession:                        # still in recession at end of sample
            regime_dates.append([start, self.df['Date'].iloc[-1]])
        return regime_dates

    def _shade_recessions(self, ax, regime_label):
        """Add grey recession bands to an existing Axes object."""
        for i, (start, end) in enumerate(self.regime_dates):
            ax.axvspan(start, end,
                       alpha=0.25, color='grey',
                       label=regime_label if i == len(self.regime_dates) - 1 else '_nolegend_')

    # ── public API ────────────────────────────────────────────────────────────
    def plt_regime(self,
                   plt_series:  list,
                   series_label: list,
                   regime_label: str,
                   log_scale:   bool  = True,
                   title:       str   = None,
                   orj_series:  bool  = False,
                   save_path:   str   = None):
        """
        Plot one or more series with recession shading.

        Parameters
        ----------
        plt_series   : list of column names to plot
        series_label : list of display labels (same length as plt_series)
        regime_label : legend label for the shaded recession bands
        log_scale    : if True, use log y-axis
        title        : optional chart title
        orj_series   : if True plot raw levels; otherwise plot cumulative returns
        save_path    : optional file path to save the figure (e.g. 'output.png')
        """
        fig, ax = plt.subplots(figsize=(18, 6))

        if orj_series:
            for col, lbl in zip(plt_series, series_label):
                ax.plot(self.df['Date'], self.df[col], label=lbl, linewidth=1.5)
        else:
            for col, lbl in zip(plt_series, series_label):
                cum = (1 + self.df[col]).cumprod()
                ax.plot(self.df['Date'], cum, label=lbl, linewidth=1.5)

        if log_scale:
            ax.set_yscale('log')

        self._shade_recessions(ax, regime_label)

        # Formatting
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.tick_params(axis='x', rotation=45)
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.5)

        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18),
                  fontsize=12, frameon=False, ncol=len(plt_series) + 1)

        chart_title = title if title else 'Cumulative Performance Over Time'
        ax.set_title(chart_title, fontsize=16, pad=14)

        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=120, bbox_inches='tight')

        plt.show()
        plt.close(fig)   # release memory — important in long notebook runs
