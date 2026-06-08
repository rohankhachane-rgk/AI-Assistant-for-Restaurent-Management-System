import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


def clear_chart(parent):
    for widget in parent.winfo_children():
        widget.destroy()


def prepare_data(data):
    if isinstance(data, dict):
        data = pd.Series(data)

    if hasattr(data, "dropna"):
        data = data.dropna()

    return data


def _apply_style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.tick_params(axis="x", rotation=35, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(True, alpha=0.3)


def _draw(parent, fig):
    canvas = FigureCanvasTkAgg(fig, master=parent)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)


def show_bar_chart(parent, data, title, xlabel, ylabel):
    clear_chart(parent)
    data = prepare_data(data)

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=100)

    if isinstance(data, pd.DataFrame):
        data.plot(kind="bar", ax=ax)
    else:
        bars = ax.bar(data.index.astype(str), data.values)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:,.0f}", ha="center", va="bottom", fontsize=7)

    _apply_style(ax, title, xlabel, ylabel)
    fig.tight_layout()
    _draw(parent, fig)


def show_line_chart(parent, data, title, xlabel, ylabel):
    clear_chart(parent)
    data = prepare_data(data)

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=100)

    if isinstance(data, pd.DataFrame):
        for col in data.columns:
            ax.plot(data.index.astype(str), data[col].values, marker="o", linewidth=2, label=str(col))
        ax.legend(fontsize=8)
    else:
        ax.plot(data.index.astype(str), data.values, marker="o", linewidth=2)

    _apply_style(ax, title, xlabel, ylabel)
    fig.tight_layout()
    _draw(parent, fig)


def show_pie_chart(parent, data, title):
    clear_chart(parent)
    data = prepare_data(data)

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=100)
    ax.pie(data.values, labels=data.index.astype(str), autopct="%1.1f%%", startangle=90, textprops={"fontsize": 8})
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    _draw(parent, fig)
