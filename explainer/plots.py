import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

# Ensure the parent directory is in the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def waterfall_plot(shap_values: np.ndarray, feature_names: list, patient_row: pd.Series, dark_mode: bool = True, base_value: float = None) -> plt.Figure:
    """Generates a beautiful custom matplotlib waterfall-like horizontal bar chart
    showing feature contributions to the prediction.

    Args:
        shap_values: 1D numpy array of shape (20,) representing SHAP values.
        feature_names: List of 20 feature names.
        patient_row: Pandas Series or dict containing raw (unscaled) patient values.
        dark_mode: If True, uses dark background aesthetics suited for medical terminals.
        base_value: Expected base rate probability of the model.

    Returns:
        Matplotlib Figure object.
    """
    # Sort features by absolute contribution
    abs_vals = np.abs(shap_values)
    sorted_idx = np.argsort(abs_vals)[::-1]
    
    # Select top 10 features
    top_idx = sorted_idx[:10][::-1]  # reverse to plot top features at the top of the horizontal bar chart
    
    top_shaps = shap_values[top_idx]
    top_names = [feature_names[i] for i in top_idx]
    
    # Format display names with patient values
    display_names = []
    for name, idx in zip(top_names, top_idx):
        val = patient_row[name]
        # Format values nicely
        if isinstance(val, (int, np.integer)) or (isinstance(val, float) and val.is_integer()):
            val_str = f"{int(val)}"
        elif isinstance(val, float):
            val_str = f"{val:.2f}"
        else:
            val_str = str(val)
        
        # Make the feature name look premium
        clean_name = name.replace("_", " ").title()
        display_names.append(f"{clean_name} = {val_str}")
        
    # Set up styling
    if dark_mode:
        plt.style.use("dark_background")
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100, facecolor="#1E293B")
        ax.set_facecolor("#1E293B")
        text_color = "white"
        sub_text_color = "#CBD5E1"
        grid_color = "#334155"
        spine_color = "#475569"
        v_line_color = "white"
    else:
        plt.style.use("default")
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        text_color = "#1F2937"
        sub_text_color = "#4B5563"
        grid_color = "#9CA3AF"
        spine_color = "#D1D5DB"
        v_line_color = "#6B7280"
        
    # Plot colors: Deep Crimson for risk increase, Emerald Teal for risk decrease
    colors = ["#EF4444" if val >= 0 else "#10B981" for val in top_shaps]
    
    bars = ax.barh(display_names, top_shaps, color=colors, height=0.6, edgecolor="none")
    
    # Add vertical line at 0 (dashed, alpha=0.3)
    ax.axvline(0, color=v_line_color, linestyle="--", linewidth=1.5, alpha=0.3)
    
    # Add base rate annotation if provided
    if base_value is not None:
        ax.annotate(f"Base rate: {base_value:.1%}", 
                    xy=(0, -1), fontsize=9, color='gray', ha='center')
    
    # Add value labels next to the bars
    for bar, val in zip(bars, top_shaps):
        width = bar.get_width()
        label_x = width + (0.005 if val >= 0 else -0.005)
        ha = "left" if val >= 0 else "right"
        # Display impact as risk percentage change (approximate SHAP effect) showing +/- sign and 3 decimal places
        ax.text(
            label_x, bar.get_y() + bar.get_height()/2, 
            f"{val:+.3f}", 
            va="center", ha=ha, 
            fontsize=10, fontweight="semibold",
            color="#EF4444" if val >= 0 else "#10B981"
        )
        
    # Styling and grid
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(spine_color)
    ax.spines["bottom"].set_color(spine_color)
    
    # Light gridlines
    ax.grid(axis="x", linestyle="--", alpha=0.4, color=grid_color)
    ax.set_axisbelow(True)
    
    # Title: White, font size 13, font weight normal
    ax.set_title("Why this prediction was made (Top 10 Factors)", fontsize=13, fontweight="normal", pad=20, color=text_color)
    ax.set_xlabel("SHAP Value (Contribution to Risk Probability)", fontsize=11, labelpad=10, color=sub_text_color)
    
    # Customize tick label colors
    ax.tick_params(axis="x", colors=sub_text_color)
    ax.tick_params(axis="y", colors=text_color)
    
    # Adjust margins
    max_val = np.max(abs_vals) if np.max(abs_vals) > 0 else 0.1
    ax.set_xlim([-max_val * 1.3, max_val * 1.3])
    
    plt.tight_layout()
    return fig

def force_plot(shap_values: np.ndarray, expected_value: float, patient_row: pd.Series) -> str:
    """Generates a SHAP force plot as an HTML string.

    Args:
        shap_values: 1D numpy array of shape (20,) representing SHAP values.
        expected_value: Base risk probability (float).
        patient_row: Pandas Series or dict containing raw patient values.

    Returns:
        HTML string containing the force plot.
    """
    # Extract feature values as list
    feature_names = list(patient_row.index)
    feature_vals = patient_row.values
    
    # shap.force_plot returns an HTML object if matplotlib=False
    # We must use list of feature names and numpy array of feature values
    html_plot = shap.force_plot(
        expected_value,
        shap_values,
        feature_vals,
        feature_names=feature_names,
        matplotlib=False,
        link="logit"
    )
    
    # Wrap in standard HTML structure
    html_str = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>SHAP Force Plot</title>
        <!-- Load require.js if needed, SHAP javascript needs this -->
        <script src="https://cdnjs.cloudflare.com/ajax/libs/require.js/2.3.6/require.min.js"></script>
    </head>
    <body style="background-color: transparent; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
        <div style="width: 100%; overflow-x: auto;">
            {html_plot.data}
        </div>
    </body>
    </html>
    """
    return html_str

def beeswarm_plot(shap_values_matrix: np.ndarray, feature_names: list, dark_mode: bool = True) -> plt.Figure:
    """Generates a global beeswarm summary plot for a batch of predictions.

    Args:
        shap_values_matrix: 2D numpy array of shape (N, 20) containing SHAP values.
        feature_names: List of 20 feature names.
        dark_mode: If True, uses dark background aesthetics suited for medical terminals.

    Returns:
        Matplotlib Figure object.
    """
    if dark_mode:
        plt.style.use("dark_background")
        fig = plt.figure(figsize=(10, 6), dpi=100, facecolor="#1E293B")
        text_color = "#F8FAFC"
        sub_text_color = "#CBD5E1"
    else:
        plt.style.use("default")
        fig = plt.figure(figsize=(10, 6), dpi=100)
        text_color = "#1F2937"
        sub_text_color = "#4B5563"
        
    # We format feature names for better visuals
    clean_feature_names = [name.replace("_", " ").title() for name in feature_names]
    
    # Generate summary plot (beeswarm)
    # Note: we pass show=False to prevent matplotlib from displaying it immediately
    shap.summary_plot(
        shap_values_matrix, 
        feature_names=clean_feature_names,
        plot_type="dot", 
        show=False,
        color_bar_label="Feature Value"
    )
    
    # Customize the summary plot
    ax = plt.gca()
    if dark_mode:
        ax.set_facecolor("#1E293B")
    ax.set_title("Global Feature Importance (Beeswarm Plot)", fontsize=14, fontweight="bold", pad=20, color=text_color)
    ax.set_xlabel("SHAP Value (Impact on Prediction Risk)", fontsize=11, labelpad=10, color=sub_text_color)
    
    # Clean spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    # Customize ticks
    ax.tick_params(axis="x", colors=sub_text_color)
    ax.tick_params(axis="y", colors=text_color)
    
    plt.tight_layout()
    return fig
