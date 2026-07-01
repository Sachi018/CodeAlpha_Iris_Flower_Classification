import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from preprocess import load_data, clean_data

def generate_eda():
    data_path = os.path.join(os.path.dirname(__file__), '../dataset/iris.csv')
    df = load_data(data_path)
    df = clean_data(df)
    
    output_dir = os.path.join(os.path.dirname(__file__), '../outputs/graphs')
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Species Distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x='species', data=df, palette='viridis')
    plt.title('Species Distribution')
    plt.savefig(f'{output_dir}/species_distribution.png')
    
    # 2. Pair Plot
    sns.pairplot(df, hue='species', palette='husl')
    plt.suptitle('Pair Plot of Iris Features', y=1.02)
    plt.savefig(f'{output_dir}/pair_plot.png')
    
    # 3. Heatmap (Correlation)
    plt.figure(figsize=(10, 8))
    numeric_df = df.drop('species', axis=1)
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    plt.savefig(f'{output_dir}/correlation_heatmap.png')
    
    # 4. Box Plots
    plt.figure(figsize=(12, 8))
    for i, col in enumerate(numeric_df.columns):
        plt.subplot(2, 2, i+1)
        sns.boxplot(x='species', y=col, data=df)
        plt.title(f'{col} by Species')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/box_plots.png')
    
    # 5. Violin Plots
    plt.figure(figsize=(12, 8))
    for i, col in enumerate(numeric_df.columns):
        plt.subplot(2, 2, i+1)
        sns.violinplot(x='species', y=col, data=df)
        plt.title(f'{col} Distribution by Species')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/violin_plots.png')
    
    # 6. Histograms
    df.hist(edgecolor='black', linewidth=1.2, figsize=(12, 8))
    plt.suptitle('Feature Histograms')
    plt.savefig(f'{output_dir}/histograms.png')

if __name__ == "__main__":
    generate_eda()
