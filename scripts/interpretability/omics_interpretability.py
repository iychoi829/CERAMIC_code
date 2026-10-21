import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import gseapy as gp
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from datetime import datetime
import networkx as nx

class Projector(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)

def load_model_artifacts(ckpt_dir: str) -> Tuple[torch.Tensor, nn.Module, List[str]]:
    """
    Load saved codebook, projector, and gene symbols
    """
    try:
        # Load codebook and projector
        omics_codebook = torch.load(os.path.join(ckpt_dir, "tcga_omics_codebook.pt"), map_location='cpu')

        # Load original omics data to get gene symbols
        omics_data = torch.load(os.path.join(ckpt_dir, "tcga_train_omics_embeds.pt"), map_location='cpu')

        # Load and initialize projector
        omics_projector = Projector(omics_data.shape[1], 256)
        omics_projector.load_state_dict(torch.load(os.path.join(ckpt_dir, "tcga_omics_projector.pt"), map_location='cpu'))
        omics_projector.eval()

        # Load gene symbols from mapping file
        gene_mapping_file = os.path.join(ckpt_dir, "gene_mapping.txt")
        if os.path.exists(gene_mapping_file):
            with open(gene_mapping_file, 'r') as f:
                gene_symbols = [line.strip() for line in f]
            print(f"Loaded {len(gene_symbols)} gene symbols from mapping file")
        else:
            print("Gene mapping file not found. Will create it during main execution.")
            gene_symbols = [f"GENE_{i}" for i in range(omics_data.shape[1])]

        return omics_codebook, omics_projector, gene_symbols

    except Exception as e:
        print(f"\nError loading model artifacts: {str(e)}")
        return None, None, None

def clean_gene_symbols(gene_symbols: List[str]) -> List[str]:
    """
    Clean and standardize gene symbols with improved handling
    """
    cleaned = []
    for symbol in gene_symbols:
        # Convert to string and uppercase
        symbol = str(symbol).upper()

        # Handle common TCGA formats
        if '|' in symbol:
            # Extract main gene symbol before the pipe
            symbol = symbol.split('|')[0]

        # Remove common prefixes
        prefixes_to_remove = ['TCGA_', 'HUGO_', 'ENSG', 'HUMAN_']
        for prefix in prefixes_to_remove:
            if symbol.startswith(prefix):
                symbol = symbol[len(prefix):]

        # Remove version numbers (e.g., _V1, .1, etc.)
        symbol = symbol.split('.')[0].split('_V')[0]

        # Keep only alphanumeric characters and dashes
        symbol = ''.join(c for c in symbol if c.isalnum() or c == '-')

        cleaned.append(symbol)

    return cleaned

def compute_gene_importance(codebook: torch.Tensor,
                          projector: nn.Module,
                          gene_symbols: List[str]) -> pd.DataFrame:
    """
    Compute importance of each gene for each codebook vector with dimension checks
    """
    projector.eval()
    with torch.no_grad():
        # Get weights from the first linear layer of the projector
        first_layer_weights = projector.net[0].weight.data

        # Print shape information for debugging
        print(f"\nDimension check:")
        print(f"First layer weights shape: {first_layer_weights.shape}")
        print(f"Number of gene symbols: {len(gene_symbols)}")
        print(f"Codebook shape: {codebook.shape}")

        # Verify dimensions match
        if first_layer_weights.shape[1] != len(gene_symbols):
            print("\nWarning: Dimension mismatch!")
            print(f"Projector expects {first_layer_weights.shape[1]} features but got {len(gene_symbols)} gene symbols")
            # Truncate gene symbols to match projector dimension
            gene_symbols = gene_symbols[:first_layer_weights.shape[1]]
            print(f"Truncated gene symbols to {len(gene_symbols)} to match projector dimension")

        # Get weights from the second linear layer
        second_layer_weights = projector.net[2].weight.data

        # Compute combined weights through the projector
        combined_weights = torch.mm(second_layer_weights, first_layer_weights)

        # Compute importance scores for each codebook vector
        importance_scores = torch.mm(codebook, combined_weights)

        print(f"Final importance scores shape: {importance_scores.shape}")

    # Create DataFrame with matched dimensions
    importance_df = pd.DataFrame(
        importance_scores.numpy(),
        columns=gene_symbols,
        index=[f"codebook_{i}" for i in range(len(codebook))]
    )

    return importance_df

def run_gsea_analysis(importance_df: pd.DataFrame,
                     codebook_idx: int,
                     gene_sets: List[str] = ['MSigDB_Hallmark_2020'],
                     output_dir: Optional[str] = None) -> Dict:
    """
    Run GSEA with extensive debugging
    """
    # Get gene rankings for this codebook vector
    gene_weights = importance_df.iloc[codebook_idx]

    # DEBUGGING: Print raw gene symbols
    print("\nDEBUG: Raw Gene Symbols Analysis")
    print("First 20 raw gene symbols:", list(gene_weights.index[:20]))

    # Clean and standardize gene symbols
    cleaned_symbols = clean_gene_symbols(gene_weights.index)
    ranked_genes = pd.Series(gene_weights.values, index=cleaned_symbols)
    ranked_genes = ranked_genes.sort_values(ascending=False)

    print("\nDEBUG: Cleaned Gene Symbols Analysis")
    print("First 20 cleaned symbols:", list(ranked_genes.index[:20]))

    try:
        # Load and analyze gene sets
        for gene_set in gene_sets:
            try:
                print(f"\nDEBUG: Loading gene set {gene_set}")
                gmt = gp.parser.download_library(gene_set)

                # DEBUGGING: Print pathway information
                print("\nDEBUG: Pathway Analysis")
                print(f"Number of pathways in {gene_set}: {len(gmt)}")

                # Get a sample pathway
                sample_pathway = list(gmt.keys())[0]
                sample_genes = list(gmt[sample_pathway])

                print(f"\nDEBUG: Sample Pathway '{sample_pathway}'")
                print("First 20 genes in sample pathway:", sample_genes[:20])

                # Analyze overlap
                our_genes = set(ranked_genes.index)
                pathway_genes = set()
                for pathway_name, genes in gmt.items():
                    pathway_genes.update(genes)

                overlap = our_genes.intersection(pathway_genes)

                print("\nDEBUG: Gene Symbol Overlap Analysis")
                print(f"Total unique genes in pathways: {len(pathway_genes)}")
                print(f"Total genes in our data: {len(our_genes)}")
                print(f"Number of overlapping genes: {len(overlap)}")
                print("Sample overlapping genes:", list(overlap)[:20])
                print("\nSample non-overlapping genes from our data:",
                      list(our_genes - pathway_genes)[:20])
                print("\nSample pathway genes not in our data:",
                      list(pathway_genes - our_genes)[:20])

                # Run GSEA with very permissive parameters
                gs_res = gp.prerank(
                    rnk=ranked_genes,
                    gene_sets=gene_set,
                    min_size=2,  # Even more permissive
                    max_size=5000,
                    processes=4,
                    permutation_num=1000,
                    outdir=output_dir,
                    seed=42,
                    no_plot=True
                )

                print("\nDEBUG: GSEA Results")
                print(f"Total pathways analyzed: {len(gs_res.res2d)}")
                print("Pathways found:", gs_res.res2d.index.tolist())
                print("\nFDR values:", gs_res.res2d['FDR q-val'].tolist())

                return gs_res

            except Exception as e:
                print(f"\nDEBUG: Error with gene set {gene_set}")
                print(f"Error details: {str(e)}")
                continue

        raise ValueError("No compatible gene set database found")

    except Exception as e:
        print(f"GSEA failed for codebook {codebook_idx}")
        print(f"Error: {str(e)}")
        return None

def analyze_all_codebook_vectors(importance_df: pd.DataFrame,
                               gene_sets: List[str] = ['MSigDB_Hallmark_2020'],
                               output_dir: Optional[str] = None) -> Dict:
    """
    Run GSEA for all codebook vectors with error handling
    """
    results = {}

    # Try different gene set databases if the first one fails
    available_gene_sets = [
        'MSigDB_Hallmark_2020',
        'KEGG_2021_Human',
        'WikiPathways_2019_Human',
        'Reactome_2022',
        'GO_Biological_Process_2021'
    ]

    # First, try with the requested gene sets
    success = False
    for gene_set in ([gene_sets[0]] if isinstance(gene_sets, list) else [gene_sets]):
        try:
            print(f"\nTesting gene set: {gene_set}")
            test_result = run_gsea_analysis(importance_df, 0, [gene_set])
            if test_result is not None:
                success = True
                gene_sets = [gene_set]
                print(f"Successfully using {gene_set}")
                print(f"Number of pathways found: {len(test_result.res2d)}")
                print("Sample pathways:", test_result.res2d.index[:5].tolist())
                break
        except Exception as e:
            print(f"Failed with gene set {gene_set}: {str(e)}")

    # If original gene sets failed, try alternatives
    if not success:
        print("\nTrying alternative gene set databases...")
        for gene_set in available_gene_sets:
            if gene_set not in gene_sets:  # Don't retry failed ones
                try:
                    test_result = run_gsea_analysis(importance_df, 0, [gene_set])
                    if test_result is not None:
                        success = True
                        gene_sets = [gene_set]
                        print(f"Successfully using {gene_set}")
                        break
                except Exception as e:
                    continue

    if not success:
        raise ValueError("Could not find a compatible gene set database. Please check gene symbols.")

    # Run analysis for all codebook vectors
    for idx in range(len(importance_df)):
        print(f"\nAnalyzing codebook vector {idx}")
        result = run_gsea_analysis(
            importance_df,
            idx,
            gene_sets,
            output_dir=output_dir and os.path.join(output_dir, f"codebook_{idx}")
        )
        if result is not None:
            results[f"codebook_{idx}"] = result
            print(f"Found {len(result.res2d)} enriched pathways")
            print("Top pathways:", result.res2d.index[:3].tolist())

    return results

def create_enrichment_summary(gsea_results: Dict,
                            fdr_threshold: float = 0.25) -> pd.DataFrame:
    """
    Create summary of enriched pathways across codebook vectors.
    Only filters by FDR threshold to match visualization.

    Args:
        gsea_results: Dictionary of GSEA results for each codebook vector
        fdr_threshold: False Discovery Rate threshold (default: 0.25)

    Returns:
        DataFrame with pathway summary statistics
    """
    pathway_data = defaultdict(list)

    print("\nCreating enrichment summary...")
    print(f"Number of codebook vectors with results: {len(gsea_results)}")

    # First, let's look at the raw data
    sample_result = next(iter(gsea_results.values()))
    if sample_result is not None:
        print("\nSample result statistics:")
        print(f"Total pathways before filtering: {len(sample_result.res2d)}")
        print(f"FDR value distribution:")
        print(sample_result.res2d['FDR q-val'].describe())
        print("\nNES value distribution:")
        print(sample_result.res2d['NES'].describe())

    total_significant = 0
    for codebook_id, res in gsea_results.items():
        if res is None:
            continue

        try:
            # Get all results first
            all_paths = res.res2d
            # Filter only by FDR threshold, removed NES threshold
            significant_paths = all_paths[all_paths['FDR q-val'] < fdr_threshold]

            print(f"\n{codebook_id}:")
            print(f"Total pathways: {len(all_paths)}")
            print(f"Significant pathways (FDR < {fdr_threshold}): {len(significant_paths)}")
            total_significant += len(significant_paths)

            for path in significant_paths.index:
                pathway_data[path].append({
                    'codebook': codebook_id,
                    'NES': significant_paths.loc[path, 'NES'],
                    'FDR': significant_paths.loc[path, 'FDR q-val']
                })
        except Exception as e:
            print(f"Warning: Could not process results for {codebook_id}: {str(e)}")
            continue

    print(f"\nTotal significant pathway occurrences across all codebooks: {total_significant}")
    print(f"Unique pathways found: {len(pathway_data)}")

    # Convert to DataFrame
    summary_rows = []
    for pathway, occurrences in pathway_data.items():
        if occurrences:  # Only include pathways with valid results
            nes_values = [x['NES'] for x in occurrences]
            summary_rows.append({
                'Pathway': pathway,
                'Frequency': len(occurrences),
                'Mean_NES': np.mean(nes_values),
                'Max_abs_NES': max(abs(min(nes_values)), abs(max(nes_values))),
                'Min_FDR': min([x['FDR'] for x in occurrences]),
                'Codebooks': ', '.join([x['codebook'] for x in occurrences])
            })

    if not summary_rows:
        print("Warning: No significant pathways found")
        return pd.DataFrame()

    summary_df = pd.DataFrame(summary_rows)
    print(f"\nFinal summary statistics:")
    print(f"Number of unique pathways: {len(summary_df)}")
    print("\nFrequency distribution:")
    print(summary_df['Frequency'].describe())
    print("\nMean_NES distribution:")
    print(summary_df['Mean_NES'].describe())

    # Sort by combination of frequency and absolute NES
    summary_df['Sort_Score'] = summary_df['Frequency'] * summary_df['Max_abs_NES']
    summary_df = summary_df.sort_values('Sort_Score', ascending=False)
    del summary_df['Sort_Score']  # Remove the temporary sorting column

    return summary_df

def visualize_pathway_enrichment(gsea_results: Dict,
                               codebook_idx: int,
                               output_dir: Optional[str] = None):
    """
    Create visualization for GSEA results of a specific codebook vector
    """
    res = gsea_results[f"codebook_{codebook_idx}"]
    terms = res.res2d

    # Convert NES to numeric and compute absolute values
    try:
        terms['NES'] = pd.to_numeric(terms['NES'], errors='coerce')
        terms['abs_nes'] = terms['NES'].abs()

        # Print debugging info
        print(f"\nVisualizing results for codebook {codebook_idx}")
        print(f"Number of terms: {len(terms)}")
        print("NES dtype:", terms['NES'].dtype)
        print("abs_nes dtype:", terms['abs_nes'].dtype)

        # Remove any rows where NES is NaN
        terms = terms.dropna(subset=['NES', 'abs_nes'])

        # Get top terms
        top_terms = terms.nlargest(min(15, len(terms)), 'abs_nes')

        if len(top_terms) == 0:
            print(f"No valid terms found for codebook {codebook_idx}")
            return None

        # Create plot
        plt.figure(figsize=(12, 8))
        colors = ['red' if x < 0 else 'blue' for x in top_terms['NES']]

        # Create barplot
        plt.barh(range(len(top_terms)), top_terms['NES'], color=colors)
        plt.yticks(range(len(top_terms)), top_terms.index, fontsize=8)
        plt.xlabel('Normalized Enrichment Score (NES)')
        plt.title(f'Top Enriched Pathways for Codebook Vector {codebook_idx}')

        # Add FDR annotations
        for i, fdr in enumerate(top_terms['FDR q-val']):
            plt.text(0, i, f'FDR={fdr:.3f}', fontsize=8, va='center')

        plt.tight_layout()

        if output_dir:
            plt.savefig(os.path.join(output_dir, f'codebook_{codebook_idx}_gsea.png'),
                       dpi=300, bbox_inches='tight')

        return plt.gcf()

    except Exception as e:
        print(f"\nError visualizing results for codebook {codebook_idx}: {str(e)}")
        print("Terms data types:", terms.dtypes)
        print("Sample of terms data:")
        print(terms.head())
        return None

def create_pathway_heatmap(results: Dict,
                         fdr_threshold: float = 0.25,
                         output_dir: Optional[str] = None):
    """
    Create heatmap of pathway enrichment across codebook vectors

    Args:
        results: Dictionary of GSEA results for each codebook vector
        fdr_threshold: FDR threshold for significance (default: 0.25)
        output_dir: Directory to save the heatmap
    """
    # Collect NES scores for significant pathways
    pathway_scores = defaultdict(dict)

    for codebook_id, res in results.items():
        if isinstance(res, pd.DataFrame):  # If it's already a DataFrame
            significant_paths = res[res['FDR q-val'] < fdr_threshold]
            for _, row in significant_paths.iterrows():
                pathway = row.name
                pathway_scores[pathway][codebook_id] = row['NES']
        else:  # If it's a GSEApy result object
            significant_paths = res.res2d[res.res2d['FDR q-val'] < fdr_threshold]
            for path in significant_paths.index:
                pathway_scores[path][codebook_id] = significant_paths.loc[path, 'NES']

    if not pathway_scores:
        print("No significant pathways found for heatmap")
        return None

    # Convert to DataFrame
    heatmap_df = pd.DataFrame(pathway_scores).fillna(0)

    # Create heatmap
    plt.figure(figsize=(15, 10))
    sns.heatmap(heatmap_df.T, cmap='RdBu_r', center=0)
    plt.title('Pathway Enrichment Across Codebook Vectors')
    plt.xlabel('Codebook Vector')
    plt.ylabel('Pathway')

    if output_dir:
        plt.savefig(os.path.join(output_dir, 'pathway_heatmap.png'),
                   dpi=300, bbox_inches='tight')
        print(f"Saved heatmap to {os.path.join(output_dir, 'pathway_heatmap.png')}")

    return plt.gcf()

def create_gene_mapping_file(ckpt_dir: str, output_file: Optional[str] = None) -> List[str]:
    """
    Create a gene mapping file from TCGA data.

    Args:
        ckpt_dir (str): Directory containing checkpoint files
        output_file (str, optional): Path to save the gene mapping file.
                                   Defaults to ckpt_dir/gene_mapping.txt

    Returns:
        List[str]: List of gene symbols if successful, None otherwise
    """
    if output_file is None:
        output_file = os.path.join(ckpt_dir, "gene_mapping.txt")

    # TCGA data path
    tcga_path = os.path.join(os.environ.get("CERAMIC_DATA", "data"), "tcga", "assembled", "pan_cancer", "tcga_train.csv")

    try:
        print(f"Loading TCGA data from: {tcga_path}")
        df = pd.read_csv(tcga_path)
        print(f"TCGA data shape: {df.shape}")

        # Get omics columns (all columns except the first 4 and the last one)
        omics_columns = df.columns[4:-1].tolist()
        print(f"Found {len(omics_columns)} omics features")

        # Clean gene symbols
        gene_symbols = clean_gene_symbols(omics_columns)
        print(f"Cleaned {len(gene_symbols)} gene symbols")
        print(f"Sample original columns: {omics_columns[:5]}")
        print(f"Sample cleaned symbols: {gene_symbols[:5]}")

        # Save gene mapping file
        with open(output_file, 'w') as f:
            for symbol in gene_symbols:
                f.write(f"{symbol}\n")

        # Save additional info file
        info_file = output_file + '.info'
        with open(info_file, 'w') as f:
            f.write(f"Gene mapping created on: {datetime.now()}\n")
            f.write(f"Source file: {tcga_path}\n")
            f.write(f"Total genes: {len(gene_symbols)}\n")
            f.write(f"Sample original columns: {', '.join(omics_columns[:5])}\n")
            f.write(f"Sample cleaned symbols: {', '.join(gene_symbols[:5])}\n")

        print(f"Created gene mapping file at: {output_file}")
        print(f"Created info file at: {info_file}")

        return gene_symbols

    except Exception as e:
        print(f"Error creating gene mapping file: {str(e)}")
        return None

def visualize_codebook_pathways(gsea_results, codebook_idx, output_dir=None,
                              fdr_threshold=0.25, top_n_pathways=15):
    """
    Create detailed visualizations for a single codebook vector's pathway enrichment.
    """
    # Get results for specific codebook
    res = gsea_results[f"codebook_{codebook_idx}"]
    if res is None:
        print(f"No results found for codebook_{codebook_idx}")
        return

    # Create figure with multiple subplots
    fig = plt.figure(figsize=(20, 15))
    gs = plt.GridSpec(2, 2, figure=fig)

    # 1. Barplot of NES scores
    ax1 = fig.add_subplot(gs[0, :])
    terms = res.res2d.copy()  # Create a copy to avoid modifying original

    # Ensure index is string type
    terms.index = terms.index.astype(str)

    # Convert NES to numeric explicitly
    terms['NES'] = pd.to_numeric(terms['NES'], errors='coerce')
    terms['FDR q-val'] = pd.to_numeric(terms['FDR q-val'], errors='coerce')

    # Compute absolute NES values
    terms['abs_nes'] = terms['NES'].abs()

    # Remove any rows with NaN values
    terms = terms.dropna(subset=['NES', 'abs_nes', 'FDR q-val'])

    # Print debugging info
    print(f"\nVisualizing results for codebook {codebook_idx}")
    print(f"Number of terms: {len(terms)}")
    print("NES dtype:", terms['NES'].dtype)
    print("abs_nes dtype:", terms['abs_nes'].dtype)
    print("Index dtype:", terms.index.dtype)

    if len(terms) == 0:
        print(f"No valid terms found for codebook {codebook_idx}")
        return None

    # Get top terms
    top_terms = terms.nlargest(min(top_n_pathways, len(terms)), 'abs_nes')

    # Create barplot
    colors = ['red' if x < 0 else 'blue' for x in top_terms['NES']]
    ax1.barh(range(len(top_terms)), top_terms['NES'], color=colors)
    ax1.set_yticks(range(len(top_terms)))

    # Clean pathway names for display
    try:
        clean_labels = [str(path).replace('HALLMARK_', '') for path in top_terms.index]
    except Exception as e:
        print(f"Error cleaning labels: {e}")
        print("Using original labels")
        clean_labels = [str(path) for path in top_terms.index]

    ax1.set_yticklabels(clean_labels, fontsize=10)

    ax1.set_xlabel('Normalized Enrichment Score (NES)')
    ax1.set_title(f'Top Enriched Pathways for Codebook Vector {codebook_idx}')

    # Add FDR annotations
    for i, fdr in enumerate(top_terms['FDR q-val']):
        ax1.text(0, i, f'FDR={fdr:.3f}', fontsize=8, va='center')

    # 2. Scatter plot of NES vs FDR
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.scatter(terms['NES'], -np.log10(terms['FDR q-val']),
                alpha=0.6, c=terms['FDR q-val'] < fdr_threshold)
    ax2.set_xlabel('NES')
    ax2.set_ylabel('-log10(FDR)')
    ax2.set_title('NES vs FDR Significance')

    # Add significance threshold line
    ax2.axhline(y=-np.log10(fdr_threshold), color='r', linestyle='--', alpha=0.5)
    ax2.axvline(x=0, color='black', linestyle='--', alpha=0.5)

    # 3. Distribution of NES scores
    ax3 = fig.add_subplot(gs[1, 1])
    sns.histplot(data=terms, x='NES', bins=30, ax=ax3)
    ax3.set_xlabel('NES')
    ax3.set_title('Distribution of NES Scores')
    ax3.axvline(x=0, color='black', linestyle='--', alpha=0.5)

    plt.tight_layout()

    if output_dir:
        plt.savefig(os.path.join(output_dir, f'codebook_{codebook_idx}_detailed_analysis.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()  # Close the figure to free memory

    return fig

def create_pathway_network(gsea_results, codebook_idx, output_dir=None,
                         fdr_threshold=0.25, min_overlap=0.3):
    """
    Create a network visualization of pathway relationships for a codebook vector.
    """
    import networkx as nx

    res = gsea_results[f"codebook_{codebook_idx}"]
    if res is None:
        return

    # Get significant pathways
    sig_paths = res.res2d[res.res2d['FDR q-val'] < fdr_threshold]

    if len(sig_paths) == 0:
        print(f"No significant pathways found for codebook {codebook_idx}")
        return

    # Create network
    G = nx.Graph()

    # Add nodes (pathways)
    for path in sig_paths.index:
        G.add_node(path,
                  nes=sig_paths.loc[path, 'NES'],
                  fdr=sig_paths.loc[path, 'FDR q-val'])

    # Add edges based on gene overlap
    paths = list(sig_paths.index)

    try:
        # Try different possible attribute names for gene sets
        if hasattr(res, 'gene_sets'):
            geneset_attr = res.gene_sets
        elif hasattr(res, 'geneSets'):
            geneset_attr = res.geneSets
        else:
            # If we can't find gene sets, print available attributes and skip edge creation
            print(f"Warning: Could not find gene sets attribute. Available attributes: {dir(res)}")
            geneset_attr = None

        if geneset_attr is not None:
            for i in range(len(paths)):
                for j in range(i+1, len(paths)):
                    try:
                        path1_genes = set(geneset_attr[paths[i]])
                        path2_genes = set(geneset_attr[paths[j]])

                        # Calculate Jaccard similarity
                        similarity = len(path1_genes & path2_genes) / len(path1_genes | path2_genes)

                        if similarity >= min_overlap:
                            G.add_edge(paths[i], paths[j], weight=similarity)
                    except Exception as e:
                        print(f"Warning: Error processing edge between {paths[i]} and {paths[j]}: {str(e)}")
                        continue
    except Exception as e:
        print(f"Warning: Error accessing gene sets: {str(e)}")

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(15, 15))

    # Calculate node sizes and colors based on NES
    node_sizes = [abs(G.nodes[node]['nes']) * 1000 for node in G.nodes()]
    node_colors = [G.nodes[node]['nes'] for node in G.nodes()]

    if not node_colors:  # Check if we have any nodes
        print(f"No nodes to visualize for codebook {codebook_idx}")
        plt.close()
        return None

    # Create a normalization for the colormap
    vmin = min(node_colors)
    vmax = max(node_colors)

    # Draw network
    pos = nx.spring_layout(G, k=1, iterations=50)
    nodes = nx.draw_networkx_nodes(G, pos,
                                 node_size=node_sizes,
                                 node_color=node_colors,
                                 cmap=plt.cm.RdBu_r,
                                 vmin=vmin,
                                 vmax=vmax,
                                 ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.2, ax=ax)

    # Add labels
    labels = {node: str(node).replace('HALLMARK_', '') for node in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax)

    plt.title(f'Pathway Network for Codebook {codebook_idx}')

    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdBu_r, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    plt.colorbar(sm, ax=ax, label='Normalized Enrichment Score')

    # Adjust layout
    plt.tight_layout()

    if output_dir:
        plt.savefig(os.path.join(output_dir, f'codebook_{codebook_idx}_pathway_network.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    return fig

def analyze_single_codebook(gsea_results, codebook_idx, output_dir):
    """
    Create comprehensive visualization for a single codebook vector.
    """
    try:
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Get results for the codebook
        res = gsea_results[f"codebook_{codebook_idx}"]
        if res is None:
            print(f"No results available for codebook {codebook_idx}")
            return

        print(f"\nAnalyzing codebook {codebook_idx}")
        print("Data types in results:")
        print(res.res2d.dtypes)
        print("Index type:", type(res.res2d.index[0]))

        # Create detailed pathway analysis
        visualize_codebook_pathways(gsea_results, codebook_idx, output_dir)

        # Create pathway network
        create_pathway_network(gsea_results, codebook_idx, output_dir)

        # Print summary statistics
        print(f"\nSummary for Codebook {codebook_idx}:")
        print(f"Total pathways: {len(res.res2d)}")
        print(f"Significant pathways (FDR < 0.25): {sum(pd.to_numeric(res.res2d['FDR q-val'], errors='coerce') < 0.25)}")

        # Sort by absolute NES value
        res.res2d['NES'] = pd.to_numeric(res.res2d['NES'], errors='coerce')
        res.res2d['abs_nes'] = res.res2d['NES'].abs()
        top_paths = res.res2d.nlargest(5, 'abs_nes')

        print("\nTop 5 enriched pathways:")
        for idx, row in top_paths.iterrows():
            # Convert index to string and clean the name
            try:
                clean_name = str(idx).replace('HALLMARK_', '')
            except Exception as e:
                clean_name = str(idx)  # Use original index if cleaning fails
                print(f"Warning: Could not clean pathway name for {idx}: {str(e)}")

            print(f"{clean_name}: NES={row['NES']:.3f}, FDR={float(row['FDR q-val']):.3f}")

    except Exception as e:
        print(f"Error analyzing codebook {codebook_idx}")
        print(f"Error details: {str(e)}")
        import traceback
        traceback.print_exc()

def main():
    # Set paths
    ckpt_dir = os.path.join(os.environ.get("CERAMIC_ROOT", "."), "checkpoints", os.environ.get("CKPT_DIR_NAME", "stage1"))
    gene_mapping_file = os.path.join(ckpt_dir, "gene_mapping.txt")

    # Load model artifacts first
    codebook, projector, gene_symbols = load_model_artifacts(ckpt_dir)

    # If gene_symbols is None or gene mapping file doesn't exist, create it
    if gene_symbols is None or not os.path.exists(gene_mapping_file):
        print("Creating gene mapping file...")
        gene_symbols = create_gene_mapping_file(ckpt_dir)
        if gene_symbols is None:
            print("Failed to create gene mapping file")
            return

    # Verify dimensions match with projector
    if projector is not None and len(gene_symbols) != projector.net[0].weight.shape[1]:
        print(f"Warning: Number of gene symbols ({len(gene_symbols)}) "
              f"doesn't match projector input dimension ({projector.net[0].weight.shape[1]})")
        if len(gene_symbols) > projector.net[0].weight.shape[1]:
            print("Truncating gene symbols list")
            gene_symbols = gene_symbols[:projector.net[0].weight.shape[1]]
        else:
            print("Padding gene symbols list")
            while len(gene_symbols) < projector.net[0].weight.shape[1]:
                gene_symbols.append(f"GENE_{len(gene_symbols)}")

    # Compute gene importance scores
    importance_df = compute_gene_importance(codebook, projector, gene_symbols)

    # Save importance scores
    importance_file = os.path.join(ckpt_dir, "gene_importance_scores.csv")
    importance_df.to_csv(importance_file)
    print(f"Saved gene importance scores to {importance_file}")

    # Run GSEA analysis
    results = analyze_all_codebook_vectors(importance_df)

    # Create enrichment summary
    summary = create_enrichment_summary(results)

    # Save results
    if summary is not None:
        summary_file = os.path.join(ckpt_dir, "enrichment_summary.csv")
        summary.to_csv(summary_file)
        print(f"Saved enrichment summary to {summary_file}")

    # Create visualizations directory
    output_dir = os.path.join(ckpt_dir, "gsea_results")
    os.makedirs(output_dir, exist_ok=True)

    # Create pathway heatmap using the original GSEA results
    if results:
        create_pathway_heatmap(results, output_dir=output_dir)

    # Analyze first 10 codebooks with detailed visualizations
    print("\nCreating detailed visualizations for first 10 codebooks...")
    for codebook_idx in range(10):
        if f"codebook_{codebook_idx}" in results:
            print(f"\nAnalyzing codebook {codebook_idx}")
            # Create codebook-specific directory
            codebook_dir = os.path.join(output_dir, f"codebook_{codebook_idx}")
            os.makedirs(codebook_dir, exist_ok=True)

            try:
                # Create detailed visualizations
                analyze_single_codebook(results, codebook_idx, codebook_dir)
                print(f"Created visualizations for codebook {codebook_idx}")
            except Exception as e:
                print(f"Error creating visualizations for codebook {codebook_idx}: {str(e)}")
                continue
        else:
            print(f"No results available for codebook {codebook_idx}")

    print("\nVisualization generation complete!")
    print(f"Results saved in: {output_dir}")
    print("\nGenerated files for each codebook include:")
    print("1. detailed_analysis.png - Multiple plots showing pathway enrichment")
    print("2. pathway_network.png - Network visualization of pathway relationships")
    print("3. Summary statistics in the terminal output")

if __name__ == "__main__":
    main()
