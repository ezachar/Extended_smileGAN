import os
import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, confusion_matrix


def extract_patient_diagnosis_per_label(
    clustering_result_path: str,
    diagnosis_csv_path: str
) -> tuple[dict, dict]:
    cluster_df = pd.read_csv(clustering_result_path)
    diagnosis_df = pd.read_csv(diagnosis_csv_path)

    merged_df = cluster_df[["MRID", "cluster_label"]].merge(diagnosis_df[["MRID", "Diagnosis_nearest_2.0"]],on="MRID",how="left")

    cluster_diagnosis_dict = (
        merged_df.groupby("cluster_label")["Diagnosis_nearest_2.0"]
        .value_counts()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )

    return cluster_diagnosis_dict, merged_df["Diagnosis_nearest_2.0"].value_counts().to_dict()


def summarize_cluster_diagnosis_distribution(
    cluster_diagnosis_dict: dict,
    patient_diagnosis_dict: dict
) -> pd.DataFrame:
    """
    Summarize diagnosis composition per cluster.

    For each cluster, this computes:
    - diagnosis counts
    - total cluster size
    - diagnosis percentages within the cluster
    - diagnosis enrichment relative to the full patient cohort

    Enrichment is defined as:
        cluster diagnosis percentage - overall patient diagnosis percentage

    Args:
        cluster_diagnosis_dict : dict
            Dictionary containing diagnosis counts per cluster.
            Example:
            {
                1: {"AD": 43, "MCI": 158},
                2: {"AD": 39, "MCI": 140}
            }

        patient_diagnosis_dict : dict
            Dictionary containing diagnosis counts in the full patient cohort.
            Example:
            {"AD": 150, "MCI": 452}

    Returns:
        summary_df : pd.DataFrame
            DataFrame with counts, percentages, and enrichment values per cluster.
    """

    diagnosis_groups = sorted(patient_diagnosis_dict.keys())

    total_patients = sum(patient_diagnosis_dict.values())

    overall_percentages = {
        diagnosis: patient_diagnosis_dict[diagnosis] / total_patients * 100
        for diagnosis in diagnosis_groups
    }

    rows = []

    for cluster_label, diagnosis_counts in cluster_diagnosis_dict.items():
        cluster_total = sum(diagnosis_counts.values())

        row = {
            "cluster_label": cluster_label,
            "cluster_total": cluster_total
        }

        for diagnosis in diagnosis_groups:
            count = diagnosis_counts.get(diagnosis, 0)
            cluster_percent = count / cluster_total * 100 if cluster_total > 0 else 0
            enrichment = cluster_percent - overall_percentages[diagnosis]

            row[f"{diagnosis}_count"] = count
            row[f"{diagnosis}_percent"] = cluster_percent
            row[f"{diagnosis}_overall_percent"] = overall_percentages[diagnosis]
            row[f"{diagnosis}_enrichment"] = enrichment

        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df = summary_df.sort_values("cluster_label").reset_index(drop=True)

    return summary_df


def print_cluster_diagnosis_summary(summary_df: pd.DataFrame) -> None:
    """
    Print a readable diagnosis-composition summary per cluster using the output
    of summarize_cluster_diagnosis_distribution().

    Args:
        summary_df : pd.DataFrame
            Output from summarize_cluster_diagnosis_distribution().
            Expected columns include:
            - cluster_label
            - cluster_total
            - AD_count
            - MCI_count
            - AD_percent
            - MCI_percent
            - AD_overall_percent
            - MCI_overall_percent
            - AD_enrichment

    Returns:
        None
    """

    required_columns = [
        "cluster_label",
        "cluster_total",
        "AD_count",
        "MCI_count",
        "AD_percent",
        "MCI_percent",
        "AD_overall_percent",
        "MCI_overall_percent",
        "AD_enrichment"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in summary_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"summary_df is missing required columns: {missing_columns}"
        )

    overall_ad_percent = summary_df["AD_overall_percent"].iloc[0]
    overall_mci_percent = summary_df["MCI_overall_percent"].iloc[0]

    print(
        f"Overall patient cohort: "
        f"AD={overall_ad_percent:.2f}%, "
        f"MCI={overall_mci_percent:.2f}%"
    )
    print("-" * 80)

    for _, row in summary_df.sort_values("cluster_label").iterrows():
        ad_enrichment = row["AD_enrichment"]

        if ad_enrichment > 0:
            enrichment_text = (
                f"AD-enriched by {ad_enrichment:.2f} percentage points"
            )
        elif ad_enrichment < 0:
            enrichment_text = (
                f"MCI-enriched by {abs(ad_enrichment):.2f} percentage points"
            )
        else:
            enrichment_text = (
                "same AD/MCI composition as the full cohort"
            )

        print(
            f"Cluster {int(row['cluster_label'])}: "
            f"n={int(row['cluster_total'])}, "
            f"AD={int(row['AD_count'])} ({row['AD_percent']:.2f}%), "
            f"MCI={int(row['MCI_count'])} ({row['MCI_percent']:.2f}%) → "
            f"{enrichment_text}."
        )


def validate_clustering_inputs(
    clustering_results: list[np.ndarray],
    run_names: list[str] = None
) -> tuple[list[np.ndarray], list[str]]:
    """
    Validate clustering label arrays and run names.

    Args:
        clustering_results : list of np.ndarray
            List of clustering label arrays. Each array should contain one
            cluster label per subject and must have shape [n_subjects].

        run_names : list of str, optional
            Names of the clustering runs. If None, default names are generated.

    Returns:
        clustering_results : list of np.ndarray
            Validated clustering results converted to integer numpy arrays.

        run_names : list of str
            Validated run names.
    """

    clustering_results = [np.asarray(labels).astype(int) for labels in clustering_results]
    n_runs = len(clustering_results)

    if n_runs < 2:
        raise ValueError("At least two clustering results are required.")

    if run_names is None:
        run_names = [f"Run_{i+1}" for i in range(n_runs)]

    if len(run_names) != n_runs:
        raise ValueError("run_names must have the same length as clustering_results.")

    n_subjects = len(clustering_results[0])

    for run_name, labels in zip(run_names, clustering_results):
        if labels.ndim != 1:
            raise ValueError(f"{run_name} must be a 1D array.")

        if len(labels) != n_subjects:
            raise ValueError(
                f"{run_name} has {len(labels)} subjects, expected {n_subjects}."
            )

    return clustering_results, run_names


def compute_pairwise_ari_matrix(
    clustering_results: list[np.ndarray],
    run_names: list[str] = None
) -> pd.DataFrame:
    """
    Compute pairwise Adjusted Rand Index values between all clustering results.

    ARI is label-invariant, so it does not require cluster-label alignment.

    Args:
        clustering_results : list of np.ndarray
            List of clustering label arrays.

        run_names : list of str, optional
            Names of the clustering runs.

    Returns:
        ari_df : pd.DataFrame
            Square dataframe containing pairwise ARI values.
    """

    clustering_results, run_names = validate_clustering_inputs(
        clustering_results,
        run_names
    )

    ari_matrix = [
        [
            adjusted_rand_score(labels_i, labels_j)
            for labels_j in clustering_results
        ]
        for labels_i in clustering_results
    ]

    ari_df = pd.DataFrame(
        ari_matrix,
        index=run_names,
        columns=run_names
    )

    return ari_df



def select_reference_clustering(
    ari_df: pd.DataFrame
) -> tuple[int, str, pd.DataFrame]:
    """
    Select the most representative clustering result using mean ARI.

    The selected reference clustering is the run with the highest average ARI
    against all other clustering results.

    Args:
        ari_df : pd.DataFrame
            Square dataframe containing pairwise ARI values.

    Returns:
        reference_index : int
            Index of the selected reference clustering.

        reference_name : str
            Name of the selected reference clustering.

        mean_ari_df : pd.DataFrame
            Dataframe containing the mean ARI of each run against all other runs.
    """

    mean_ari = []

    for run_name in ari_df.index:
        other_runs = ari_df.columns.drop(run_name)
        mean_ari.append(ari_df.loc[run_name, other_runs].mean())

    mean_ari_df = pd.DataFrame({
        "run": ari_df.index,
        "mean_ARI_against_others": mean_ari
    })

    reference_index = int(np.argmax(mean_ari))
    reference_name = ari_df.index[reference_index]

    return reference_index, reference_name, mean_ari_df


def align_labels_to_reference(
    reference_labels: np.ndarray,
    target_labels: np.ndarray,
    cluster_labels: np.ndarray
) -> tuple[np.ndarray, dict[int, int]]:
    """
    Align one clustering result to a reference clustering.

    Cluster labels are arbitrary, so this function finds the best mapping from
    target labels to reference labels using the Hungarian algorithm.

    Args:
        reference_labels : np.ndarray
            Cluster labels from the reference clustering.

        target_labels : np.ndarray
            Cluster labels from the clustering result to align.

        cluster_labels : np.ndarray
            Sorted cluster labels used across the clustering results.

    Returns:
        aligned_labels : np.ndarray
            Target labels after alignment to the reference clustering.

        label_mapping : dict[int, int]
            Mapping from original target labels to aligned reference labels.
    """

    reference_labels = np.asarray(reference_labels).ravel().astype(int)
    target_labels = np.asarray(target_labels).ravel().astype(int)

    cm = confusion_matrix(
        reference_labels,
        target_labels,
        labels=cluster_labels
    )

    row_ind, col_ind = linear_sum_assignment(-cm)

    label_mapping = {
        int(cluster_labels[target_idx]): int(cluster_labels[ref_idx])
        for ref_idx, target_idx in zip(row_ind, col_ind)
    }

    aligned_labels = np.array([
        label_mapping[label] for label in target_labels
    ])

    return aligned_labels, label_mapping



def align_all_clusterings(
    clustering_results: list[np.ndarray],
    run_names: list[str],
    reference_index: int,
    cluster_labels: np.ndarray
) -> tuple[list[np.ndarray], dict[str, dict[int, int]]]:
    """
    Align all clustering results to the selected reference clustering.

    Args:
        clustering_results : list of np.ndarray
            List of clustering label arrays.

        run_names : list of str
            Names of the clustering runs.

        reference_index : int
            Index of the reference clustering result.

        cluster_labels : np.ndarray
            Sorted cluster labels used across the clustering results.

    Returns:
        aligned_results : list of np.ndarray
            List of clustering label arrays after alignment.

        label_mappings : dict[str, dict[int, int]]
            Dictionary containing the label mapping used for each run.
    """

    reference_labels = clustering_results[reference_index]

    aligned_results = []
    label_mappings = {}

    for run_name, labels in zip(run_names, clustering_results):
        aligned_labels, mapping = align_labels_to_reference(
            reference_labels=reference_labels,
            target_labels=labels,
            cluster_labels=cluster_labels
        )

        aligned_results.append(aligned_labels)
        label_mappings[run_name] = mapping

    return aligned_results, label_mappings


def compute_pairwise_confusion_matrices(
    aligned_results: list[np.ndarray],
    run_names: list[str],
    cluster_labels: np.ndarray
) -> dict[str, pd.DataFrame]:
    """
    Compute pairwise confusion matrices between aligned clustering results.

    Args:
        aligned_results : list of np.ndarray
            List of aligned clustering label arrays.

        run_names : list of str
            Names of the clustering runs.

        cluster_labels : np.ndarray
            Sorted cluster labels used across the clustering results.

    Returns:
        confusion_matrices : dict[str, pd.DataFrame]
            Dictionary containing one aligned confusion matrix per pairwise
            clustering comparison.
    """

    confusion_matrices = {}

    for i in range(len(aligned_results)):
        for j in range(i + 1, len(aligned_results)):

            comparison_name = f"{run_names[i]}_vs_{run_names[j]}"

            cm = confusion_matrix(
                aligned_results[i],
                aligned_results[j],
                labels=cluster_labels
            )

            confusion_matrices[comparison_name] = pd.DataFrame(
                cm,
                index=[f"{run_names[i]}_cluster_{c}" for c in cluster_labels],
                columns=[f"{run_names[j]}_cluster_{c}" for c in cluster_labels]
            )

    return confusion_matrices


def get_cluster_labels_values(csv_path: str) -> np.ndarray:
    """
    Get the cluster labels values from the clustering results

    Args:
        csv_path : str
            Path to the clustering results

    Returns:
        cluster_label_values : np.ndarray
            The cluster label values
    """
    df = pd.read_csv(csv_path)
    return df["cluster_label"].values


def get_cluster_labels(clustering_results: list[np.ndarray]) -> np.ndarray:
    """
    Get the sorted cluster labels used across all clustering results.

    Args:
        clustering_results : list of np.ndarray
            List of clustering label arrays.

    Returns:
        cluster_labels : np.ndarray
            Sorted array of cluster labels found across all clustering results.
    """

    cluster_labels = np.unique(
        np.concatenate([np.asarray(labels).ravel() for labels in clustering_results])
    )

    return cluster_labels.astype(int)


def compare_clusterings(
    clustering_results: list[np.ndarray],
    run_names: list[str] = None
) -> dict:
    """
    Compare multiple clustering results using ARI and aligned confusion matrices.

    This pipeline:
    1. Validates the clustering results.
    2. Detects the cluster labels used across all runs.
    3. Computes the pairwise ARI matrix.
    4. Selects the most representative clustering as the reference.
    5. Aligns all cluster labels to the reference clustering.
    6. Computes pairwise aligned confusion matrices.

    Args:
        clustering_results : list of np.ndarray
            List of clustering label arrays. Each array should have shape
            [n_subjects].

        run_names : list of str, optional
            Names of the clustering runs.

    Returns:
        results : dict
            Dictionary containing the full clustering comparison results.
    """

    clustering_results, run_names = validate_clustering_inputs(
        clustering_results,
        run_names
    )

    cluster_labels = get_cluster_labels(clustering_results)

    ari_df = compute_pairwise_ari_matrix(
        clustering_results,
        run_names
    )

    reference_index, reference_name, mean_ari_df = select_reference_clustering(
        ari_df
    )

    aligned_results, label_mappings = align_all_clusterings(
        clustering_results=clustering_results,
        run_names=run_names,
        reference_index=reference_index,
        cluster_labels=cluster_labels
    )

    confusion_matrices = compute_pairwise_confusion_matrices(
        aligned_results=aligned_results,
        run_names=run_names,
        cluster_labels=cluster_labels
    )

    results = {
        "n_subjects": len(clustering_results[0]),
        "n_clusters": len(cluster_labels),
        "cluster_labels": cluster_labels,
        "run_names": run_names,
        "reference_index": reference_index,
        "reference_name": reference_name,
        "mean_ari_against_others": mean_ari_df,
        "pairwise_ari_matrix": ari_df,
        "aligned_clustering_results": aligned_results,
        "label_mappings": label_mappings,
        "pairwise_confusion_matrices": confusion_matrices
    }

    return results


def print_clustering_summary(results: dict) -> None:
    """
    Print the clustering comparison results.

    Args:
        results : dict
            Output dictionary returned by compare_clusterings().

    Returns:
        None
    """

    print("=" * 80)
    print("CLUSTERING COMPARISON SUMMARY")
    print("=" * 80)

    print(f"\nNumber of subjects: {results['n_subjects']}")
    print(f"Number of clusters: {results['n_clusters']}")

    print("\nReference clustering used for label alignment:")
    print(f"{results['reference_index']} - {results['reference_name']}")

    print("\nMean ARI against other runs:")
    print(results["mean_ari_against_others"])

    print("\nPairwise ARI matrix:")
    print(results["pairwise_ari_matrix"])

    print("\nLabel mappings:")
    for run_name, mapping in results["label_mappings"].items():
        print(f"{run_name}: {mapping}")

    print("\nPairwise aligned confusion matrices:")
    for comparison_name, cm_df in results["pairwise_confusion_matrices"].items():
        print("\n" + "-" * 80)
        print(comparison_name)
        print("-" * 80)
        print(cm_df)



def save_clustering_results(results: dict, output_dir: str) -> None:
    """
    Save clustering comparison results to CSV files.

    Args:
        results : dict
            Output dictionary returned by compare_clusterings().

        output_dir : str
            Directory where the CSV files will be saved.

    Returns:
        None
    """

    os.makedirs(output_dir, exist_ok=True)

    results["pairwise_ari_matrix"].to_csv(
        os.path.join(output_dir, "pairwise_ari_matrix.csv")
    )

    results["mean_ari_against_others"].to_csv(
        os.path.join(output_dir, "mean_ari_against_others.csv"),
        index=False
    )

    pd.DataFrame({
        run_name: labels
        for run_name, labels in zip(
            results["run_names"],
            results["aligned_clustering_results"]
        )
    }).to_csv(
        os.path.join(output_dir, "aligned_cluster_labels.csv"),
        index=False
    )

    pd.DataFrame([
        {
            "run": run_name,
            "old_label": old_label,
            "new_aligned_label": new_label
        }
        for run_name, mapping in results["label_mappings"].items()
        for old_label, new_label in mapping.items()
    ]).to_csv(
        os.path.join(output_dir, "label_mappings.csv"),
        index=False
    )

    for comparison_name, cm_df in results["pairwise_confusion_matrices"].items():
        cm_df.to_csv(
            os.path.join(output_dir, f"{comparison_name}_confusion_matrix.csv")
        )

    print(f"Saved clustering comparison results to: {output_dir}")


def classify_ari(ari: float) -> str:
    """
    Classify an ARI value into a qualitative agreement category.

    Args:
        ari : float
            Adjusted Rand Index value.

    Returns:
        category : str
            Qualitative agreement category.
    """

    if ari >= 0.80:
        return "very strong agreement"
    elif ari >= 0.60:
        return "strong agreement"
    elif ari >= 0.40:
        return "moderate agreement"
    elif ari >= 0.20:
        return "weak agreement"
    elif ari >= 0.00:
        return "very weak / near-random agreement"
    else:
        return "worse-than-random agreement"



def analyze_confusion_matrix(cm_df: pd.DataFrame) -> dict:
    """
    Analyze an aligned confusion matrix.

    Args:
        cm_df : pd.DataFrame
            Aligned confusion matrix for one pairwise comparison.

    Returns:
        analysis : dict
            Dictionary containing diagonal agreement, row-wise stability,
            and likely cluster-mixing patterns.
    """

    cm = cm_df.values
    row_labels = list(cm_df.index)
    col_labels = list(cm_df.columns)

    total = cm.sum()
    diagonal_total = np.trace(cm)
    diagonal_fraction = diagonal_total / total if total > 0 else np.nan

    row_summaries = []

    for i, row in enumerate(cm):
        row_total = row.sum()

        if row_total == 0:
            row_summaries.append({
                "source_cluster": row_labels[i],
                "best_matching_cluster": None,
                "best_match_count": 0,
                "best_match_fraction": np.nan,
                "status": "empty cluster"
            })
            continue

        best_col_idx = int(np.argmax(row))
        best_count = row[best_col_idx]
        best_fraction = best_count / row_total

        if best_fraction >= 0.80:
            status = "stable"
        elif best_fraction >= 0.60:
            status = "mostly stable"
        elif best_fraction >= 0.40:
            status = "partially mixed"
        else:
            status = "diffuse / unstable"

        row_summaries.append({
            "source_cluster": row_labels[i],
            "best_matching_cluster": col_labels[best_col_idx],
            "best_match_count": int(best_count),
            "best_match_fraction": best_fraction,
            "status": status
        })

    off_diagonal = cm.copy()
    np.fill_diagonal(off_diagonal, 0)

    strongest_mixing = []

    if off_diagonal.sum() > 0:
        flat_indices = np.argsort(off_diagonal.ravel())[::-1]

        for flat_idx in flat_indices[:3]:
            i, j = np.unravel_index(flat_idx, off_diagonal.shape)
            count = off_diagonal[i, j]

            if count == 0:
                continue

            strongest_mixing.append({
                "from_cluster": row_labels[i],
                "to_cluster": col_labels[j],
                "count": int(count)
            })

    return {
        "total_subjects": int(total),
        "diagonal_total": int(diagonal_total),
        "diagonal_fraction": diagonal_fraction,
        "row_summaries": row_summaries,
        "strongest_mixing": strongest_mixing
    }



def generate_clustering_interpretation(results: dict) -> str:
    """
    Generate an automatic interpretation report for clustering comparison results.

    Args:
        results : dict
            Output dictionary returned by compare_clusterings().

    Returns:
        report : str
            Text report summarizing ARI values, confusion matrices,
            stable clusters, and mixed clusters.
    """

    lines = []

    ari_df = results["pairwise_ari_matrix"]
    confusion_matrices = results["pairwise_confusion_matrices"]

    lines.append("CLUSTERING COMPARISON INTERPRETATION")
    lines.append("=" * 80)

    lines.append(f"\nNumber of subjects: {results['n_subjects']}")
    lines.append(f"Number of clusters: {results['n_clusters']}")
    lines.append(f"Cluster labels: {list(results['cluster_labels'])}")

    lines.append("\nReference clustering used for label alignment:")
    lines.append(f"- {results['reference_name']}")
    lines.append(
        "Note: the reference clustering is used only for label alignment; "
        "it does not necessarily indicate the biologically best model."
    )

    # Pairwise ARI summaries
    pairwise_ari = []

    for i in range(len(ari_df.index)):
        for j in range(i + 1, len(ari_df.columns)):
            run_i = ari_df.index[i]
            run_j = ari_df.columns[j]
            ari = ari_df.iloc[i, j]

            pairwise_ari.append({
                "comparison": f"{run_i} vs {run_j}",
                "ari": ari,
                "category": classify_ari(ari)
            })

    pairwise_ari = sorted(pairwise_ari, key=lambda x: x["ari"], reverse=True)

    lines.append("\nPAIRWISE ARI SUMMARY")
    lines.append("-" * 80)

    for item in pairwise_ari:
        lines.append(
            f"- {item['comparison']}: ARI = {item['ari']:.3f} "
            f"({item['category']})"
        )

    best = pairwise_ari[0]
    worst = pairwise_ari[-1]

    lines.append("\nHighest agreement:")
    lines.append(
        f"- {best['comparison']} with ARI = {best['ari']:.3f} "
        f"({best['category']})"
    )

    lines.append("\nLowest agreement:")
    lines.append(
        f"- {worst['comparison']} with ARI = {worst['ari']:.3f} "
        f"({worst['category']})"
    )

    # Confusion matrix analysis
    lines.append("\nALIGNED CONFUSION MATRIX SUMMARY")
    lines.append("-" * 80)

    for comparison_name, cm_df in confusion_matrices.items():
        cm_analysis = analyze_confusion_matrix(cm_df)

        diag_frac = cm_analysis["diagonal_fraction"]

        if diag_frac >= 0.80:
            diag_status = "strong diagonal agreement"
        elif diag_frac >= 0.60:
            diag_status = "moderate diagonal agreement"
        elif diag_frac >= 0.40:
            diag_status = "weak/moderate diagonal agreement"
        else:
            diag_status = "weak diagonal agreement"

        lines.append(f"\n{comparison_name}")
        lines.append(
            f"- Diagonal agreement: {cm_analysis['diagonal_total']} / "
            f"{cm_analysis['total_subjects']} subjects "
            f"({diag_frac:.2%}) → {diag_status}"
        )

        lines.append("- Cluster-level stability:")

        for row in cm_analysis["row_summaries"]:
            if row["best_matching_cluster"] is None:
                lines.append(
                    f"  - {row['source_cluster']}: empty cluster"
                )
            else:
                lines.append(
                    f"  - {row['source_cluster']} best matches "
                    f"{row['best_matching_cluster']} with "
                    f"{row['best_match_count']} subjects "
                    f"({row['best_match_fraction']:.2%}) → {row['status']}"
                )

        if cm_analysis["strongest_mixing"]:
            lines.append("- Strongest off-diagonal mixing:")
            for mix in cm_analysis["strongest_mixing"]:
                lines.append(
                    f"  - {mix['from_cluster']} → {mix['to_cluster']}: "
                    f"{mix['count']} subjects"
                )
        else:
            lines.append("- No notable off-diagonal mixing detected.")

    # Generate summary
    lines.append("\nSUMMARY")
    lines.append("-" * 80)

    mean_ari = np.mean([item["ari"] for item in pairwise_ari])

    if mean_ari >= 0.60:
        overall_statement = (
            "Overall, the clustering solutions showed relatively consistent "
            "subject assignments across runs."
        )
    elif mean_ari >= 0.40:
        overall_statement = (
            "Overall, the clustering solutions showed moderate consistency, "
            "suggesting that some subtype structure was preserved across runs, "
            "although not all assignments were stable."
        )
    else:
        overall_statement = (
            "Overall, the clustering solutions showed limited consistency, "
            "suggesting sensitivity to model configuration or training variation."
        )

    lines.append(overall_statement)

    lines.append(
        "Pairwise ARI values were used as a label-invariant measure of global "
        "agreement, while aligned confusion matrices were inspected to identify "
        "which subtype assignments were stable and which were frequently mixed "
        "between runs."
    )

    lines.append(
        f"The strongest agreement was observed for {best['comparison']} "
        f"(ARI = {best['ari']:.3f}), whereas the weakest agreement was observed "
        f"for {worst['comparison']} (ARI = {worst['ari']:.3f})."
    )

    return "\n".join(lines)



def export_results_as_text(results: dict, output_path: str) -> None:
    """
    Export ARI matrix and pairwise confusion matrices as plain text.

    Args:
        results : dict
            Output dictionary returned by compare_clusterings().

        output_path : str
            Path where the text report will be saved.

    Returns:
        None
    """

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("PAIRWISE ARI MATRIX\n")
        f.write("=" * 80 + "\n")
        f.write(results["pairwise_ari_matrix"].to_string())
        f.write("\n\n")

        f.write("PAIRWISE CONFUSION MATRICES\n")
        f.write("=" * 80 + "\n")

        for name, cm in results["pairwise_confusion_matrices"].items():
            f.write("\n" + "-" * 80 + "\n")
            f.write(name + "\n")
            f.write("-" * 80 + "\n")
            f.write(cm.to_string())
            f.write("\n")

    print(f"Saved text report to: {output_path}")


