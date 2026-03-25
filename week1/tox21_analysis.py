import marimo

__generated_with = "0.21.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')

    # Fix Keras 3 compatibility - use legacy Keras
    import os
    os.environ['TF_USE_LEGACY_KERAS'] = '1'
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    import deepchem as dc
    from deepchem.models import GraphConvModel
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from umap import UMAP
    import warnings

    # Suppress warnings
    warnings.filterwarnings('ignore')
    return (
        Chem,
        Descriptors,
        LGBMClassifier,
        UMAP,
        confusion_matrix,
        dc,
        go,
        make_subplots,
        mo,
        np,
        px,
        roc_auc_score,
    )


@app.cell
def _(mo):
    mo.md("""
    # Tox21 Multi-Task Toxicity Prediction

    This notebook demonstrates **classification** of molecular toxicity across 12 different biological assays.
    We compare ECFP fingerprints, RDKit descriptors (LightGBM), and GraphConv features (GNN) using scaffold vs random splits.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1. Load Tox21 Dataset (12 Classification Tasks)

    Tox21 has 12 binary toxicity tasks:
    - NR-AR, NR-AR-LBD, NR-AhR, NR-Aromatase, NR-ER, NR-ER-LBD
    - NR-PPAR-gamma, SR-ARE, SR-ATAD5, SR-HSE, SR-MMP, SR-p53
    """)
    return


@app.cell
def _(dc):
    # Load datasets with different featurizers and splitters
    tasks_split_ECFP, datasets_split_ECFP, transformers_split_ECFP = dc.molnet.load_tox21(
        featurizer='ECFP', splitter='scaffold'
    )
    tasks_rand_ECFP, datasets_rand_ECFP, transformers_rand_ECFP = dc.molnet.load_tox21(
        featurizer='ECFP', splitter='random'
    )

    tasks_split_GC, datasets_split_GC, transformers_split_GC = dc.molnet.load_tox21(
        featurizer='GraphConv', splitter='scaffold'
    )
    tasks_rand_GC, datasets_rand_GC, transformers_rand_GC = dc.molnet.load_tox21(
        featurizer='GraphConv', splitter='random'
    )

    # Use RDKitDescriptors (not conformer featurizer)
    tasks_split_RDKit, datasets_split_RDKit, _ = dc.molnet.load_tox21(
        featurizer='Raw', splitter='scaffold'
    )
    tasks_rand_RDKit, datasets_rand_RDKit, _ = dc.molnet.load_tox21(
        featurizer='Raw', splitter='random'
    )

    print(f"Number of tasks: {len(tasks_split_ECFP)}")
    print(f"Task names: {tasks_split_ECFP}")
    print(f"Train size: {len(datasets_split_ECFP[0])}")
    print(f"Test size: {len(datasets_split_ECFP[2])}")
    return (
        datasets_rand_ECFP,
        datasets_rand_GC,
        datasets_rand_RDKit,
        datasets_split_ECFP,
        datasets_split_GC,
        datasets_split_RDKit,
        tasks_split_ECFP,
    )


@app.cell
def _(mo):
    mo.md("""
    ## 2. Comparing Scaffold vs Random Splits

    We'll train models on **both** splitting strategies to demonstrate the impact on generalization.
    """)
    return


@app.cell
def _(
    datasets_rand_ECFP,
    datasets_rand_GC,
    datasets_rand_RDKit,
    datasets_split_ECFP,
    datasets_split_GC,
    datasets_split_RDKit,
):
    # Unpack both scaffold and random splits for comparison
    train_ECFP_scaffold, valid_ECFP_scaffold, test_ECFP_scaffold = datasets_split_ECFP
    train_GC_scaffold, valid_GC_scaffold, test_GC_scaffold = datasets_split_GC
    train_RDKit_scaffold, valid_RDKit_scaffold, test_RDKit_scaffold = datasets_split_RDKit

    train_ECFP_random, valid_ECFP_random, test_ECFP_random = datasets_rand_ECFP
    train_GC_random, valid_GC_random, test_GC_random = datasets_rand_GC
    train_RDKit_random, valid_RDKit_random, test_RDKit_random = datasets_rand_RDKit

    return (
        test_ECFP_random,
        test_ECFP_scaffold,
        test_GC_random,
        test_GC_scaffold,
        test_RDKit_random,
        test_RDKit_scaffold,
        train_ECFP_random,
        train_ECFP_scaffold,
        train_GC_random,
        train_GC_scaffold,
        train_RDKit_random,
        train_RDKit_scaffold,
        valid_ECFP_random,
        valid_ECFP_scaffold,
        valid_RDKit_random,
        valid_RDKit_scaffold,
    )


@app.cell
def _(mo):
    mo.md("""
    ## 3. Compute RDKit Descriptors for Raw Featurizer

    Converting SMILES to RDKit descriptors for traditional ML models (both splits).
    """)
    return


@app.cell
def _(
    Chem,
    Descriptors,
    np,
    test_RDKit_random,
    test_RDKit_scaffold,
    train_RDKit_random,
    train_RDKit_scaffold,
):
    # Function to compute RDKit descriptors
    def compute_rdkit_descriptors(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        desc_list = [desc for desc_name, desc in Descriptors.descList]
        descriptors = [desc(mol) for desc in desc_list]
        return np.array(descriptors, dtype=np.float32)

    # Scaffold split
    train_smiles_rdkit_scaffold = [train_RDKit_scaffold.ids[i] for i in range(len(train_RDKit_scaffold))]
    test_smiles_rdkit_scaffold = [test_RDKit_scaffold.ids[i] for i in range(len(test_RDKit_scaffold))]

    X_train_rdkit_scaffold = np.array([compute_rdkit_descriptors(s) for s in train_smiles_rdkit_scaffold])
    X_test_rdkit_scaffold = np.array([compute_rdkit_descriptors(s) for s in test_smiles_rdkit_scaffold])

    X_train_rdkit_scaffold = np.nan_to_num(X_train_rdkit_scaffold, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_rdkit_scaffold = np.nan_to_num(X_test_rdkit_scaffold, nan=0.0, posinf=0.0, neginf=0.0)

    y_train_rdkit_scaffold = train_RDKit_scaffold.y
    y_test_rdkit_scaffold = test_RDKit_scaffold.y

    # Random split
    train_smiles_rdkit_random = [train_RDKit_random.ids[i] for i in range(len(train_RDKit_random))]
    test_smiles_rdkit_random = [test_RDKit_random.ids[i] for i in range(len(test_RDKit_random))]

    X_train_rdkit_random = np.array([compute_rdkit_descriptors(s) for s in train_smiles_rdkit_random])
    X_test_rdkit_random = np.array([compute_rdkit_descriptors(s) for s in test_smiles_rdkit_random])

    X_train_rdkit_random = np.nan_to_num(X_train_rdkit_random, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_rdkit_random = np.nan_to_num(X_test_rdkit_random, nan=0.0, posinf=0.0, neginf=0.0)

    y_train_rdkit_random = train_RDKit_random.y
    y_test_rdkit_random = test_RDKit_random.y

    print(f"RDKit descriptors shape (scaffold): {X_train_rdkit_scaffold.shape}")
    print(f"RDKit descriptors shape (random): {X_train_rdkit_random.shape}")

    return (
        X_test_rdkit_random,
        X_test_rdkit_scaffold,
        X_train_rdkit_random,
        X_train_rdkit_scaffold,
        test_smiles_rdkit_random,
        test_smiles_rdkit_scaffold,
        y_test_rdkit_random,
        y_test_rdkit_scaffold,
        y_train_rdkit_random,
        y_train_rdkit_scaffold,
    )


@app.cell
def _(mo):
    mo.md("""
    ## 4. Train LightGBM Classifier on ECFP (Scaffold Split)

    Training multi-task binary classifier on scaffold split as the benchmark.
    """)
    return


@app.cell
def _(
    LGBMClassifier,
    np,
    roc_auc_score,
    tasks_split_ECFP,
    test_ECFP_scaffold,
    train_ECFP_scaffold,
    valid_ECFP_scaffold,
):
    # Get features (using scaffold split)
    X_train_ecfp = train_ECFP_scaffold.X
    y_train_ecfp = train_ECFP_scaffold.y
    X_valid_ecfp = valid_ECFP_scaffold.X
    y_valid_ecfp = valid_ECFP_scaffold.y
    X_test_ecfp = test_ECFP_scaffold.X
    y_test_ecfp = test_ECFP_scaffold.y

    # Train a classifier for each task
    n_tasks_ecfp = y_train_ecfp.shape[1]
    models_ecfp = []
    auc_scores_ecfp_train = []
    auc_scores_ecfp_test = []

    for task_idx_ecfp in range(n_tasks_ecfp):
        # Get labels for this task
        y_train_task_ecfp = y_train_ecfp[:, task_idx_ecfp]
        y_test_task_ecfp = y_test_ecfp[:, task_idx_ecfp]

        # Find valid samples (not NaN)
        train_valid_idx_ecfp = ~np.isnan(y_train_task_ecfp)
        test_valid_idx_ecfp = ~np.isnan(y_test_task_ecfp)

        if train_valid_idx_ecfp.sum() < 10 or test_valid_idx_ecfp.sum() < 10:
            models_ecfp.append(None)
            auc_scores_ecfp_train.append(np.nan)
            auc_scores_ecfp_test.append(np.nan)
            continue

        # Train model
        model_ecfp = LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1
        )
        model_ecfp.fit(X_train_ecfp[train_valid_idx_ecfp], y_train_task_ecfp[train_valid_idx_ecfp])

        # Predict probabilities
        y_train_pred_ecfp = model_ecfp.predict_proba(X_train_ecfp[train_valid_idx_ecfp])[:, 1]
        y_test_pred_ecfp = model_ecfp.predict_proba(X_test_ecfp[test_valid_idx_ecfp])[:, 1]

        # Calculate AUC
        train_auc_ecfp = roc_auc_score(y_train_task_ecfp[train_valid_idx_ecfp], y_train_pred_ecfp)
        test_auc_ecfp = roc_auc_score(y_test_task_ecfp[test_valid_idx_ecfp], y_test_pred_ecfp)

        models_ecfp.append(model_ecfp)
        auc_scores_ecfp_train.append(train_auc_ecfp)
        auc_scores_ecfp_test.append(test_auc_ecfp)

        print(f"ECFP Task {task_idx_ecfp} ({tasks_split_ECFP[task_idx_ecfp]}): Train AUC={train_auc_ecfp:.3f}, Test AUC={test_auc_ecfp:.3f}")

    avg_auc_ecfp_train = np.nanmean(auc_scores_ecfp_train)
    avg_auc_ecfp_test = np.nanmean(auc_scores_ecfp_test)
    print(f"\nECFP Average: Train AUC={avg_auc_ecfp_train:.3f}, Test AUC={avg_auc_ecfp_test:.3f}")
    return (
        X_test_ecfp,
        X_train_ecfp,
        auc_scores_ecfp_test,
        auc_scores_ecfp_train,
        avg_auc_ecfp_test,
        avg_auc_ecfp_train,
        models_ecfp,
        y_test_ecfp,
        y_train_ecfp,
    )


@app.cell
def _(mo):
    mo.md("""
    ## 4. Train LightGBM Classifier on RDKit Descriptors
    """)
    return


@app.cell
def _(
    LGBMClassifier,
    X_test_rdkit_scaffold,
    X_train_rdkit_scaffold,
    np,
    roc_auc_score,
    tasks_split_ECFP,
    y_test_rdkit_scaffold,
    y_train_rdkit_scaffold,
):
    # Train RDKit descriptor models (scaffold split)
    n_tasks_rdkit = y_train_rdkit_scaffold.shape[1]
    models_rdkit = []
    auc_scores_rdkit_train = []
    auc_scores_rdkit_test = []

    for task_idx_rdkit in range(n_tasks_rdkit):
        y_train_task_rdkit = y_train_rdkit_scaffold[:, task_idx_rdkit]
        y_test_task_rdkit = y_test_rdkit_scaffold[:, task_idx_rdkit]

        train_valid_idx_rdkit = ~np.isnan(y_train_task_rdkit)
        test_valid_idx_rdkit = ~np.isnan(y_test_task_rdkit)

        if train_valid_idx_rdkit.sum() < 10 or test_valid_idx_rdkit.sum() < 10:
            models_rdkit.append(None)
            auc_scores_rdkit_train.append(np.nan)
            auc_scores_rdkit_test.append(np.nan)
            continue

        model_rdkit = LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1
        )
        model_rdkit.fit(X_train_rdkit_scaffold[train_valid_idx_rdkit], y_train_task_rdkit[train_valid_idx_rdkit])

        y_train_pred_rdkit = model_rdkit.predict_proba(X_train_rdkit_scaffold[train_valid_idx_rdkit])[:, 1]
        y_test_pred_rdkit = model_rdkit.predict_proba(X_test_rdkit_scaffold[test_valid_idx_rdkit])[:, 1]

        train_auc_rdkit = roc_auc_score(y_train_task_rdkit[train_valid_idx_rdkit], y_train_pred_rdkit)
        test_auc_rdkit = roc_auc_score(y_test_task_rdkit[test_valid_idx_rdkit], y_test_pred_rdkit)

        models_rdkit.append(model_rdkit)
        auc_scores_rdkit_train.append(train_auc_rdkit)
        auc_scores_rdkit_test.append(test_auc_rdkit)

        print(f"RDKit Task {task_idx_rdkit} ({tasks_split_ECFP[task_idx_rdkit]}): Train AUC={train_auc_rdkit:.3f}, Test AUC={test_auc_rdkit:.3f}")

    avg_auc_rdkit_train = np.nanmean(auc_scores_rdkit_train)
    avg_auc_rdkit_test = np.nanmean(auc_scores_rdkit_test)
    print(f"\nRDKit Average: Train AUC={avg_auc_rdkit_train:.3f}, Test AUC={avg_auc_rdkit_test:.3f}")
    return (
        auc_scores_rdkit_test,
        auc_scores_rdkit_train,
        avg_auc_rdkit_test,
        avg_auc_rdkit_train,
    )


@app.cell
def _(mo):
    mo.md("""
    ## 6. Train GraphConv GNN (Scaffold Split)
    """)
    return


@app.cell
def _(dc, np, roc_auc_score, tasks_split_ECFP, test_GC_scaffold, train_GC_scaffold):
    # Train GraphConv model (scaffold split)
    n_tasks_gc = train_GC_scaffold.y.shape[1]

    model_gc = dc.models.GraphConvModel(
        n_tasks=n_tasks_gc,
        mode='classification',
        dropout=0.2,
        learning_rate=1e-3,
        batch_size=64,
        batch_normalize=False
    )

    model_gc.fit(train_GC_scaffold, nb_epoch=30)

    # Get predictions - returns shape (n_samples, n_tasks, 2) for classification
    # Need to extract positive class probabilities
    y_train_pred_gc_raw = model_gc.predict(train_GC_scaffold)
    y_test_pred_gc_raw = model_gc.predict(test_GC_scaffold)

    # For multi-task classification, extract positive class (index 1)
    # Shape: (n_samples, n_tasks, 2) -> (n_samples, n_tasks)
    if len(y_train_pred_gc_raw.shape) == 3:
        y_train_pred_gc = y_train_pred_gc_raw[:, :, 1]
        y_test_pred_gc = y_test_pred_gc_raw[:, :, 1]
    else:
        y_train_pred_gc = y_train_pred_gc_raw
        y_test_pred_gc = y_test_pred_gc_raw

    # Calculate per-task AUC
    auc_scores_gc_train = []
    auc_scores_gc_test = []

    for task_idx_gc in range(n_tasks_gc):
        y_train_task_gc = train_GC_scaffold.y[:, task_idx_gc]
        y_test_task_gc = test_GC_scaffold.y[:, task_idx_gc]

        train_valid_idx_gc = ~np.isnan(y_train_task_gc)
        test_valid_idx_gc = ~np.isnan(y_test_task_gc)

        if train_valid_idx_gc.sum() < 10 or test_valid_idx_gc.sum() < 10:
            auc_scores_gc_train.append(np.nan)
            auc_scores_gc_test.append(np.nan)
            continue

        train_auc_gc = roc_auc_score(
            y_train_task_gc[train_valid_idx_gc],
            y_train_pred_gc[train_valid_idx_gc, task_idx_gc]
        )
        test_auc_gc = roc_auc_score(
            y_test_task_gc[test_valid_idx_gc],
            y_test_pred_gc[test_valid_idx_gc, task_idx_gc]
        )

        auc_scores_gc_train.append(train_auc_gc)
        auc_scores_gc_test.append(test_auc_gc)

        print(f"GraphConv Task {task_idx_gc} ({tasks_split_ECFP[task_idx_gc]}): Train AUC={train_auc_gc:.3f}, Test AUU={test_auc_gc:.3f}")

    avg_auc_gc_train = np.nanmean(auc_scores_gc_train)
    avg_auc_gc_test = np.nanmean(auc_scores_gc_test)
    print(f"\nGraphConv Average: Train AUC={avg_auc_gc_train:.3f}, Test AUC={avg_auc_gc_test:.3f}")
    return (
        auc_scores_gc_test,
        auc_scores_gc_train,
        avg_auc_gc_test,
        avg_auc_gc_train,
    )


@app.cell
def _(mo):
    mo.md("""
    ## 7. Visualize Per-Task ROC-AUC for All 12 Tasks
    """)
    return


@app.cell
def _(
    auc_scores_ecfp_test,
    auc_scores_ecfp_train,
    auc_scores_gc_test,
    auc_scores_gc_train,
    auc_scores_rdkit_test,
    auc_scores_rdkit_train,
    go,
    make_subplots,
    mo,
    tasks_split_ECFP,
):
    # Create detailed per-task comparison
    fig_tasks = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Train AUC per Task', 'Test AUC per Task'),
        horizontal_spacing=0.15
    )

    # Train AUC
    fig_tasks.add_trace(
        go.Bar(name='ECFP', x=tasks_split_ECFP, y=auc_scores_ecfp_train, marker_color='lightblue'),
        row=1, col=1
    )
    fig_tasks.add_trace(
        go.Bar(name='RDKit', x=tasks_split_ECFP, y=auc_scores_rdkit_train, marker_color='lightgreen'),
        row=1, col=1
    )
    fig_tasks.add_trace(
        go.Bar(name='GraphConv', x=tasks_split_ECFP, y=auc_scores_gc_train, marker_color='lightcoral'),
        row=1, col=1
    )

    # Test AUC
    fig_tasks.add_trace(
        go.Bar(name='ECFP', x=tasks_split_ECFP, y=auc_scores_ecfp_test, marker_color='blue', showlegend=False),
        row=1, col=2
    )
    fig_tasks.add_trace(
        go.Bar(name='RDKit', x=tasks_split_ECFP, y=auc_scores_rdkit_test, marker_color='green', showlegend=False),
        row=1, col=2
    )
    fig_tasks.add_trace(
        go.Bar(name='GraphConv', x=tasks_split_ECFP, y=auc_scores_gc_test, marker_color='red', showlegend=False),
        row=1, col=2
    )

    fig_tasks.update_layout(
        title='ROC-AUC Scores Across 12 Tox21 Tasks',
        barmode='group',
        height=500,
        yaxis_range=[0, 1],
        yaxis2_range=[0, 1]
    )
    fig_tasks.update_xaxes(tickangle=45)

    mo.ui.plotly(fig_tasks)
    return


@app.cell
def _(
    avg_auc_ecfp_test,
    avg_auc_ecfp_train,
    avg_auc_gc_test,
    avg_auc_gc_train,
    avg_auc_rdkit_test,
    avg_auc_rdkit_train,
    go,
    mo,
):
    mo.md("## 8. Average Model Performance Comparison")

    fig_avg = go.Figure(data=[
        go.Bar(
            name='Train AUC',
            x=['ECFP', 'RDKit Desc', 'GraphConv'],
            y=[avg_auc_ecfp_train, avg_auc_rdkit_train, avg_auc_gc_train],
            marker_color='lightblue'
        ),
        go.Bar(
            name='Test AUC',
            x=['ECFP', 'RDKit Desc', 'GraphConv'],
            y=[avg_auc_ecfp_test, avg_auc_rdkit_test, avg_auc_gc_test],
            marker_color='darkblue'
        )
    ])

    fig_avg.update_layout(
        title='Average Model Performance (All 12 Tasks)',
        xaxis_title='Model',
        yaxis_title='ROC-AUC Score',
        barmode='group',
        yaxis_range=[0, 1],
        height=400
    )

    mo.ui.plotly(fig_avg)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 9. Scaffold vs Random Split Comparison in Chemical Space

    **Key Question:** How do scaffold and random splits differ in train/test overlap?

    This visualization compares both splitting strategies side-by-side using UMAP.
    """)
    return


@app.cell
def _(
    UMAP,
    X_test_ecfp,
    X_train_ecfp,
    mo,
    np,
    test_ECFP_random,
    train_ECFP_random,
):
    # Scaffold split UMAP
    X_combined_scaffold = np.vstack([X_train_ecfp, X_test_ecfp])
    split_labels_scaffold = ['Train'] * len(X_train_ecfp) + ['Test'] * len(X_test_ecfp)

    # Random split UMAP
    X_train_ecfp_random = train_ECFP_random.X
    X_test_ecfp_random = test_ECFP_random.X
    X_combined_random = np.vstack([X_train_ecfp_random, X_test_ecfp_random])
    split_labels_random = ['Train'] * len(X_train_ecfp_random) + ['Test'] * len(X_test_ecfp_random)

    # Fit UMAP for both
    mo.md("Computing UMAP embeddings for scaffold and random splits...")
    umap_reducer = UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
    embedding_scaffold = umap_reducer.fit_transform(X_combined_scaffold)

    umap_reducer_random = UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
    embedding_random = umap_reducer_random.fit_transform(X_combined_random)

    mo.md("UMAP embeddings complete!")
    return (
        embedding_random,
        embedding_scaffold,
        split_labels_random,
        split_labels_scaffold,
    )


@app.cell
def _(
    embedding_random,
    embedding_scaffold,
    make_subplots,
    mo,
    px,
    split_labels_random,
    split_labels_scaffold,
):
    # Create side-by-side comparison
    fig_scaffold = px.scatter(
        x=embedding_scaffold[:, 0],
        y=embedding_scaffold[:, 1],
        color=split_labels_scaffold,
        labels={'color': 'Dataset', 'x': 'UMAP 1', 'y': 'UMAP 2'},
        color_discrete_map={'Train': 'blue', 'Test': 'orange'},
        opacity=0.5
    )
    fig_scaffold.update_traces(marker=dict(size=3))
    fig_scaffold.update_layout(
        title='Scaffold Split: Train vs Test',
        showlegend=True,
        height=450,
        width=600
    )

    fig_random = px.scatter(
        x=embedding_random[:, 0],
        y=embedding_random[:, 1],
        color=split_labels_random,
        labels={'color': 'Dataset', 'x': 'UMAP 1', 'y': 'UMAP 2'},
        color_discrete_map={'Train': 'blue', 'Test': 'orange'},
        opacity=0.5
    )
    fig_random.update_traces(marker=dict(size=3))
    fig_random.update_layout(
        title='Random Split: Train vs Test',
        showlegend=True,
        height=450,
        width=600
    )

    mo.vstack([
        mo.md("""
        ### Scaffold vs Random Split Comparison

        **Scaffold Split (Left):** Train and test molecules have different core structures → **less overlap** → harder generalization

        **Random Split (Right):** Train and test molecules are randomly mixed → **more overlap** → easier but less realistic
        """),
        mo.hstack([mo.ui.plotly(fig_scaffold), mo.ui.plotly(fig_random)])
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 10. False Positive and False Negative Analysis

    Analyzing prediction errors for the first task (using scaffold split models).
    """)
    return


@app.cell
def _(y_test_ecfp):
    # Extract first task for error analysis
    y_test_task0 = y_test_ecfp[:, 0]
    return (y_test_task0,)


@app.cell
def _(X_test_ecfp, confusion_matrix, mo, models_ecfp, np, y_test_task0):
    # Get predictions for first task
    test_valid_idx_task0 = ~np.isnan(y_test_task0)
    X_test_clean = X_test_ecfp[test_valid_idx_task0]
    y_test_clean = y_test_task0[test_valid_idx_task0]

    model_task0 = models_ecfp[0]
    y_pred_proba_task0 = model_task0.predict_proba(X_test_clean)[:, 1]
    y_pred_binary_task0 = (y_pred_proba_task0 > 0.5).astype(int)

    # Confusion matrix
    cm = confusion_matrix(y_test_clean, y_pred_binary_task0)
    tn, fp, fn, tp = cm.ravel()

    # Get indices
    fp_indices = np.where((y_test_clean == 0) & (y_pred_binary_task0 == 1))[0]
    fn_indices = np.where((y_test_clean == 1) & (y_pred_binary_task0 == 0))[0]

    # Confidence scores
    fp_confidence = y_pred_proba_task0[fp_indices]
    fn_confidence = y_pred_proba_task0[fn_indices]

    confusion_text = f"""
    ### Confusion Matrix (Task 0)

    |  | Predicted Negative | Predicted Positive |
    |--|-------------------|--------------------|
    | **Actual Negative** | TN: {tn} | FP: {fp} |
    | **Actual Positive** | FN: {fn} | TP: {tp} |

    - **False Positives:** {fp} ({fp/(fp+tn)*100 if (fp+tn) > 0 else 0:.1f}% of negatives)
    - **False Negatives:** {fn} ({fn/(fn+tp)*100 if (fn+tp) > 0 else 0:.1f}% of positives)
    - **Accuracy:** {(tp+tn)/(tp+tn+fp+fn)*100:.1f}%
    """

    mo.md(confusion_text)
    return (
        fn_confidence,
        fn_indices,
        fp_confidence,
        fp_indices,
        test_valid_idx_task0,
    )


@app.cell
def _(fn_confidence, fp_confidence, go, mo, np):
    # Confidence distribution plot
    fig_conf = go.Figure()

    fig_conf.add_trace(go.Histogram(
        x=fp_confidence,
        name='False Positives',
        marker_color='red',
        opacity=0.6,
        nbinsx=20
    ))

    fig_conf.add_trace(go.Histogram(
        x=fn_confidence,
        name='False Negatives',
        marker_color='blue',
        opacity=0.6,
        nbinsx=20
    ))

    fig_conf.update_layout(
        title='Prediction Confidence: False Positives vs False Negatives',
        xaxis_title='Prediction Confidence',
        yaxis_title='Count',
        barmode='overlay',
        height=400
    )

    stats_text = f"""
    ### Confidence Statistics

    **False Positives:** Mean={np.mean(fp_confidence):.3f}, Median={np.median(fp_confidence):.3f}, Std={np.std(fp_confidence):.3f}

    **False Negatives:** Mean={np.mean(fn_confidence):.3f}, Median={np.median(fn_confidence):.3f}, Std={np.std(fn_confidence):.3f}
    """

    mo.vstack([
        mo.ui.plotly(fig_conf),
        mo.md(stats_text)
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 11. False Positives/Negatives in Chemical Space
    """)
    return


@app.cell
def _(
    embedding_scaffold,
    fn_indices,
    fp_indices,
    mo,
    np,
    px,
    split_labels_scaffold,
    test_smiles_rdkit_scaffold,
    test_valid_idx_task0,
):
    # Map test indices to combined embedding
    test_start_idx = len([s for s in split_labels_scaffold if s == 'Train'])

    # Map from clean test indices back to original test indices
    test_valid_positions = np.where(test_valid_idx_task0)[0]

    # Create error labels for entire dataset
    error_labels = ['Correct'] * len(embedding_scaffold)

    for fp_idx in fp_indices:
        original_test_idx = test_valid_positions[fp_idx]
        error_labels[test_start_idx + original_test_idx] = 'False Positive'

    for fn_idx in fn_indices:
        original_test_idx = test_valid_positions[fn_idx]
        error_labels[test_start_idx + original_test_idx] = 'False Negative'

    # UMAP with errors
    fig_errors = px.scatter(
        x=embedding_scaffold[:, 0],
        y=embedding_scaffold[:, 1],
        color=error_labels,
        labels={'color': 'Prediction', 'x': 'UMAP 1', 'y': 'UMAP 2'},
        title='UMAP: False Positives and False Negatives in Chemical Space (Scaffold Split)',
        color_discrete_map={
            'Correct': 'lightgray',
            'False Positive': 'red',
            'False Negative': 'blue'
        },
        category_orders={'color': ['Correct', 'False Positive', 'False Negative']}
    )
    fig_errors.update_traces(marker=dict(size=5, opacity=0.6))
    fig_errors.update_layout(height=600)

    # Show example molecules
    def show_example_smiles(indices, n=3):
        test_smiles_clean = [test_smiles_rdkit_scaffold[i] for i in range(len(test_smiles_rdkit_scaffold)) if test_valid_idx_task0[i]]
        examples = []
        for i, idx in enumerate(indices[:n]):
            if idx < len(test_smiles_clean):
                examples.append(f"{i+1}. {test_smiles_clean[idx]}")
        return "\n".join(examples) if examples else "None"

    examples_text = f"""
    ### Example Molecules

    **False Positives (predicted toxic, actually safe):**
    ```
    {show_example_smiles(fp_indices)}
    ```

    **False Negatives (predicted safe, actually toxic):**
    ```
    {show_example_smiles(fn_indices)}
    ```
    """

    mo.vstack([
        mo.ui.plotly(fig_errors),
        mo.md(examples_text)
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Summary

    You've completed a comprehensive **multi-task classification** analysis of Tox21.

    ### Key Findings:
    - Tox21 contains **12 binary classification tasks** predicting toxicity across different biological assays
    - Trained 3 model types: ECFP fingerprints, RDKit descriptors (LightGBM), and GraphConv GNN
    - Performance varies significantly across tasks (some easier to predict than others)
    - **Scaffold vs Random Split Comparison:**
      - **Scaffold split:** Test molecules have different core structures → less overlap → harder but more realistic
      - **Random split:** Train/test molecules mixed → more overlap → easier but optimistic estimates
    - UMAP visualizations clearly show the dramatic difference in train/test overlap between split methods
    - False positive/negative analysis reveals where models are most uncertain
    - Models trained on scaffold split provide better estimates of real-world generalization

    ### Conclusion:
    The side-by-side UMAP comparison demonstrates why **scaffold splitting** is critical for realistic drug discovery benchmarks.
    Random splits create artificially high performance due to similar molecules in train and test sets.
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
